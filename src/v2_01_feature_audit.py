"""V2 Step 01: Feature Redundancy Audit, Collinear Pruning, and Past-Only Relational Features.

Preserves all V1 Parquets untouched; writes V2 Parquets to data/processed/v2/
and audit diagnostics to results/v2/feature_audit_v2.json.

Relational features (strictly past-only, zero same-timestamp leakage):
- PaySim:
  * dest_past_unique_orig: number of distinct nameOrig senders seen by nameDest at step < current step.
  * orig_past_unique_dest: number of distinct nameDest receivers seen by nameOrig at step < current step.
  * Prunes exact-collinear orig_velocity_1h_to_24h (r=1.0000), orig_velocity_6h_to_24h (r=1.0000),
    and orig_hist_cnt_log (r=-0.9997) from the V2 pruned feature list.
- IEEE-CIS:
  * c1_past_unique_c2: number of distinct card2 values seen by card1 at TransactionDT < current DT.
  * c12_past_unique_addr1: number of distinct addr1 values seen by card1_card2 at TransactionDT < current DT.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_utils import (
    DATA_PROC_DIR,
    DATA_RAW_DIR,
    DATA_V2_DIR,
    RESULTS_V2_DIR,
    ensure_v2_dirs,
    load_json,
    make_duckdb_conn,
    save_json,
    sql_path,
    timer,
)

PAYSIM_PRUNE_COLLINEAR = [
    "orig_velocity_1h_to_24h",
    "orig_velocity_6h_to_24h",
    "orig_hist_cnt_log",
]


def audit_collinearity(pq_path: Path, cols: List[str], threshold: float = 0.90) -> List[Dict[str, Any]]:
    df = pq.read_table(pq_path, columns=cols).to_pandas()
    corr = df.corr(numeric_only=True)
    pairs = []
    for i, c1 in enumerate(corr.columns):
        for j in range(i + 1, len(corr.columns)):
            c2 = corr.columns[j]
            r = float(corr.iloc[i, j])
            if abs(r) >= threshold:
                pairs.append({"col1": c1, "col2": c2, "pearson_r": r})
    pairs.sort(key=lambda x: -abs(x["pearson_r"]))
    return pairs


def build_paysim_v2() -> Dict[str, Any]:
    con = make_duckdb_conn(memory_limit="4GB", threads=4)
    raw_csv = sql_path(DATA_RAW_DIR / "PS_20174392719_1491204439457_log.csv")
    v1_pq = sql_path(DATA_PROC_DIR / "paysim_features.parquet")
    out_pq = sql_path(DATA_V2_DIR / "paysim_v2.parquet")

    try:
        # Compute strictly past-only unique neighbor degree via first-seen edge timestamp
        con.execute(
            f"""
            CREATE TEMP TABLE ps_edges AS
            SELECT
                ROW_NUMBER() OVER () - 1 AS row_id,
                CAST(step AS INTEGER) AS step,
                CAST(nameOrig AS VARCHAR) AS nameOrig,
                CAST(nameDest AS VARCHAR) AS nameDest
            FROM read_csv_auto('{raw_csv}', header=true)
            """
        )
        # First step each (nameDest, nameOrig) edge appears
        con.execute(
            """
            CREATE TEMP TABLE edge_first AS
            SELECT nameDest, nameOrig, MIN(step) AS first_step
            FROM ps_edges
            GROUP BY nameDest, nameOrig
            """
        )
        # Cumulative new unique orig per dest by step, then lag by 1+ steps (strictly step < current step)
        con.execute(
            """
            CREATE TEMP TABLE dest_deg_by_step AS
            SELECT
                nameDest,
                first_step AS step,
                SUM(new_edges) OVER (PARTITION BY nameDest ORDER BY first_step ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_edges
            FROM (
                SELECT nameDest, first_step, COUNT(*) AS new_edges
                FROM edge_first
                GROUP BY nameDest, first_step
            )
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE orig_deg_by_step AS
            SELECT
                nameOrig,
                first_step AS step,
                SUM(new_edges) OVER (PARTITION BY nameOrig ORDER BY first_step ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_edges
            FROM (
                SELECT nameOrig, first_step, COUNT(*) AS new_edges
                FROM edge_first
                GROUP BY nameOrig, first_step
            )
            """
        )

        # ASOF JOIN on (entity, step - 1) gives exact count of distinct partners strictly before current step
        con.execute(
            f"""
            COPY (
                SELECT
                    v1.*,
                    CAST(COALESCE(dd.cum_edges, 0) AS FLOAT) AS dest_past_unique_orig,
                    CAST(COALESCE(od.cum_edges, 0) AS FLOAT) AS orig_past_unique_dest
                FROM read_parquet('{v1_pq}') v1
                JOIN ps_edges e ON v1.row_id = e.row_id
                ASOF LEFT JOIN dest_deg_by_step dd
                    ON e.nameDest = dd.nameDest AND (e.step - 1) >= dd.step
                ASOF LEFT JOIN orig_deg_by_step od
                    ON e.nameOrig = od.nameOrig AND (e.step - 1) >= od.step
                ORDER BY v1.row_id
            ) TO '{out_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    finally:
        con.close()
    return {"output_parquet": str(DATA_V2_DIR / "paysim_v2.parquet")}


def build_ieee_v2() -> Dict[str, Any]:
    con = make_duckdb_conn(memory_limit="4GB", threads=4)
    txn_csv = sql_path(DATA_RAW_DIR / "train_transaction.csv")
    v1_pq = sql_path(DATA_PROC_DIR / "ieee_cis_features.parquet")
    out_pq = sql_path(DATA_V2_DIR / "ieee_cis_v2.parquet")

    try:
        con.execute(
            f"""
            CREATE TEMP TABLE ic_edges AS
            SELECT
                ROW_NUMBER() OVER (ORDER BY CAST(TransactionID AS BIGINT)) - 1 AS row_id,
                CAST(TransactionDT AS BIGINT) AS TransactionDT,
                CAST(card1 AS VARCHAR) AS card1_key,
                CASE
                    WHEN card2 IS NULL THEN CAST(card1 AS VARCHAR) || '_NA'
                    ELSE CAST(card1 AS VARCHAR) || '_' || CAST(CAST(card2 AS INTEGER) AS VARCHAR)
                END AS c12_key,
                COALESCE(CAST(CAST(card2 AS INTEGER) AS VARCHAR), 'NA') AS card2_key,
                COALESCE(CAST(CAST(addr1 AS INTEGER) AS VARCHAR), 'NA') AS addr1_key
            FROM read_csv_auto('{txn_csv}', header=true, sample_size=100000)
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE e_c1_c2 AS
            SELECT card1_key, card2_key, MIN(TransactionDT) AS first_dt
            FROM ic_edges GROUP BY card1_key, card2_key
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE c1_deg AS
            SELECT
                card1_key,
                first_dt AS TransactionDT,
                SUM(cnt) OVER (PARTITION BY card1_key ORDER BY first_dt ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_edges
            FROM (SELECT card1_key, first_dt, COUNT(*) AS cnt FROM e_c1_c2 GROUP BY card1_key, first_dt)
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE e_c12_a1 AS
            SELECT c12_key, addr1_key, MIN(TransactionDT) AS first_dt
            FROM ic_edges GROUP BY c12_key, addr1_key
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE c12_deg AS
            SELECT
                c12_key,
                first_dt AS TransactionDT,
                SUM(cnt) OVER (PARTITION BY c12_key ORDER BY first_dt ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_edges
            FROM (SELECT c12_key, first_dt, COUNT(*) AS cnt FROM e_c12_a1 GROUP BY c12_key, first_dt)
            """
        )
        con.execute(
            f"""
            COPY (
                SELECT
                    v1.*,
                    CAST(COALESCE(d1.cum_edges, 0) AS FLOAT) AS c1_past_unique_c2,
                    CAST(COALESCE(d12.cum_edges, 0) AS FLOAT) AS c12_past_unique_addr1
                FROM read_parquet('{v1_pq}') v1
                JOIN ic_edges e ON v1.row_id = e.row_id
                ASOF LEFT JOIN c1_deg d1
                    ON e.card1_key = d1.card1_key AND (e.TransactionDT - 1) >= d1.TransactionDT
                ASOF LEFT JOIN c12_deg d12
                    ON e.c12_key = d12.c12_key AND (e.TransactionDT - 1) >= d12.TransactionDT
                ORDER BY v1.row_id
            ) TO '{out_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    finally:
        con.close()
    return {"output_parquet": str(DATA_V2_DIR / "ieee_cis_v2.parquet")}


def main() -> None:
    ensure_v2_dirs()
    v1_mf = load_json(Path("results/feature_manifest.json"))

    with timer("Collinearity audit (PaySim & IEEE-CIS Group B+C)"):
        ps_corr = audit_collinearity(
            DATA_PROC_DIR / "paysim_features.parquet",
            v1_mf["paysim"]["group_b_temporal"] + v1_mf["paysim"]["group_c_behavioural"],
            threshold=0.90,
        )
        ic_corr = audit_collinearity(
            DATA_PROC_DIR / "ieee_cis_features.parquet",
            v1_mf["ieee_cis"]["group_b_temporal"] + v1_mf["ieee_cis"]["group_c_behavioural"],
            threshold=0.90,
        )

    with timer("Build PaySim V2 Parquet (+relational degrees)"):
        ps_info = build_paysim_v2()
    with timer("Build IEEE-CIS V2 Parquet (+relational degrees)"):
        ic_info = build_ieee_v2()

    # Build V2 feature manifest
    ps_b_pruned = [c for c in v1_mf["paysim"]["group_b_temporal"] if c not in PAYSIM_PRUNE_COLLINEAR]
    ps_c_pruned = [c for c in v1_mf["paysim"]["group_c_behavioural"] if c not in PAYSIM_PRUNE_COLLINEAR]

    manifest_v2 = {
        "paysim": {
            **ps_info,
            "collinear_pairs_ge_0.90": ps_corr,
            "pruned_collinear_cols": PAYSIM_PRUNE_COLLINEAR,
            "group_a_base": v1_mf["paysim"]["group_a_base"],
            "group_b_temporal": ps_b_pruned,
            "group_c_behavioural": ps_c_pruned,
            "group_d_relational": ["dest_past_unique_orig", "orig_past_unique_dest"],
            "categorical_cols": v1_mf["paysim"]["categorical_cols"],
        },
        "ieee_cis": {
            **ic_info,
            "collinear_pairs_ge_0.90": ic_corr,
            "pruned_collinear_cols": [],
            "group_a_base": v1_mf["ieee_cis"]["group_a_base"],
            "group_b_temporal": v1_mf["ieee_cis"]["group_b_temporal"],
            "group_c_behavioural": v1_mf["ieee_cis"]["group_c_behavioural"],
            "group_d_relational": ["c1_past_unique_c2", "c12_past_unique_addr1"],
            "categorical_cols": v1_mf["ieee_cis"]["categorical_cols"],
        },
    }
    save_json(manifest_v2, RESULTS_V2_DIR / "feature_audit_v2.json")
    print(f"PaySim collinear pairs (|r|>=0.90): {len(ps_corr)} | IEEE-CIS collinear pairs (|r|>=0.90): {len(ic_corr)}")
    print("Saved results/v2/feature_audit_v2.json")


if __name__ == "__main__":
    main()
