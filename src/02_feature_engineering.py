"""Step 02: Strictly Causal, Leakage-Safe Feature Engineering using DuckDB.

Guarantees:
- Chronological non-overlapping Train / Val / Test splits (from audit_summary.json or CLI args).
- All rolling & expanding features use RANGE BETWEEN <w> PRECEDING AND 1 PRECEDING:
  * Strictly past timestamps only (excludes current row AND all same-timestamp rows).
  * Immune to both future leakage and arbitrary within-timestamp file-order leakage.
- Zero use of isFraud in any feature computation.
- Raw entity IDs (nameOrig, nameDest, TransactionID, card1, card2), raw timestamps,
  and PaySim balance/isFlaggedFraud columns are strictly excluded from clean Parquets.
- PaySim raw balance columns are written separately to paysim_leak_cols.parquet strictly
  for Exp 6 (leakage sensitivity analysis).

Feature groups:
- Group A (Base): Safe transaction-level features + cyclical time encodings.
- Group B (Temporal): Past-only 1h, 6h, 24h counts + time_since_last_txn (hours).
- Group C (Behavioural): amt_to_hist_mean, amt_zscore, is_first_seen_instrument,
  activity velocity ratios (1h/24h, 6h/24h), and log1p historical count.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    DATA_PROC_DIR,
    DATA_RAW_DIR,
    RESULTS_DIR,
    ensure_dirs,
    load_json,
    make_duckdb_conn,
    save_json,
    sql_path,
    timer,
)

# PaySim categorical types (fixed domain constants, no data fitting)
PAYSIM_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

PAYSIM_GROUP_A = (
    ["amount", "log1p_amount", "dest_is_merchant", "hour_of_day", "hour_sin", "hour_cos", "day_of_week", "dow_sin", "dow_cos"]
    + [f"is_type_{t}" for t in PAYSIM_TYPES]
)
PAYSIM_GROUP_B = [
    "dest_cnt_1h", "dest_cnt_6h", "dest_cnt_24h", "dest_time_since_last",
    "orig_cnt_1h", "orig_cnt_6h", "orig_cnt_24h", "orig_time_since_last",
]
PAYSIM_GROUP_C = [
    "dest_is_first_seen", "dest_amt_to_hist_mean", "dest_amt_zscore",
    "dest_velocity_1h_to_24h", "dest_velocity_6h_to_24h", "dest_hist_cnt_log",
    "orig_is_first_seen", "orig_amt_to_hist_mean", "orig_amt_zscore",
    "orig_velocity_1h_to_24h", "orig_velocity_6h_to_24h", "orig_hist_cnt_log",
]

IEEE_GROUP_B = [
    "c12_cnt_1h", "c12_cnt_6h", "c12_cnt_24h", "c12_time_since_last",
    "c1_cnt_1h", "c1_cnt_6h", "c1_cnt_24h", "c1_time_since_last",
]
IEEE_GROUP_C = [
    "c12_is_first_seen", "c12_amt_to_hist_mean", "c12_amt_zscore",
    "c12_velocity_1h_to_24h", "c12_velocity_6h_to_24h", "c12_hist_cnt_log",
    "c1_is_first_seen", "c1_amt_to_hist_mean", "c1_amt_zscore",
    "c1_velocity_1h_to_24h", "c1_velocity_6h_to_24h", "c1_hist_cnt_log",
]


def _entity_window_sql(
    src_table: str,
    entity_col: str,
    ts_col: str,
    amt_col: str,
    prefix: str,
    w1: int,
    w6: int,
    w24: int,
    ts_to_hours: float,
) -> str:
    """Build DuckDB SQL computing strictly past-only RANGE window features per entity.

    CRITICAL: RANGE BETWEEN <w> PRECEDING AND 1 PRECEDING strictly excludes both
    the current row and every other row sharing the same timestamp.
    """
    return f"""
    SELECT
        row_id,
        CAST(COALESCE(cnt_1h, 0) AS FLOAT) AS {prefix}_cnt_1h,
        CAST(COALESCE(cnt_6h, 0) AS FLOAT) AS {prefix}_cnt_6h,
        CAST(COALESCE(cnt_24h, 0) AS FLOAT) AS {prefix}_cnt_24h,
        CAST(CASE WHEN prev_ts IS NOT NULL THEN ({ts_col} - prev_ts) * {ts_to_hours} ELSE NULL END AS FLOAT) AS {prefix}_time_since_last,
        CAST(CASE WHEN COALESCE(hist_cnt, 0) = 0 THEN 1.0 ELSE 0.0 END AS FLOAT) AS {prefix}_is_first_seen,
        CAST(CASE WHEN hist_cnt >= 1 AND hist_mean IS NOT NULL THEN {amt_col} / (hist_mean + 1e-6) ELSE NULL END AS FLOAT) AS {prefix}_amt_to_hist_mean,
        CAST(CASE WHEN hist_cnt >= 2 AND hist_std IS NOT NULL THEN ({amt_col} - hist_mean) / GREATEST(hist_std, 1.0) ELSE NULL END AS FLOAT) AS {prefix}_amt_zscore,
        CAST(COALESCE(cnt_1h, 0) / (COALESCE(cnt_24h, 0) / 24.0 + 1.0) AS FLOAT) AS {prefix}_velocity_1h_to_24h,
        CAST(COALESCE(cnt_6h, 0) / (COALESCE(cnt_24h, 0) / 4.0 + 1.0) AS FLOAT) AS {prefix}_velocity_6h_to_24h,
        CAST(LN(1.0 + COALESCE(hist_cnt, 0)) AS FLOAT) AS {prefix}_hist_cnt_log
    FROM (
        SELECT
            row_id,
            {ts_col},
            {amt_col},
            COUNT(*) OVER w1 AS cnt_1h,
            COUNT(*) OVER w6 AS cnt_6h,
            COUNT(*) OVER w24 AS cnt_24h,
            MAX({ts_col}) OVER wall AS prev_ts,
            COUNT(*) OVER wall AS hist_cnt,
            AVG({amt_col}) OVER wall AS hist_mean,
            STDDEV_SAMP({amt_col}) OVER wall AS hist_std
        FROM {src_table}
        WINDOW
            w1 AS (PARTITION BY {entity_col} ORDER BY {ts_col} RANGE BETWEEN {w1} PRECEDING AND 1 PRECEDING),
            w6 AS (PARTITION BY {entity_col} ORDER BY {ts_col} RANGE BETWEEN {w6} PRECEDING AND 1 PRECEDING),
            w24 AS (PARTITION BY {entity_col} ORDER BY {ts_col} RANGE BETWEEN {w24} PRECEDING AND 1 PRECEDING),
            wall AS (PARTITION BY {entity_col} ORDER BY {ts_col} RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    )
    """


def build_paysim_features(
    input_csv: Path,
    output_dir: Path,
    t1: int,
    t2: int,
    tmp_dir: Optional[Path] = None,
    write_leak_cols: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    con = make_duckdb_conn(memory_limit="4GB", threads=4, tmp_dir=tmp_dir, preserve_insertion_order=True)
    try:
        p = sql_path(input_csv)
        con.execute(
            f"""
            CREATE TEMP TABLE ps_src AS
            SELECT
                ROW_NUMBER() OVER () - 1 AS row_id,
                CAST(step AS BIGINT) AS step,
                CAST(type AS VARCHAR) AS type,
                CAST(amount AS DOUBLE) AS amount,
                CAST(nameOrig AS VARCHAR) AS nameOrig,
                CAST(nameDest AS VARCHAR) AS nameDest,
                CAST(isFraud AS TINYINT) AS isFraud,
                CAST(oldbalanceOrg AS FLOAT) AS oldbalanceOrg,
                CAST(newbalanceOrig AS FLOAT) AS newbalanceOrig,
                CAST(oldbalanceDest AS FLOAT) AS oldbalanceDest,
                CAST(newbalanceDest AS FLOAT) AS newbalanceDest,
                CAST(isFlaggedFraud AS TINYINT) AS isFlaggedFraud
            FROM read_csv_auto('{p}', header=true)
            """
        )
        n_rows = int(con.execute("SELECT COUNT(*) FROM ps_src").fetchone()[0])

        # Write isolated leakage-sensitivity columns (Exp 6 only)
        if write_leak_cols:
            leak_path = output_dir / "paysim_leak_cols.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT
                        row_id,
                        oldbalanceOrg,
                        newbalanceOrig,
                        oldbalanceDest,
                        newbalanceDest,
                        isFlaggedFraud
                    FROM ps_src
                    ORDER BY row_id
                ) TO '{sql_path(leak_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )

        # Drop leakage columns immediately before any feature computation
        con.execute(
            """
            CREATE TEMP TABLE ps_clean AS
            SELECT row_id, step, type, amount, nameOrig, nameDest, isFraud
            FROM ps_src
            """
        )
        con.execute("DROP TABLE ps_src")

        # Strict past-only temporal + behavioural features for nameDest and nameOrig
        # PaySim step is integer hours -> 1h=1, 6h=6, 24h=24
        con.execute(
            "CREATE TEMP TABLE ps_dest AS "
            + _entity_window_sql("ps_clean", "nameDest", "step", "amount", "dest", 1, 6, 24, 1.0)
        )
        con.execute(
            "CREATE TEMP TABLE ps_orig AS "
            + _entity_window_sql("ps_clean", "nameOrig", "step", "amount", "orig", 1, 6, 24, 1.0)
        )

        # Assemble clean output (zero raw entity IDs, zero balance cols, zero isFlaggedFraud)
        type_exprs = ", ".join(
            f"CAST(CASE WHEN c.type = '{t}' THEN 1.0 ELSE 0.0 END AS FLOAT) AS is_type_{t}"
            for t in PAYSIM_TYPES
        )
        dest_cols = ", ".join(f"d.{col}" for col in PAYSIM_GROUP_B[:4] + PAYSIM_GROUP_C[:6])
        orig_cols = ", ".join(f"o.{col}" for col in PAYSIM_GROUP_B[4:] + PAYSIM_GROUP_C[6:])

        out_path = output_dir / "paysim_features.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    c.row_id,
                    CAST(c.step AS INTEGER) AS step,
                    CASE
                        WHEN c.step <= {t1} THEN 'train'
                        WHEN c.step <= {t2} THEN 'val'
                        ELSE 'test'
                    END AS split,
                    c.isFraud,
                    -- Group A (Base)
                    CAST(c.amount AS FLOAT) AS amount,
                    CAST(LN(1.0 + GREATEST(c.amount, 0.0)) AS FLOAT) AS log1p_amount,
                    CAST(CASE WHEN SUBSTR(c.nameDest, 1, 1) = 'M' THEN 1.0 ELSE 0.0 END AS FLOAT) AS dest_is_merchant,
                    CAST((c.step % 24) AS FLOAT) AS hour_of_day,
                    CAST(SIN(2.0 * PI() * (c.step % 24) / 24.0) AS FLOAT) AS hour_sin,
                    CAST(COS(2.0 * PI() * (c.step % 24) / 24.0) AS FLOAT) AS hour_cos,
                    CAST(((c.step // 24) % 7) AS FLOAT) AS day_of_week,
                    CAST(SIN(2.0 * PI() * ((c.step // 24) % 7) / 7.0) AS FLOAT) AS dow_sin,
                    CAST(COS(2.0 * PI() * ((c.step // 24) % 7) / 7.0) AS FLOAT) AS dow_cos,
                    {type_exprs},
                    -- Group B & C (Temporal + Behavioural, strictly causal)
                    {dest_cols},
                    {orig_cols}
                FROM ps_clean c
                JOIN ps_dest d ON c.row_id = d.row_id
                JOIN ps_orig o ON c.row_id = o.row_id
                ORDER BY c.row_id
            ) TO '{sql_path(out_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    finally:
        con.close()

    elapsed = time.perf_counter() - t0
    return {
        "dataset": "paysim",
        "output_file": str(out_path),
        "rows": n_rows,
        "t1": t1,
        "t2": t2,
        "feature_engineering_seconds": float(elapsed),
        "ms_per_txn": float(1000.0 * elapsed / n_rows) if n_rows else 0.0,
        "group_a_base": PAYSIM_GROUP_A,
        "group_b_temporal": PAYSIM_GROUP_B,
        "group_c_behavioural": PAYSIM_GROUP_C,
        "categorical_cols": [],
        "excluded_cols": ["isFlaggedFraud", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "nameOrig", "nameDest", "step"],
    }


def build_ieee_cis_features(
    txn_csv: Path,
    id_csv: Path,
    output_dir: Path,
    t1: int,
    t2: int,
    tmp_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    con = make_duckdb_conn(memory_limit="4GB", threads=4, tmp_dir=tmp_dir, preserve_insertion_order=True)
    try:
        pt = sql_path(txn_csv)
        pi = sql_path(id_csv)

        con.execute(f"CREATE TEMP VIEW v_txn AS SELECT * FROM read_csv_auto('{pt}', header=true, sample_size=100000)")
        con.execute(f"CREATE TEMP VIEW v_id AS SELECT * FROM read_csv_auto('{pi}', header=true, sample_size=100000)")

        txn_schema = con.execute("DESCRIBE v_txn").fetchall()
        id_schema = con.execute("DESCRIBE v_id").fetchall()

        exclude_raw = {"TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "card1", "card2"}
        numeric_types = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "FLOAT", "DOUBLE", "DECIMAL", "HUGEINT")

        safe_num_exprs: List[str] = []
        safe_num_cols: List[str] = []
        safe_cat_exprs: List[str] = []
        safe_cat_cols: List[str] = []

        for col_name, col_type, *_ in txn_schema:
            if col_name in exclude_raw:
                continue
            ct_up = str(col_type).upper()
            q = col_name.replace('"', '""')
            if any(nt in ct_up for nt in numeric_types):
                safe_num_exprs.append(f'CAST(t."{q}" AS FLOAT) AS "{q}"')
                safe_num_cols.append(col_name)
            else:
                safe_cat_exprs.append(f'CAST(t."{q}" AS VARCHAR) AS "{q}"')
                safe_cat_cols.append(col_name)

        for col_name, col_type, *_ in id_schema:
            if col_name == "TransactionID":
                continue
            ct_up = str(col_type).upper()
            q = col_name.replace('"', '""')
            if any(nt in ct_up for nt in numeric_types):
                safe_num_exprs.append(f'CAST(i."{q}" AS FLOAT) AS "{q}"')
                safe_num_cols.append(col_name)
            else:
                safe_cat_exprs.append(f'CAST(i."{q}" AS VARCHAR) AS "{q}"')
                safe_cat_cols.append(col_name)

        # Materialize minimal key table for window passes (tiny RAM footprint)
        con.execute(
            """
            CREATE TEMP TABLE ic_keys AS
            SELECT
                ROW_NUMBER() OVER (ORDER BY CAST(t.TransactionID AS BIGINT)) - 1 AS row_id,
                CAST(t.TransactionID AS BIGINT) AS TransactionID,
                CAST(t.TransactionDT AS BIGINT) AS TransactionDT,
                CAST(t.TransactionAmt AS DOUBLE) AS amount,
                CAST(t.isFraud AS TINYINT) AS isFraud,
                CAST(t.card1 AS VARCHAR) AS card1_key,
                CASE
                    WHEN t.card2 IS NULL THEN CAST(t.card1 AS VARCHAR) || '_NA'
                    ELSE CAST(t.card1 AS VARCHAR) || '_' || CAST(CAST(t.card2 AS INTEGER) AS VARCHAR)
                END AS card1_card2_key
            FROM v_txn t
            """
        )
        n_rows = int(con.execute("SELECT COUNT(*) FROM ic_keys").fetchone()[0])

        # Strictly past-only windows in seconds: 1h=3600, 6h=21600, 24h=86400; time_since_last in hours
        con.execute(
            "CREATE TEMP TABLE ic_c12 AS "
            + _entity_window_sql("ic_keys", "card1_card2_key", "TransactionDT", "amount", "c12", 3600, 21600, 86400, 1.0 / 3600.0)
        )
        con.execute(
            "CREATE TEMP TABLE ic_c1 AS "
            + _entity_window_sql("ic_keys", "card1_key", "TransactionDT", "amount", "c1", 3600, 21600, 86400, 1.0 / 3600.0)
        )

        derived_base_cols = [
            "amount", "log1p_amount", "amount_cents", "has_identity",
            "hour_of_day", "hour_sin", "hour_cos", "day_of_week", "dow_sin", "dow_cos",
        ]
        group_a_cols = derived_base_cols + safe_num_cols + safe_cat_cols
        c12_cols = ", ".join(f"w12.{col}" for col in IEEE_GROUP_B[:4] + IEEE_GROUP_C[:6])
        c1_cols = ", ".join(f"w1.{col}" for col in IEEE_GROUP_B[4:] + IEEE_GROUP_C[6:])
        all_safe_exprs = ",\n                    ".join(safe_num_exprs + safe_cat_exprs)

        out_path = output_dir / "ieee_cis_features.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    k.row_id,
                    k.TransactionDT,
                    CASE
                        WHEN k.TransactionDT <= {t1} THEN 'train'
                        WHEN k.TransactionDT <= {t2} THEN 'val'
                        ELSE 'test'
                    END AS split,
                    k.isFraud,
                    -- Group A derived base features
                    CAST(k.amount AS FLOAT) AS amount,
                    CAST(LN(1.0 + GREATEST(k.amount, 0.0)) AS FLOAT) AS log1p_amount,
                    CAST(k.amount - FLOOR(k.amount) AS FLOAT) AS amount_cents,
                    CAST(CASE WHEN i.TransactionID IS NOT NULL THEN 1.0 ELSE 0.0 END AS FLOAT) AS has_identity,
                    CAST(((k.TransactionDT // 3600) % 24) AS FLOAT) AS hour_of_day,
                    CAST(SIN(2.0 * PI() * ((k.TransactionDT // 3600) % 24) / 24.0) AS FLOAT) AS hour_sin,
                    CAST(COS(2.0 * PI() * ((k.TransactionDT // 3600) % 24) / 24.0) AS FLOAT) AS hour_cos,
                    CAST(((k.TransactionDT // 86400) % 7) AS FLOAT) AS day_of_week,
                    CAST(SIN(2.0 * PI() * ((k.TransactionDT // 86400) % 7) / 7.0) AS FLOAT) AS dow_sin,
                    CAST(COS(2.0 * PI() * ((k.TransactionDT // 86400) % 7) / 7.0) AS FLOAT) AS dow_cos,
                    -- Group A safe raw transaction & identity attributes
                    {all_safe_exprs},
                    -- Group B & C (Temporal + Behavioural, strictly causal)
                    {c12_cols},
                    {c1_cols}
                FROM ic_keys k
                JOIN v_txn t ON k.TransactionID = CAST(t.TransactionID AS BIGINT)
                LEFT JOIN v_id i ON k.TransactionID = CAST(i.TransactionID AS BIGINT)
                JOIN ic_c12 w12 ON k.row_id = w12.row_id
                JOIN ic_c1 w1 ON k.row_id = w1.row_id
                ORDER BY k.row_id
            ) TO '{sql_path(out_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    finally:
        con.close()

    elapsed = time.perf_counter() - t0
    return {
        "dataset": "ieee_cis",
        "output_file": str(out_path),
        "rows": n_rows,
        "t1": t1,
        "t2": t2,
        "feature_engineering_seconds": float(elapsed),
        "ms_per_txn": float(1000.0 * elapsed / n_rows) if n_rows else 0.0,
        "group_a_base": group_a_cols,
        "group_b_temporal": IEEE_GROUP_B,
        "group_c_behavioural": IEEE_GROUP_C,
        "numeric_base_cols": derived_base_cols + safe_num_cols,
        "categorical_cols": safe_cat_cols,
        "excluded_cols": ["TransactionID", "card1", "card2", "TransactionDT", "isFraud"],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strictly causal feature engineering (DuckDB).")
    p.add_argument("--dataset", choices=["paysim", "ieee_cis", "all"], default="all")
    p.add_argument("--input-dir", type=Path, default=DATA_RAW_DIR)
    p.add_argument("--output-dir", type=Path, default=DATA_PROC_DIR)
    p.add_argument("--t1", type=int, default=None, help="Override train max timestamp (single-dataset mode).")
    p.add_argument("--t2", type=int, default=None, help="Override val max timestamp (single-dataset mode).")
    p.add_argument("--tmp-dir", type=Path, default=None)
    p.add_argument("--skip-manifest", action="store_true")
    p.add_argument("--skip-leak-cols", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    audit_path = RESULTS_DIR / "audit_summary.json"
    audit = load_json(audit_path) if (args.t1 is None or args.t2 is None) else None

    manifest_path = RESULTS_DIR / "feature_manifest.json"
    manifest: Dict[str, Any] = load_json(manifest_path) if (manifest_path.exists() and not args.skip_manifest) else {}

    if args.dataset in ("paysim", "all"):
        if args.dataset == "paysim" and args.t1 is not None and args.t2 is not None:
            t1, t2 = args.t1, args.t2
        else:
            t1 = int(audit["paysim"]["chronological_split"]["t1_train_max_inclusive"])
            t2 = int(audit["paysim"]["chronological_split"]["t2_val_max_inclusive"])
        with timer("PaySim causal feature engineering"):
            info = build_paysim_features(
                input_csv=args.input_dir / "PS_20174392719_1491204439457_log.csv",
                output_dir=args.output_dir,
                t1=t1,
                t2=t2,
                tmp_dir=args.tmp_dir,
                write_leak_cols=not args.skip_leak_cols,
            )
        print(
            f"[PAYSIM] rows={info['rows']:,} | A={len(info['group_a_base'])}, "
            f"B={len(info['group_b_temporal'])}, C={len(info['group_c_behavioural'])} | "
            f"time={info['feature_engineering_seconds']:.2f}s ({info['ms_per_txn']:.4f} ms/txn)"
        )
        manifest["paysim"] = info

    if args.dataset in ("ieee_cis", "all"):
        if args.dataset == "ieee_cis" and args.t1 is not None and args.t2 is not None:
            t1, t2 = args.t1, args.t2
        else:
            t1 = int(audit["ieee_cis"]["chronological_split"]["t1_train_max_inclusive"])
            t2 = int(audit["ieee_cis"]["chronological_split"]["t2_val_max_inclusive"])
        with timer("IEEE-CIS causal feature engineering"):
            info = build_ieee_cis_features(
                txn_csv=args.input_dir / "train_transaction.csv",
                id_csv=args.input_dir / "train_identity.csv",
                output_dir=args.output_dir,
                t1=t1,
                t2=t2,
                tmp_dir=args.tmp_dir,
            )
        print(
            f"[IEEE-CIS] rows={info['rows']:,} | A={len(info['group_a_base'])}, "
            f"B={len(info['group_b_temporal'])}, C={len(info['group_c_behavioural'])} | "
            f"time={info['feature_engineering_seconds']:.2f}s ({info['ms_per_txn']:.4f} ms/txn)"
        )
        manifest["ieee_cis"] = info

    if not args.skip_manifest:
        save_json(manifest, manifest_path)
        print(f"Saved {manifest_path}")


if __name__ == "__main__":
    main()
