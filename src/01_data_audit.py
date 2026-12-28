"""Step 01: Data Audit & Exact Non-Overlapping Chronological Split Boundaries.

Audits:
- Row counts, fraud prevalence, missingness, and amount distributions.
- Entity key repetition and missingness:
  * PaySim: nameOrig, nameDest (plus merchant M* vs customer C* breakdown on nameDest).
  * IEEE-CIS: card1, card2, and composite (card1, card2).
- PaySim leakage column diagnostics (isFlaggedFraud, balance-zero artifacts).
- Exact chronological non-overlapping 70% Train / 15% Val / 15% Test timestamp boundaries
  (step hours for PaySim; TransactionDT seconds for IEEE-CIS).

Saves: results/audit_summary.json
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    IEEE_ID_CSV,
    IEEE_TXN_CSV,
    PAYSIM_CSV,
    RESULTS_DIR,
    ensure_dirs,
    make_duckdb_conn,
    save_json,
    sql_path,
    timer,
)


def compute_chronological_boundaries(
    con,
    table_expr: str,
    ts_col: str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Dict[str, Any]:
    """Choose integer timestamp cutoffs (t1, t2) with non-overlapping splits closest to 70/15/15."""
    rows = con.execute(
        f"""
        SELECT
            CAST({ts_col} AS BIGINT) AS ts,
            COUNT(*) AS cnt,
            SUM(CAST(isFraud AS BIGINT)) AS frauds
        FROM {table_expr}
        GROUP BY ts
        ORDER BY ts ASC
        """
    ).fetchall()

    total_rows = sum(r[1] for r in rows)
    target_train = train_frac * total_rows
    target_val_end = (train_frac + val_frac) * total_rows

    cum = 0
    best_t1 = rows[0][0]
    best_t1_diff = float("inf")
    best_t2 = rows[0][0]
    best_t2_diff = float("inf")

    for ts, cnt, _ in rows:
        cum += cnt
        d1 = abs(cum - target_train)
        if d1 < best_t1_diff:
            best_t1_diff = d1
            best_t1 = int(ts)
        d2 = abs(cum - target_val_end)
        if d2 < best_t2_diff:
            best_t2_diff = d2
            best_t2 = int(ts)

    if best_t2 <= best_t1:
        # Fallback to strictly next timestamp if degenerate
        for ts, _, _ in rows:
            if int(ts) > best_t1:
                best_t2 = int(ts)
                break

    splits = {}
    for name, cond in [
        ("train", f"ts <= {best_t1}"),
        ("val", f"ts > {best_t1} AND ts <= {best_t2}"),
        ("test", f"ts > {best_t2}"),
    ]:
        r = con.execute(
            f"""
            WITH agg AS (
                SELECT CAST({ts_col} AS BIGINT) AS ts, isFraud, amount_col
                FROM {table_expr}
            )
            SELECT
                COUNT(*),
                SUM(CAST(isFraud AS BIGINT)),
                MIN(ts),
                MAX(ts),
                SUM(CASE WHEN isFraud = 1 THEN CAST(amount_col AS DOUBLE) ELSE 0.0 END),
                SUM(CAST(amount_col AS DOUBLE))
            FROM agg
            WHERE {cond}
            """
        ).fetchone()
        cnt = int(r[0])
        frauds = int(r[1] or 0)
        splits[name] = {
            "rows": cnt,
            "row_share": float(cnt / total_rows),
            "frauds": frauds,
            "fraud_rate": float(frauds / cnt) if cnt > 0 else 0.0,
            "ts_min": int(r[2]) if r[2] is not None else None,
            "ts_max": int(r[3]) if r[3] is not None else None,
            "fraud_amount_sum": float(r[4] or 0.0),
            "total_amount_sum": float(r[5] or 0.0),
        }

    return {
        "timestamp_col": ts_col,
        "t1_train_max_inclusive": int(best_t1),
        "t2_val_max_inclusive": int(best_t2),
        "n_distinct_timestamps": len(rows),
        "splits": splits,
    }


def audit_paysim(con) -> Dict[str, Any]:
    p = sql_path(PAYSIM_CSV)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE paysim_raw AS
        SELECT
            CAST(step AS INTEGER) AS step,
            type,
            CAST(amount AS DOUBLE) AS amount,
            CAST(amount AS DOUBLE) AS amount_col,
            nameOrig,
            CAST(oldbalanceOrg AS DOUBLE) AS oldbalanceOrg,
            CAST(newbalanceOrig AS DOUBLE) AS newbalanceOrig,
            nameDest,
            CAST(oldbalanceDest AS DOUBLE) AS oldbalanceDest,
            CAST(newbalanceDest AS DOUBLE) AS newbalanceDest,
            CAST(isFraud AS TINYINT) AS isFraud,
            CAST(isFlaggedFraud AS TINYINT) AS isFlaggedFraud
        FROM read_csv_auto('{p}', header=true)
        """
    )

    basic = con.execute(
        """
        SELECT
            COUNT(*),
            SUM(CAST(isFraud AS BIGINT)),
            SUM(CAST(isFlaggedFraud AS BIGINT)),
            MIN(step), MAX(step),
            MIN(amount), MEDIAN(amount), AVG(amount), QUANTILE_CONT(amount, 0.99), MAX(amount),
            SUM(CASE WHEN amount IS NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN nameOrig IS NULL OR nameOrig = '' THEN 1 ELSE 0 END),
            SUM(CASE WHEN nameDest IS NULL OR nameDest = '' THEN 1 ELSE 0 END),
            SUM(CASE WHEN type IS NULL OR type = '' THEN 1 ELSE 0 END)
        FROM paysim_raw
        """
    ).fetchone()
    n_rows = int(basic[0])
    n_fraud = int(basic[1])

    type_rows = con.execute(
        """
        SELECT type, COUNT(*) AS cnt, SUM(CAST(isFraud AS BIGINT)) AS frauds
        FROM paysim_raw
        GROUP BY type
        ORDER BY cnt DESC
        """
    ).fetchall()
    type_dist = {
        r[0]: {"count": int(r[1]), "share": float(r[1] / n_rows), "frauds": int(r[2] or 0)}
        for r in type_rows
    }

    # Entity repetition audit
    def entity_stats(col: str) -> Dict[str, Any]:
        r = con.execute(
            f"""
            WITH c AS (
                SELECT {col} AS k, COUNT(*) AS cnt
                FROM paysim_raw
                WHERE {col} IS NOT NULL AND {col} <> ''
                GROUP BY {col}
            )
            SELECT
                COUNT(*) AS n_unique,
                SUM(CASE WHEN cnt > 1 THEN 1 ELSE 0 END) AS n_repeating_entities,
                SUM(CASE WHEN cnt > 1 THEN cnt ELSE 0 END) AS rows_with_repeating_entity,
                MAX(cnt) AS max_freq,
                AVG(cnt) AS mean_freq,
                MEDIAN(cnt) AS median_freq
            FROM c
            """
        ).fetchone()
        n_uniq = int(r[0])
        return {
            "missing_count": int(n_rows - con.execute(f"SELECT COUNT({col}) FROM paysim_raw").fetchone()[0]),
            "n_unique": n_uniq,
            "unique_ratio": float(n_uniq / n_rows),
            "n_repeating_entities": int(r[1] or 0),
            "pct_entities_repeating": float((r[1] or 0) / n_uniq * 100.0) if n_uniq else 0.0,
            "rows_with_repeating_entity": int(r[2] or 0),
            "pct_rows_repeating_entity": float((r[2] or 0) / n_rows * 100.0),
            "max_freq": int(r[3] or 0),
            "mean_freq": float(r[4] or 0.0),
            "median_freq": float(r[5] or 0.0),
        }

    orig_stats = entity_stats("nameOrig")
    dest_stats = entity_stats("nameDest")

    dest_prefix = con.execute(
        """
        SELECT SUBSTR(nameDest, 1, 1) AS prefix, COUNT(*), SUM(CAST(isFraud AS BIGINT)), COUNT(DISTINCT nameDest)
        FROM paysim_raw
        GROUP BY prefix
        ORDER BY prefix
        """
    ).fetchall()
    dest_breakdown = {
        r[0]: {"rows": int(r[1]), "frauds": int(r[2] or 0), "n_unique": int(r[3])}
        for r in dest_prefix
    }

    # Leakage diagnostics: balance consistency artifacts
    bal_diag = con.execute(
        """
        SELECT
            SUM(CASE WHEN isFraud = 1 AND oldbalanceOrg > 0 AND newbalanceOrig = 0 THEN 1 ELSE 0 END),
            SUM(CASE WHEN isFraud = 1 AND ABS((oldbalanceOrg - amount) - newbalanceOrig) < 0.01 THEN 1 ELSE 0 END),
            SUM(CASE WHEN isFraud = 0 AND oldbalanceOrg > 0 AND newbalanceOrig = 0 THEN 1 ELSE 0 END),
            SUM(CASE WHEN isFraud = 1 AND oldbalanceDest = 0 AND newbalanceDest = 0 THEN 1 ELSE 0 END)
        FROM paysim_raw
        """
    ).fetchone()

    # Exact chronological split
    split_info = compute_chronological_boundaries(con, "paysim_raw", "step")

    # Cross-split entity overlap (Train -> Val, Train -> Test)
    t1 = split_info["t1_train_max_inclusive"]
    t2 = split_info["t2_val_max_inclusive"]
    overlap = {}
    for col in ["nameOrig", "nameDest"]:
        r = con.execute(
            f"""
            WITH tr AS (SELECT DISTINCT {col} AS k FROM paysim_raw WHERE step <= {t1}),
                 va AS (SELECT {col} AS k FROM paysim_raw WHERE step > {t1} AND step <= {t2}),
                 te AS (SELECT {col} AS k FROM paysim_raw WHERE step > {t2})
            SELECT
                (SELECT AVG(CASE WHEN tr.k IS NOT NULL THEN 1.0 ELSE 0.0 END) FROM va LEFT JOIN tr ON va.k = tr.k),
                (SELECT AVG(CASE WHEN tr.k IS NOT NULL THEN 1.0 ELSE 0.0 END) FROM te LEFT JOIN tr ON te.k = tr.k)
            """
        ).fetchone()
        overlap[col] = {
            "val_pct_seen_in_train": float((r[0] or 0.0) * 100.0),
            "test_pct_seen_in_train": float((r[1] or 0.0) * 100.0),
        }

    return {
        "dataset": "PaySim",
        "source_file": PAYSIM_CSV.name,
        "rows": n_rows,
        "columns": 11,
        "frauds": n_fraud,
        "fraud_rate": float(n_fraud / n_rows),
        "isFlaggedFraud_count": int(basic[2] or 0),
        "step_min": int(basic[3]),
        "step_max": int(basic[4]),
        "amount_stats": {
            "min": float(basic[5]),
            "median": float(basic[6]),
            "mean": float(basic[7]),
            "p99": float(basic[8]),
            "max": float(basic[9]),
        },
        "missingness": {
            "amount": int(basic[10]),
            "nameOrig": int(basic[11]),
            "nameDest": int(basic[12]),
            "type": int(basic[13]),
        },
        "transaction_types": type_dist,
        "entity_audit": {
            "nameOrig": orig_stats,
            "nameDest": dest_stats,
            "nameDest_prefix_breakdown": dest_breakdown,
            "cross_split_overlap": overlap,
            "selected_temporal_keys": ["nameDest", "nameOrig"],
            "rationale": (
                "nameDest exhibits heavy repetition (primary behavioural entity key), whereas nameOrig is "
                "near-unique and audited explicitly. Both are tracked strictly causally for Group B/C "
                "features while raw IDs are excluded from models."
            ),
        },
        "balance_leakage_diagnostics": {
            "fraud_drained_to_zero_count": int(bal_diag[0] or 0),
            "fraud_drained_to_zero_pct": float((bal_diag[0] or 0) / n_fraud * 100.0),
            "fraud_exact_orig_balance_match_count": int(bal_diag[1] or 0),
            "fraud_exact_orig_balance_match_pct": float((bal_diag[1] or 0) / n_fraud * 100.0),
            "nonfraud_drained_to_zero_count": int(bal_diag[2] or 0),
            "fraud_zero_dest_both_count": int(bal_diag[3] or 0),
        },
        "chronological_split": split_info,
    }


def audit_ieee_cis(con) -> Dict[str, Any]:
    pt = sql_path(IEEE_TXN_CSV)
    pi = sql_path(IEEE_ID_CSV)
    # Materialize minimal audit table ONCE (avoid re-parsing 683 MB CSV across queries)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW ieee_txn_raw AS
        SELECT * FROM read_csv_auto('{pt}', header=true, sample_size=100000)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ieee_id_min AS
        SELECT CAST(TransactionID AS BIGINT) AS TransactionID
        FROM read_csv_auto('{pi}', header=true, sample_size=100000)
        """
    )
    txn_cols = len(con.execute("DESCRIBE ieee_txn_raw").fetchall())
    id_cols = len(con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{pi}', header=true, sample_size=100000)").fetchall())
    id_rows = int(con.execute("SELECT COUNT(*) FROM ieee_id_min").fetchone()[0])

    # Single-pass missingness count across all 394 txn columns + materialize ieee_joined_min
    col_names = [r[0] for r in con.execute("DESCRIBE ieee_txn_raw").fetchall()]
    miss_exprs = ", ".join(f'AVG(CASE WHEN "{c.replace(chr(34), chr(34)*2)}" IS NULL THEN 1.0 ELSE 0.0 END)' for c in col_names)
    miss_vals = con.execute(f"SELECT {miss_exprs} FROM ieee_txn_raw").fetchone()
    hi_miss_txn = sum(1 for v in miss_vals if v is not None and v > 0.90)

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE ieee_joined_min AS
        SELECT
            CAST(t.TransactionID AS BIGINT) AS TransactionID,
            CAST(t.TransactionDT AS BIGINT) AS TransactionDT,
            CAST(t.TransactionAmt AS DOUBLE) AS amount_col,
            CAST(t.isFraud AS TINYINT) AS isFraud,
            CAST(t.card1 AS BIGINT) AS card1,
            CAST(t.card2 AS DOUBLE) AS card2,
            CASE WHEN t.card2 IS NULL THEN CAST(t.card1 AS VARCHAR) || '_NA'
                 ELSE CAST(t.card1 AS VARCHAR) || '_' || CAST(CAST(t.card2 AS INTEGER) AS VARCHAR)
            END AS card1_card2,
            t.ProductCD,
            CASE WHEN i.TransactionID IS NOT NULL THEN 1 ELSE 0 END AS has_identity
        FROM ieee_txn_raw t
        LEFT JOIN ieee_id_min i ON CAST(t.TransactionID AS BIGINT) = i.TransactionID
        """
    )

    basic = con.execute(
        """
        SELECT
            COUNT(*),
            SUM(CAST(isFraud AS BIGINT)),
            SUM(has_identity),
            MIN(TransactionDT), MAX(TransactionDT),
            MIN(amount_col), MEDIAN(amount_col), AVG(amount_col), QUANTILE_CONT(amount_col, 0.99), MAX(amount_col),
            SUM(CASE WHEN card1 IS NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN card2 IS NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN amount_col IS NULL THEN 1 ELSE 0 END)
        FROM ieee_joined_min
        """
    ).fetchone()
    n_rows = int(basic[0])
    n_fraud = int(basic[1])

    prod_rows = con.execute(
        """
        SELECT ProductCD, COUNT(*) AS cnt, SUM(CAST(isFraud AS BIGINT)) AS frauds
        FROM ieee_joined_min
        GROUP BY ProductCD
        ORDER BY cnt DESC
        """
    ).fetchall()
    prod_dist = {
        str(r[0]): {"count": int(r[1]), "share": float(r[1] / n_rows), "frauds": int(r[2] or 0)}
        for r in prod_rows
    }

    def entity_stats(col: str) -> Dict[str, Any]:
        missing_cnt = int(con.execute(f"SELECT SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) FROM ieee_joined_min").fetchone()[0])
        r = con.execute(
            f"""
            WITH c AS (
                SELECT {col} AS k, COUNT(*) AS cnt
                FROM ieee_joined_min
                WHERE {col} IS NOT NULL
                GROUP BY {col}
            )
            SELECT
                COUNT(*),
                SUM(CASE WHEN cnt > 1 THEN 1 ELSE 0 END),
                SUM(CASE WHEN cnt > 1 THEN cnt ELSE 0 END),
                MAX(cnt),
                AVG(cnt),
                MEDIAN(cnt)
            FROM c
            """
        ).fetchone()
        n_uniq = int(r[0])
        return {
            "missing_count": missing_cnt,
            "missing_pct": float(missing_cnt / n_rows * 100.0),
            "n_unique": n_uniq,
            "unique_ratio": float(n_uniq / n_rows),
            "n_repeating_entities": int(r[1] or 0),
            "pct_entities_repeating": float((r[1] or 0) / n_uniq * 100.0) if n_uniq else 0.0,
            "rows_with_repeating_entity": int(r[2] or 0),
            "pct_rows_repeating_entity": float((r[2] or 0) / n_rows * 100.0),
            "max_freq": int(r[3] or 0),
            "mean_freq": float(r[4] or 0.0),
            "median_freq": float(r[5] or 0.0),
        }

    card1_stats = entity_stats("card1")
    card2_stats = entity_stats("card2")
    comp_stats = entity_stats("card1_card2")

    split_info = compute_chronological_boundaries(con, "ieee_joined_min", "TransactionDT")
    t1 = split_info["t1_train_max_inclusive"]
    t2 = split_info["t2_val_max_inclusive"]
    overlap = {}
    for col in ["card1", "card1_card2"]:
        r = con.execute(
            f"""
            WITH tr AS (SELECT DISTINCT {col} AS k FROM ieee_joined_min WHERE TransactionDT <= {t1} AND {col} IS NOT NULL),
                 va AS (SELECT {col} AS k FROM ieee_joined_min WHERE TransactionDT > {t1} AND TransactionDT <= {t2}),
                 te AS (SELECT {col} AS k FROM ieee_joined_min WHERE TransactionDT > {t2})
            SELECT
                (SELECT AVG(CASE WHEN tr.k IS NOT NULL THEN 1.0 ELSE 0.0 END) FROM va LEFT JOIN tr ON va.k = tr.k),
                (SELECT AVG(CASE WHEN tr.k IS NOT NULL THEN 1.0 ELSE 0.0 END) FROM te LEFT JOIN tr ON te.k = tr.k)
            """
        ).fetchone()
        overlap[col] = {
            "val_pct_seen_in_train": float((r[0] or 0.0) * 100.0),
            "test_pct_seen_in_train": float((r[1] or 0.0) * 100.0),
        }

    return {
        "dataset": "IEEE-CIS",
        "source_files": [IEEE_TXN_CSV.name, IEEE_ID_CSV.name],
        "rows": n_rows,
        "identity_rows": id_rows,
        "rows_with_identity": int(basic[2]),
        "identity_join_coverage_pct": float(basic[2] / n_rows * 100.0),
        "txn_columns": txn_cols,
        "identity_columns": id_cols,
        "joined_columns": txn_cols + id_cols - 1,
        "txn_columns_gt_90pct_missing": hi_miss_txn,
        "frauds": n_fraud,
        "fraud_rate": float(n_fraud / n_rows),
        "TransactionDT_min": int(basic[3]),
        "TransactionDT_max": int(basic[4]),
        "span_days": float((basic[4] - basic[3]) / 86400.0),
        "amount_stats": {
            "min": float(basic[5]),
            "median": float(basic[6]),
            "mean": float(basic[7]),
            "p99": float(basic[8]),
            "max": float(basic[9]),
        },
        "product_cd_distribution": prod_dist,
        "entity_audit": {
            "card1": card1_stats,
            "card2": card2_stats,
            "card1_card2": comp_stats,
            "cross_split_overlap": overlap,
            "selected_temporal_keys": ["card1_card2", "card1"],
            "rationale": (
                "card1 has zero missingness and high repetition; card2 has slight missingness and sharpens "
                "instrument identity when combined into composite key card1_card2. Both are tracked strictly "
                "causally while raw card1/card2 IDs are excluded from models."
            ),
        },
        "chronological_split": split_info,
    }


def main() -> None:
    ensure_dirs()
    con = make_duckdb_conn(memory_limit="4GB", threads=4)
    try:
        with timer("Audit PaySim"):
            ps = audit_paysim(con)
        with timer("Audit IEEE-CIS"):
            ic = audit_ieee_cis(con)
    finally:
        con.close()

    summary = {"paysim": ps, "ieee_cis": ic}
    out_path = RESULTS_DIR / "audit_summary.json"
    save_json(summary, out_path)
    print(f"\nSaved {out_path}")
    for name, d in summary.items():
        sp = d["chronological_split"]["splits"]
        print(
            f"\n[{name.upper()}] rows={d['rows']:,}, frauds={d['frauds']:,} ({d['fraud_rate']*100:.3f}%)"
        )
        print(
            f"  Splits ({d['chronological_split']['timestamp_col']} <= "
            f"{d['chronological_split']['t1_train_max_inclusive']} | <= "
            f"{d['chronological_split']['t2_val_max_inclusive']}):"
        )
        for s in ["train", "val", "test"]:
            print(
                f"    {s:5s}: {sp[s]['rows']:>9,} ({sp[s]['row_share']*100:5.2f}%) | "
                f"frauds={sp[s]['frauds']:>6,} ({sp[s]['fraud_rate']*100:.3f}%) | "
                f"ts=[{sp[s]['ts_min']}, {sp[s]['ts_max']}]"
            )
    print("\nPaySim entity repetition:")
    for k in ["nameOrig", "nameDest"]:
        e = ps["entity_audit"][k]
        print(f"  {k}: unique={e['n_unique']:,}, rows_repeating={e['pct_rows_repeating_entity']:.2f}%, max_freq={e['max_freq']:,}")
    print("PaySim drained-to-zero fraud:", ps["balance_leakage_diagnostics"]["fraud_drained_to_zero_pct"], "%")
    print("\nIEEE-CIS entity repetition:")
    for k in ["card1", "card2", "card1_card2"]:
        e = ic["entity_audit"][k]
        print(f"  {k}: missing={e['missing_pct']:.2f}%, unique={e['n_unique']:,}, rows_repeating={e['pct_rows_repeating_entity']:.2f}%, max_freq={e['max_freq']:,}")


if __name__ == "__main__":
    main()
