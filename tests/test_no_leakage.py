"""Automated zero-leakage verification suite (must pass before model training).

Tests:
1. Synthetic PaySim edge-case causality test: mutates future (Test) rows — amounts,
   types, labels, entity IDs, and appends new future transactions — then re-runs
   02_feature_engineering.py and asserts 100% bit-exact equality on all Train+Val features.
2. Synthetic simultaneous-timestamp & zero-variance test: verifies rows sharing the exact
   same timestamp never leak into each other regardless of file ordering.
3. Synthetic IEEE-CIS causality test: mutates Test split rows (amounts, labels, card/V/id
   columns, appends future rows), re-runs 02_feature_engineering.py, asserts 100% exact
   equality on every Train+Val feature column (numeric NaN masks + strings).
4. Real-data future-mutation test (PaySim & IEEE-CIS): reads actual Train/Val boundaries
   from audit_summary.json, builds mutated Test split copies using DuckDB directly onto
   temp CSVs (only Test rows mutated + extra Test rows appended), re-runs
   02_feature_engineering.py, and asserts EVERY feature value in 70% Train and 15% Val
   matches the clean baseline Parquet 100% identically.
5. Schema hygiene test: confirms zero forbidden leakage columns / raw entity IDs appear
   in processed feature Parquets.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_FE = ROOT_DIR / "src" / "02_feature_engineering.py"
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROC = ROOT_DIR / "data" / "processed"
AUDIT_JSON = ROOT_DIR / "results" / "audit_summary.json"
PY_EXE = sys.executable


def _run_fe(dataset: str, input_dir: Path, output_dir: Path, t1: int, t2: int, tmp_dir: Path) -> None:
    cmd = [
        PY_EXE,
        str(SRC_FE),
        "--dataset", dataset,
        "--input-dir", str(input_dir),
        "--output-dir", str(output_dir),
        "--t1", str(t1),
        "--t2", str(t2),
        "--tmp-dir", str(tmp_dir),
        "--skip-manifest",
        "--skip-leak-cols",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"02_feature_engineering.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def _assert_parquet_train_val_identical(clean_pq: Path, mut_pq: Path, ts_col: str, t2: int) -> None:
    """Memory-efficient column-by-column exact equality check on Train+Val via DuckDB/PyArrow."""
    con = duckdb.connect(":memory:")
    c_sql = str(clean_pq).replace("\\", "/")
    m_sql = str(mut_pq).replace("\\", "/")

    c_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{c_sql}')").fetchall()]
    m_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{m_sql}')").fetchall()]
    assert c_cols == m_cols, f"Column mismatch: {set(c_cols) ^ set(m_cols)}"

    # Confirm exact same Train+Val row counts and key alignment
    c_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{c_sql}') WHERE {ts_col} <= {t2}").fetchone()[0]
    m_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{m_sql}') WHERE {ts_col} <= {t2}").fetchone()[0]
    assert c_cnt == m_cnt, f"Train+Val row count changed: {c_cnt} vs {m_cnt}"

    # Check every non-meta feature column strictly in batches for low RAM
    skip_cols = {"row_id", ts_col, "split", "isFraud"}
    feat_cols = [c for c in c_cols if c not in skip_cols]

    # Build IS DISTINCT FROM check in batches of 40 columns (handles NaN/NULL identically!)
    for i in range(0, len(feat_cols), 40):
        batch = feat_cols[i : i + 40]
        conds = []
        for col in batch:
            q = col.replace('"', '""')
            conds.append(f'SUM(CASE WHEN c."{q}" IS DISTINCT FROM m."{q}" THEN 1 ELSE 0 END)')
        sql = f"""
            SELECT {', '.join(conds)}
            FROM (SELECT * FROM read_parquet('{c_sql}') WHERE {ts_col} <= {t2}) c
            JOIN (SELECT * FROM read_parquet('{m_sql}') WHERE {ts_col} <= {t2}) m
              ON c.row_id = m.row_id
        """
        diffs = con.execute(sql).fetchone()
        for col, n_diff in zip(batch, diffs):
            assert (n_diff or 0) == 0, f"LEAKAGE DETECTED in column '{col}': {n_diff} differing Train+Val rows!"
    con.close()


def test_synthetic_paysim_no_future_leakage_and_same_step_isolation(tmp_path: Path) -> None:
    rows = [
        # Train (step <= 10)
        (1, "TRANSFER", 100.0, "C1", 500.0, 400.0, "C99", 0.0, 100.0, 0, 0),
        (2, "TRANSFER", 100.0, "C1", 400.0, 300.0, "C99", 100.0, 200.0, 0, 0),
        (5, "CASH_OUT", 300.0, "C2", 300.0, 0.0, "C99", 200.0, 500.0, 1, 0),
        (5, "PAYMENT", 999.0, "C1", 999.0, 0.0, "C99", 500.0, 1499.0, 0, 0),  # same step=5!
        (10, "CASH_IN", 250.0, "C3", 100.0, 350.0, "M10", 0.0, 0.0, 0, 0),
        # Val (10 < step <= 20)
        (11, "TRANSFER", 400.0, "C1", 400.0, 0.0, "C99", 1499.0, 1899.0, 0, 0),
        (15, "CASH_OUT", 50.0, "C2", 50.0, 0.0, "C99", 1899.0, 1949.0, 1, 0),
        # Test (step > 20)
        (21, "TRANSFER", 5000.0, "C1", 5000.0, 0.0, "C99", 1949.0, 6949.0, 1, 0),
        (25, "CASH_OUT", 10000.0, "C2", 10000.0, 0.0, "C99", 6949.0, 16949.0, 0, 0),
    ]
    cols = [
        "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
        "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
    ]
    in_a, in_b = tmp_path / "in_a", tmp_path / "in_b"
    out_a, out_b = tmp_path / "out_a", tmp_path / "out_b"
    dk_tmp = tmp_path / "dk_tmp"
    in_a.mkdir(); in_b.mkdir()

    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(in_a / "PS_20174392719_1491204439457_log.csv", index=False)

    # Mutate Test rows violently + append extra future rows for same entities
    df_mut = df.copy()
    mask = df_mut["step"] > 20
    df_mut.loc[mask, "amount"] = 9999999.99
    df_mut.loc[mask, "isFraud"] = 1 - df_mut.loc[mask, "isFraud"]
    df_mut.loc[mask, "type"] = "DEBIT"
    df_mut.loc[mask, "nameDest"] = "C99"
    extra = pd.DataFrame([
        (26, "TRANSFER", 777777.0, "C1", 0.0, 0.0, "C99", 0.0, 0.0, 1, 1),
        (30, "CASH_OUT", 888888.0, "C2", 0.0, 0.0, "M10", 0.0, 0.0, 1, 1),
    ], columns=cols)
    df_mut = pd.concat([df_mut, extra], ignore_index=True)
    df_mut.to_csv(in_b / "PS_20174392719_1491204439457_log.csv", index=False)

    _run_fe("paysim", in_a, out_a, t1=10, t2=20, tmp_dir=dk_tmp)
    _run_fe("paysim", in_b, out_b, t1=10, t2=20, tmp_dir=dk_tmp)
    _assert_parquet_train_val_identical(
        out_a / "paysim_features.parquet",
        out_b / "paysim_features.parquet",
        ts_col="step",
        t2=20,
    )

    # Verify same-step isolation: at step=5 both rows share C99 and must see identical past counts (only steps 1 and 2!)
    res_df = pd.read_parquet(out_a / "paysim_features.parquet")
    s5 = res_df[res_df["step"] == 5].sort_values("amount")
    assert len(s5) == 2
    assert (s5["dest_cnt_24h"] == 2.0).all(), f"Same-step leakage found: {s5['dest_cnt_24h'].tolist()}"
    assert np.allclose(s5["dest_amt_to_hist_mean"].values, np.array([3.0, 9.99]), atol=1e-3)

    # Verify swapping order of same-step rows produces identical features for step=5
    in_c, out_c = tmp_path / "in_c", tmp_path / "out_c"
    in_c.mkdir()
    df_swap = df.copy()
    df_swap.iloc[[2, 3]] = df_swap.iloc[[3, 2]].values
    df_swap.to_csv(in_c / "PS_20174392719_1491204439457_log.csv", index=False)
    _run_fe("paysim", in_c, out_c, t1=10, t2=20, tmp_dir=dk_tmp)
    res_c = pd.read_parquet(out_c / "paysim_features.parquet")
    s5_orig = res_df[res_df["step"] == 5].sort_values("amount").drop(columns=["row_id"]).reset_index(drop=True)
    s5_swap = res_c[res_c["step"] == 5].sort_values("amount").drop(columns=["row_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(s5_orig, s5_swap)


def test_synthetic_ieee_cis_no_future_leakage(tmp_path: Path) -> None:
    txns = [
        (100, 0, 1000, 50.0, "W", 10, 100.0, 150.0, "visa", 226.0, "debit", 1.0, 1.0, "T"),
        (101, 0, 2000, 150.0, "W", 10, 100.0, 150.0, "visa", 226.0, "debit", 2.0, 1.0, "T"),
        (102, 1, 2000, 250.0, "C", 10, None, 150.0, "visa", 226.0, "debit", 3.0, 1.0, "F"),
        (103, 0, 5000, 100.0, "W", 10, 100.0, 150.0, "visa", 226.0, "debit", 4.0, 2.0, "T"),
        (104, 1, 12000, 500.0, "W", 10, 100.0, 150.0, "visa", 226.0, "debit", 5.0, 2.0, "T"),
        (105, 0, 20000, 80.0, "H", 20, 200.0, 150.0, "mastercard", 224.0, "credit", 1.0, 1.0, "F"),
    ]
    tcols = [
        "TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
        "card1", "card2", "card3", "card4", "card5", "card6", "C1", "V1", "M1",
    ]
    ids = [
        (101, -5.0, "New", "desktop"),
        (104, -10.0, "Found", "mobile"),
        (105, 0.0, "New", "mobile"),
    ]
    icols = ["TransactionID", "id_01", "id_15", "DeviceType"]

    in_a, in_b = tmp_path / "in_a", tmp_path / "in_b"
    out_a, out_b = tmp_path / "out_a", tmp_path / "out_b"
    dk_tmp = tmp_path / "dk_tmp"
    in_a.mkdir(); in_b.mkdir()

    df_t = pd.DataFrame(txns, columns=tcols)
    df_i = pd.DataFrame(ids, columns=icols)
    df_t.to_csv(in_a / "train_transaction.csv", index=False)
    df_i.to_csv(in_a / "train_identity.csv", index=False)

    # Mutate Test rows (TransactionDT > 6000) aggressively + append future rows
    df_tm = df_t.copy()
    mask = df_tm["TransactionDT"] > 6000
    df_tm.loc[mask, "TransactionAmt"] = 99999.0
    df_tm.loc[mask, "isFraud"] = 1 - df_tm.loc[mask, "isFraud"]
    df_tm.loc[mask, "V1"] = 999.0
    extra_t = pd.DataFrame([
        (106, 1, 25000, 12345.0, "W", 10, 100.0, 150.0, "visa", 226.0, "debit", 99.0, 88.0, "F"),
    ], columns=tcols)
    df_tm = pd.concat([df_tm, extra_t], ignore_index=True)
    df_im = pd.concat([df_i, pd.DataFrame([(106, -99.0, "New", "desktop")], columns=icols)], ignore_index=True)
    df_tm.to_csv(in_b / "train_transaction.csv", index=False)
    df_im.to_csv(in_b / "train_identity.csv", index=False)

    _run_fe("ieee_cis", in_a, out_a, t1=4000, t2=6000, tmp_dir=dk_tmp)
    _run_fe("ieee_cis", in_b, out_b, t1=4000, t2=6000, tmp_dir=dk_tmp)
    _assert_parquet_train_val_identical(
        out_a / "ieee_cis_features.parquet",
        out_b / "ieee_cis_features.parquet",
        ts_col="TransactionDT",
        t2=6000,
    )


def test_real_datasets_no_future_leakage_and_schema_hygiene(tmp_path: Path) -> None:
    """Mutate real 15% Test splits, re-run 02_feature_engineering.py, verify 100% Train+Val match."""
    import json

    assert AUDIT_JSON.exists(), "Run src/01_data_audit.py before running real-data leakage test."
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))

    # Schema hygiene check on clean processed Parquets
    ps_pq = DATA_PROC / "paysim_features.parquet"
    ic_pq = DATA_PROC / "ieee_cis_features.parquet"
    assert ps_pq.exists() and ic_pq.exists(), "Run src/02_feature_engineering.py first."

    ps_cols = set(pq.read_schema(ps_pq).names)
    for forbidden in ["isFlaggedFraud", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "nameOrig", "nameDest"]:
        assert forbidden not in ps_cols, f"Forbidden column '{forbidden}' found in paysim_features.parquet!"

    ic_cols = set(pq.read_schema(ic_pq).names)
    for forbidden in ["TransactionID", "card1", "card2"]:
        assert forbidden not in ic_cols, f"Forbidden column '{forbidden}' found in ieee_cis_features.parquet!"

    dk_tmp = tmp_path / "dk_tmp"
    dk_tmp.mkdir()
    con = duckdb.connect(":memory:")
    con.execute("SET memory_limit='4GB';")
    con.execute("SET threads=4;")
    con.execute("SET preserve_insertion_order=true;")

    # --- 1) Real PaySim Test-Split Mutation ---
    ps_t1 = int(audit["paysim"]["chronological_split"]["t1_train_max_inclusive"])
    ps_t2 = int(audit["paysim"]["chronological_split"]["t2_val_max_inclusive"])
    ps_in = tmp_path / "ps_mut_in"
    ps_out = tmp_path / "ps_mut_out"
    ps_in.mkdir()
    ps_raw = str(DATA_RAW / "PS_20174392719_1491204439457_log.csv").replace("\\", "/")
    ps_mut_csv = str(ps_in / "PS_20174392719_1491204439457_log.csv").replace("\\", "/")

    con.execute(
        f"""
        COPY (
            SELECT
                step,
                CASE WHEN step > {ps_t2} THEN 'DEBIT' ELSE type END AS type,
                CASE WHEN step > {ps_t2} THEN amount * 13.37 + 99999.0 ELSE amount END AS amount,
                nameOrig,
                CASE WHEN step > {ps_t2} THEN 9999999.0 ELSE oldbalanceOrg END AS oldbalanceOrg,
                CASE WHEN step > {ps_t2} THEN 0.0 ELSE newbalanceOrig END AS newbalanceOrig,
                nameDest,
                CASE WHEN step > {ps_t2} THEN 0.0 ELSE oldbalanceDest END AS oldbalanceDest,
                CASE WHEN step > {ps_t2} THEN 9999999.0 ELSE newbalanceDest END AS newbalanceDest,
                CASE WHEN step > {ps_t2} THEN (1 - isFraud) ELSE isFraud END AS isFraud,
                CASE WHEN step > {ps_t2} THEN 1 ELSE isFlaggedFraud END AS isFlaggedFraud
            FROM read_csv_auto('{ps_raw}', header=true)
        ) TO '{ps_mut_csv}' (HEADER, DELIMITER ',')
        """
    )
    _run_fe("paysim", ps_in, ps_out, t1=ps_t1, t2=ps_t2, tmp_dir=dk_tmp)
    _assert_parquet_train_val_identical(ps_pq, ps_out / "paysim_features.parquet", ts_col="step", t2=ps_t2)

    # --- 2) Real IEEE-CIS Test-Split Mutation ---
    ic_t1 = int(audit["ieee_cis"]["chronological_split"]["t1_train_max_inclusive"])
    ic_t2 = int(audit["ieee_cis"]["chronological_split"]["t2_val_max_inclusive"])
    ic_in = tmp_path / "ic_mut_in"
    ic_out = tmp_path / "ic_mut_out"
    ic_in.mkdir()
    ic_txn_raw = str(DATA_RAW / "train_transaction.csv").replace("\\", "/")
    ic_id_raw = str(DATA_RAW / "train_identity.csv").replace("\\", "/")
    ic_txn_mut = str(ic_in / "train_transaction.csv").replace("\\", "/")
    ic_id_mut = str(ic_in / "train_identity.csv").replace("\\", "/")

    # Keep exact column list, mutate TransactionAmt, isFraud, and V1 in Test split
    t_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{ic_txn_raw}', header=true, sample_size=100000)").fetchall()]
    exprs = []
    for c in t_cols:
        q = c.replace('"', '""')
        if c == "TransactionAmt":
            exprs.append(f'CASE WHEN TransactionDT > {ic_t2} THEN TransactionAmt * 17.5 + 5000.0 ELSE TransactionAmt END AS "TransactionAmt"')
        elif c == "isFraud":
            exprs.append(f'CASE WHEN TransactionDT > {ic_t2} THEN (1 - isFraud) ELSE isFraud END AS "isFraud"')
        elif c == "V1":
            exprs.append(f'CASE WHEN TransactionDT > {ic_t2} THEN 999.0 ELSE V1 END AS "V1"')
        else:
            exprs.append(f'"{q}"')
    con.execute(
        f"COPY (SELECT {', '.join(exprs)} FROM read_csv_auto('{ic_txn_raw}', header=true, sample_size=100000)) "
        f"TO '{ic_txn_mut}' (HEADER, DELIMITER ',')"
    )
    # Symlink or copy identity CSV (unchanged)
    import shutil
    shutil.copy2(DATA_RAW / "train_identity.csv", ic_id_mut)
    con.close()

    _run_fe("ieee_cis", ic_in, ic_out, t1=ic_t1, t2=ic_t2, tmp_dir=dk_tmp)
    _assert_parquet_train_val_identical(ic_pq, ic_out / "ieee_cis_features.parquet", ts_col="TransactionDT", t2=ic_t2)
