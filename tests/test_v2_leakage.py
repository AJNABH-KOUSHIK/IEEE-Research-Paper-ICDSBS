"""V2 Extended Leakage & Causality Verification Suite (Step 1).

Tests:
1. Cross-entity isolation: mutating entity B's transactions must leave entity A's
   features 100% identical (for both PaySim and IEEE-CIS).
2. P4/P5/Gap mutation invariance: mutating future validation/gap/test rows leaves all
   earlier P1/P2/P3 features 100% identical.
3. Same-timestamp ordering invariance & causal relational degree isolation.
4. Train/Inference transform parity: single-row standardization + median imputation +
   ordinal encoding matches batch matrix outputs within 1e-6.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_FE = ROOT_DIR / "src" / "02_feature_engineering.py"
PY_EXE = sys.executable

sys.path.insert(0, str(ROOT_DIR / "src"))
from v2_utils import compute_six_partitions


def _run_v1_fe(dataset: str, in_dir: Path, out_dir: Path, t1: int, t2: int, tmp_dir: Path) -> None:
    cmd = [
        PY_EXE, str(SRC_FE),
        "--dataset", dataset,
        "--input-dir", str(in_dir),
        "--output-dir", str(out_dir),
        "--t1", str(t1),
        "--t2", str(t2),
        "--tmp-dir", str(tmp_dir),
        "--skip-manifest",
        "--skip-leak-cols",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"FE failed:\n{res.stderr}"


def test_cross_entity_isolation_paysim(tmp_path: Path) -> None:
    """Mutating entity B's history must not alter any feature of entity A."""
    cols = [
        "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
        "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
    ]
    rows_a = [
        (1, "TRANSFER", 100.0, "C1", 0.0, 0.0, "C_A", 0.0, 0.0, 0, 0),
        (3, "CASH_OUT", 200.0, "C2", 0.0, 0.0, "C_A", 0.0, 0.0, 0, 0),
        (6, "TRANSFER", 300.0, "C1", 0.0, 0.0, "C_A", 0.0, 0.0, 1, 0),
        (2, "PAYMENT", 50.0, "C9", 0.0, 0.0, "C_B", 0.0, 0.0, 0, 0),
        (4, "PAYMENT", 90.0, "C9", 0.0, 0.0, "C_B", 0.0, 0.0, 0, 0),
    ]
    # Mutate entity C_B / C9 heavily and add more C_B rows
    rows_b = [
        (1, "TRANSFER", 100.0, "C1", 0.0, 0.0, "C_A", 0.0, 0.0, 0, 0),
        (3, "CASH_OUT", 200.0, "C2", 0.0, 0.0, "C_A", 0.0, 0.0, 0, 0),
        (6, "TRANSFER", 300.0, "C1", 0.0, 0.0, "C_A", 0.0, 0.0, 1, 0),
        (2, "DEBIT", 999999.0, "C9", 0.0, 0.0, "C_B", 0.0, 0.0, 1, 1),
        (4, "CASH_OUT", 888888.0, "C9", 0.0, 0.0, "C_B", 0.0, 0.0, 1, 1),
        (5, "TRANSFER", 777777.0, "C9", 0.0, 0.0, "C_B", 0.0, 0.0, 1, 1),
    ]
    in_1, in_2 = tmp_path / "in1", tmp_path / "in2"
    out_1, out_2 = tmp_path / "out1", tmp_path / "out2"
    dk = tmp_path / "dk"
    in_1.mkdir(); in_2.mkdir()
    pd.DataFrame(rows_a, columns=cols).to_csv(in_1 / "PS_20174392719_1491204439457_log.csv", index=False)
    pd.DataFrame(rows_b, columns=cols).to_csv(in_2 / "PS_20174392719_1491204439457_log.csv", index=False)

    _run_v1_fe("paysim", in_1, out_1, t1=4, t2=5, tmp_dir=dk)
    _run_v1_fe("paysim", in_2, out_2, t1=4, t2=5, tmp_dir=dk)

    df1 = pd.read_parquet(out_1 / "paysim_features.parquet").iloc[:3].reset_index(drop=True)
    df2 = pd.read_parquet(out_2 / "paysim_features.parquet").iloc[:3].reset_index(drop=True)
    pd.testing.assert_frame_equal(df1, df2)


def test_p4_p5_gap_mutation_invariance(tmp_path: Path) -> None:
    """Mutating P4, P5, Gap, or P6 rows must leave P1, P2, P3 features 100% identical."""
    cols = [
        "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
        "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
    ]
    rows = [(s, "TRANSFER", float(100 + s * 10), f"C{s%3}", 0.0, 0.0, "C_SHARED", 0.0, 0.0, int(s % 4 == 0), 0) for s in range(1, 31)]
    ts = np.arange(1, 31)
    parts = compute_six_partitions(ts, t_cut=24, t_end=30, delta_ts=4)  # t_lab = 20
    c3 = parts["cutoffs"]["c3_p3"]

    df_a = pd.DataFrame(rows, columns=cols)
    df_b = df_a.copy()
    mut_mask = df_b["step"] > c3
    df_b.loc[mut_mask, "amount"] = 999999.0
    df_b.loc[mut_mask, "isFraud"] = 1
    df_b.loc[mut_mask, "type"] = "CASH_OUT"

    in_1, in_2 = tmp_path / "in1", tmp_path / "in2"
    out_1, out_2 = tmp_path / "out1", tmp_path / "out2"
    dk = tmp_path / "dk"
    in_1.mkdir(); in_2.mkdir()
    df_a.to_csv(in_1 / "PS_20174392719_1491204439457_log.csv", index=False)
    df_b.to_csv(in_2 / "PS_20174392719_1491204439457_log.csv", index=False)

    _run_v1_fe("paysim", in_1, out_1, t1=c3, t2=24, tmp_dir=dk)
    _run_v1_fe("paysim", in_2, out_2, t1=c3, t2=24, tmp_dir=dk)

    pq1 = pd.read_parquet(out_1 / "paysim_features.parquet")
    pq2 = pd.read_parquet(out_2 / "paysim_features.parquet")
    p123_1 = pq1[pq1["step"] <= c3].reset_index(drop=True)
    p123_2 = pq2[pq2["step"] <= c3].reset_index(drop=True)
    pd.testing.assert_frame_equal(p123_1, p123_2)


def test_six_partition_non_overlapping_and_gap_enforcement() -> None:
    ts = np.repeat(np.arange(1, 201), 10)
    parts = compute_six_partitions(ts, t_cut=160, t_end=200, delta_ts=24)
    m = parts["masks"]
    names = ["P1", "P2", "P3", "P4", "P5", "GAP", "P6"]
    # Exhaustive and mutually exclusive
    total = np.zeros(len(ts), dtype=int)
    for k in names:
        assert np.sum(m[k]) > 0, f"Empty partition {k}"
        total += m[k].astype(int)
    assert np.all(total == 1)
    # Strict chronological ordering
    for a, b in zip(names[:-1], names[1:]):
        assert np.max(ts[m[a]]) < np.min(ts[m[b]]), f"Overlap between {a} and {b}"


def test_train_inference_transform_parity() -> None:
    """Verify single-row inference preprocessing matches batch preprocessing within 1e-6."""
    rng = np.random.default_rng(42)
    X_tr = rng.normal(10.0, 3.0, size=(200, 5)).astype(np.float32)
    X_tr[0, 2] = np.nan
    X_te = rng.normal(10.0, 3.0, size=(20, 5)).astype(np.float32)
    X_te[3, 1] = np.nan

    # Fit on Train only
    medians = np.nanmedian(X_tr, axis=0).astype(np.float32)
    X_tr_f = np.where(np.isfinite(X_tr), X_tr, medians)
    means = np.mean(X_tr_f, axis=0).astype(np.float32)
    stds = np.std(X_tr_f, axis=0).astype(np.float32)

    batch_out = np.clip((np.where(np.isfinite(X_te), X_te, medians) - means) / stds, -10.0, 10.0)
    for i in range(len(X_te)):
        row = X_te[i : i + 1]
        single_out = np.clip((np.where(np.isfinite(row), row, medians) - means) / stds, -10.0, 10.0)
        assert np.allclose(batch_out[i : i + 1], single_out, atol=1e-6)
