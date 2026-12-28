"""Shared constants, DuckDB helpers, memory utilities, and evaluation metrics."""
from __future__ import annotations

import gc
import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import duckdb
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

SEED: int = 42
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = ROOT_DIR / "data" / "raw"
DATA_PROC_DIR: Path = ROOT_DIR / "data" / "processed"
RESULTS_DIR: Path = ROOT_DIR / "results"
OOF_DIR: Path = RESULTS_DIR / "oof_predictions"
FIGURES_DIR: Path = ROOT_DIR / "figures"
PAPER_DIR: Path = ROOT_DIR / "paper"
DUCKDB_TMP_DIR: Path = ROOT_DIR / ".duckdb_tmp"

PAYSIM_CSV: Path = DATA_RAW_DIR / "PS_20174392719_1491204439457_log.csv"
IEEE_TXN_CSV: Path = DATA_RAW_DIR / "train_transaction.csv"
IEEE_ID_CSV: Path = DATA_RAW_DIR / "train_identity.csv"

# PaySim columns strictly excluded from clean modeling
PAYSIM_LEAK_COLS = [
    "isFlaggedFraud",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
PAYSIM_ID_COLS = ["nameOrig", "nameDest"]

# IEEE-CIS columns strictly excluded from clean modeling
IEEE_ID_COLS = ["TransactionID", "card1", "card2"]

# Cost-sensitive grid (Exp 5)
REVIEW_COSTS: List[float] = [5.0, 10.0, 25.0, 50.0]
INTERCEPTION_PROBS: List[float] = [1.0, 0.85, 0.7]


def set_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs() -> None:
    for d in [DATA_PROC_DIR, RESULTS_DIR, OOF_DIR, FIGURES_DIR, PAPER_DIR, DUCKDB_TMP_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def make_duckdb_conn(
    memory_limit: str = "4GB",
    threads: int = 4,
    tmp_dir: Optional[Path] = None,
    preserve_insertion_order: bool = False,
) -> duckdb.DuckDBPyConnection:
    tdir = Path(tmp_dir) if tmp_dir else DUCKDB_TMP_DIR
    tdir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    tdir_sql = str(tdir).replace("\\", "/").replace("'", "''")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    con.execute(f"SET threads = {int(threads)};")
    con.execute(f"SET temp_directory = '{tdir_sql}';")
    con.execute(f"SET preserve_insertion_order = {'true' if preserve_insertion_order else 'false'};")
    return con


def sql_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/").replace("'", "''")


def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=json_default)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@contextmanager
def timer(label: str):
    t0 = time.perf_counter()
    yield
    elapsed = time.perf_counter() - t0
    print(f"[TIMER] {label}: {elapsed:.2f}s", flush=True)


def get_rss_mb() -> float:
    """Return current process RSS in MiB (Windows ctypes, no extra deps)."""
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


def compute_val_subsplit_cutoff(ts_val: np.ndarray) -> int:
    """Find non-overlapping integer cutoff splitting Validation into ~50% Val-Train / ~50% Val-Select."""
    uniq_ts, counts = np.unique(ts_val, return_counts=True)
    cum = np.cumsum(counts)
    target = 0.5 * len(ts_val)
    idx = int(np.argmin(np.abs(cum - target)))
    # Ensure both sides are non-empty
    if idx >= len(uniq_ts) - 1:
        idx = max(0, len(uniq_ts) - 2)
    return int(uniq_ts[idx])


def free_mem() -> None:
    gc.collect()


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> Tuple[float, float]:
    """Return (recall, actual_fpr) at the highest score threshold with FPR <= target_fpr."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_neg = int(np.sum(y_true == 0))
    n_pos = int(np.sum(y_true == 1))
    if n_neg == 0 or n_pos == 0:
        return 0.0, 0.0
    max_fp = int(np.floor(target_fpr * n_neg))
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    fp_cum = np.cumsum(y_sorted == 0)
    tp_cum = np.cumsum(y_sorted == 1)
    # Find last index where fp_cum <= max_fp
    valid = np.searchsorted(fp_cum, max_fp, side="right") - 1
    if valid < 0:
        return 0.0, 0.0
    return float(tp_cum[valid] / n_pos), float(fp_cum[valid] / n_neg)


def expected_business_cost(
    y_true: np.ndarray,
    amounts: np.ndarray,
    decisions: np.ndarray,
    review_cost: float,
    interception_prob: float = 1.0,
) -> float:
    """Compute C = sum(A_i * y_i * (1 - q * d_i)) + c * sum(d_i)."""
    y = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(amounts, dtype=np.float64)
    d = np.asarray(decisions, dtype=np.float64)
    fraud_loss = np.sum(a * y * (1.0 - interception_prob * d))
    review_expense = review_cost * np.sum(d)
    return float(fraud_loss + review_expense)


def decision_metrics(
    y_true: np.ndarray,
    amounts: np.ndarray,
    decisions: np.ndarray,
    review_cost: float,
    interception_prob: float = 1.0,
) -> Dict[str, float]:
    """Compute business and classification metrics for binary decisions."""
    y = np.asarray(y_true, dtype=np.int8)
    a = np.asarray(amounts, dtype=np.float64)
    d = np.asarray(decisions, dtype=np.int8)
    n = len(y)
    tp = int(np.sum((y == 1) & (d == 1)))
    fp = int(np.sum((y == 0) & (d == 1)))
    fn = int(np.sum((y == 1) & (d == 0)))
    tn = int(np.sum((y == 0) & (d == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    total_fraud_val = float(np.sum(a[y == 1]))
    flagged_fraud_val = float(np.sum(a[(y == 1) & (d == 1)]))
    value_captured = flagged_fraud_val / total_fraud_val if total_fraud_val > 0 else 0.0
    realized_value_saved = interception_prob * value_captured
    alerts = int(tp + fp)
    alerts_per_10k = 10000.0 * alerts / n if n > 0 else 0.0
    cost = expected_business_cost(y, a, d, review_cost, interception_prob)
    cost_per_10k = 10000.0 * cost / n if n > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "fraud_value_captured": float(value_captured),
        "realized_value_saved": float(realized_value_saved),
        "flagged_fraud_value": float(flagged_fraud_val),
        "total_fraud_value": float(total_fraud_val),
        "alerts": alerts,
        "alerts_per_10k": float(alerts_per_10k),
        "expected_business_cost": float(cost),
        "cost_per_10k": float(cost_per_10k),
    }


def ranking_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    pr_auc = float(average_precision_score(y, s))
    roc_auc = float(roc_auc_score(y, s))
    r_01, f_01 = recall_at_fpr(y, s, 0.001)
    r_05, f_05 = recall_at_fpr(y, s, 0.005)
    r_1, f_1 = recall_at_fpr(y, s, 0.01)
    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "recall_at_0.1pct_fpr": r_01,
        "actual_fpr_0.1pct": f_01,
        "recall_at_0.5pct_fpr": r_05,
        "actual_fpr_0.5pct": f_05,
        "recall_at_1pct_fpr": r_1,
        "actual_fpr_1pct": f_1,
    }


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(p, edges[1:-1], right=False)
    n = len(y)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def find_best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray, grid_size: int = 400) -> Tuple[float, float]:
    """Exact PR-curve-style or dense quantile+uniform threshold search maximizing F1."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    # Use exact threshold sweep on positive scores + uniform grid
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    tp = np.cumsum(y_sorted)
    pred_pos = np.arange(1, len(y_sorted) + 1)
    total_pos = int(tp[-1])
    if total_pos == 0:
        return 0.5, 0.0
    # Consider only boundary points where score changes
    distinct = np.empty(len(s_sorted), dtype=bool)
    distinct[:-1] = s_sorted[:-1] != s_sorted[1:]
    distinct[-1] = True
    tp_d = tp[distinct]
    pp_d = pred_pos[distinct]
    s_d = s_sorted[distinct]
    denom = pp_d + total_pos
    f1_d = np.where(denom > 0, 2.0 * tp_d / denom, 0.0)
    best_idx = int(np.argmax(f1_d))
    return float(s_d[best_idx]), float(f1_d[best_idx])


def find_best_constant_cost_threshold(
    y_true: np.ndarray,
    amounts: np.ndarray,
    y_score: np.ndarray,
    review_cost: float,
    interception_prob: float = 1.0,
) -> Tuple[float, float]:
    """Exact O(N log N) sweep finding threshold tau minimizing C(score > tau; c, q)."""
    y = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(amounts, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    ay_sorted = a[order] * y[order]
    total_fraud_val = float(np.sum(ay_sorted))

    distinct = np.empty(len(s_sorted), dtype=bool)
    distinct[:-1] = s_sorted[:-1] != s_sorted[1:]
    distinct[-1] = True

    cum_ay = np.cumsum(ay_sorted)[distinct]
    cum_d = np.arange(1, len(s_sorted) + 1, dtype=np.float64)[distinct]
    s_d = s_sorted[distinct]

    # Cost if flagging everything with score >= s_d
    costs = (total_fraud_val - interception_prob * cum_ay) + review_cost * cum_d
    # Also consider flagging nothing (tau = inf)
    best_idx = int(np.argmin(costs))
    if total_fraud_val <= costs[best_idx]:
        return 1.0 + 1e-6, total_fraud_val
    # Threshold between s_d[best_idx] and next lower distinct score
    if best_idx < len(s_d) - 1:
        tau = 0.5 * (s_d[best_idx] + s_d[best_idx + 1])
    else:
        tau = max(0.0, s_d[best_idx] - 1e-9)
    return float(tau), float(costs[best_idx])


def bootstrap_ci(
    y_true: np.ndarray,
    amounts: Optional[np.ndarray],
    values_fn,
    n_boot: int = 500,
    seed: int = SEED,
    alpha: float = 0.05,
) -> Dict[str, Tuple[float, float]]:
    """Stratified bootstrap 95% confidence intervals preserving class counts."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=np.int8)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    records: Dict[str, List[float]] = {}
    for _ in range(n_boot):
        b_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        b_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([b_pos, b_neg])
        res = values_fn(idx)
        for k, v in res.items():
            records.setdefault(k, []).append(float(v))
    out: Dict[str, Tuple[float, float]] = {}
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    for k, vals in records.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = (float(np.percentile(arr, lo_q)), float(np.percentile(arr, hi_q)))
    return out
