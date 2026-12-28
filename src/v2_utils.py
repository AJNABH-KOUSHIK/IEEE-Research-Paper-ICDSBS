"""V2 Shared Utilities: 6-Partition Rolling Splitter, Temporal Block Bootstrap, and Capacity-K Evaluator.

Does NOT modify or overwrite any V1 utilities.
"""
from __future__ import annotations

import gc
import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

SEED: int = 42
SEEDS_MULTI: List[int] = [42, 43, 44, 45, 46]

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = ROOT_DIR / "data" / "raw"
DATA_PROC_DIR: Path = ROOT_DIR / "data" / "processed"
DATA_V2_DIR: Path = DATA_PROC_DIR / "v2"
RESULTS_V2_DIR: Path = ROOT_DIR / "results" / "v2"
OOF_V2_DIR: Path = RESULTS_V2_DIR / "oof"
FIGURES_V2_DIR: Path = ROOT_DIR / "figures" / "v2"
PAPER_DIR: Path = ROOT_DIR / "paper"
DUCKDB_TMP_DIR: Path = ROOT_DIR / ".duckdb_tmp"

# Rolling-origin window definitions (grounded in timeline_audit)
PAYSIM_WINDOWS = [
    {"name": "W1", "t_cut": 336, "t_end": 456},
    {"name": "W2", "t_cut": 456, "t_end": 576},
    {"name": "W3", "t_cut": 576, "t_end": 743},
]
PAYSIM_DELAYS = [
    {"name": "0d", "delta_ts": 0},
    {"name": "1d", "delta_ts": 24},
    {"name": "3d", "delta_ts": 72},
    {"name": "7d", "delta_ts": 168},
]

IEEE_WINDOWS = [
    {"name": "W1", "t_cut": 90 * 86400, "t_end": 120 * 86400},
    {"name": "W2", "t_cut": 120 * 86400, "t_end": 150 * 86400},
    {"name": "W3", "t_cut": 150 * 86400, "t_end": 15811131},
]
IEEE_DELAYS = [
    {"name": "0d", "delta_ts": 0},
    {"name": "1d", "delta_ts": 86400},
    {"name": "7d", "delta_ts": 7 * 86400},
    {"name": "30d", "delta_ts": 30 * 86400},
]

CAPACITY_GRID: List[int] = [50, 100, 250, 500]


def set_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def ensure_v2_dirs() -> None:
    for d in [DATA_V2_DIR, RESULTS_V2_DIR, OOF_V2_DIR, FIGURES_V2_DIR, DUCKDB_TMP_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def make_duckdb_conn(memory_limit: str = "4GB", threads: int = 4, tmp_dir: Optional[Path] = None) -> duckdb.DuckDBPyConnection:
    tdir = Path(tmp_dir) if tmp_dir else DUCKDB_TMP_DIR
    tdir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    tdir_sql = str(tdir).replace("\\", "/").replace("'", "''")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    con.execute(f"SET threads = {int(threads)};")
    con.execute(f"SET temp_directory = '{tdir_sql}';")
    con.execute("SET preserve_insertion_order = true;")
    return con


def sql_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/").replace("'", "''")


def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=json_default)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def free_mem() -> None:
    gc.collect()


@contextmanager
def timer(label: str):
    t0 = time.perf_counter()
    yield
    print(f"[TIMER] {label}: {time.perf_counter() - t0:.2f}s", flush=True)


def compute_six_partitions(
    ts: np.ndarray,
    t_cut: int,
    t_end: int,
    delta_ts: int,
    fracs: Tuple[float, float, float, float, float] = (0.65, 0.10, 0.10, 0.075),
) -> Dict[str, Any]:
    """Partition stream into 6 strictly non-overlapping chronological sets:
      P1 (Train 65%), P2 (Early-Stop 10%), P3 (Cal-Fit 10%),
      P4 (Cal-Select 7.5%), P5 (Policy/K-Select 7.5%) inside [min_ts, T_lab],
      Gap (unlabeled) in (T_lab, T_cut], and P6 (Test) in (T_cut, T_end].
    """
    t_lab = int(t_cut - delta_ts)
    lab_mask = ts <= t_lab
    ts_lab = ts[lab_mask]
    uniq_ts, counts = np.unique(ts_lab, return_counts=True)
    cum = np.cumsum(counts)
    n_lab = int(cum[-1])
    if n_lab == 0 or len(uniq_ts) < 5:
        raise ValueError(f"Insufficient labeled timestamps for t_lab={t_lab}")

    # Sequential non-overlapping cutoffs
    targets = [
        fracs[0] * n_lab,
        (fracs[0] + fracs[1]) * n_lab,
        (fracs[0] + fracs[1] + fracs[2]) * n_lab,
        (fracs[0] + fracs[1] + fracs[2] + fracs[3]) * n_lab,
    ]
    cuts: List[int] = []
    prev_idx = -1
    for i, tgt in enumerate(targets):
        remaining_needed = len(targets) - i
        max_idx = len(uniq_ts) - 1 - remaining_needed
        idx = int(np.argmin(np.abs(cum - tgt)))
        idx = max(prev_idx + 1, min(idx, max_idx))
        cuts.append(int(uniq_ts[idx]))
        prev_idx = idx

    c1, c2, c3, c4 = cuts
    p1 = ts <= c1
    p2 = (ts > c1) & (ts <= c2)
    p3 = (ts > c2) & (ts <= c3)
    p4 = (ts > c3) & (ts <= c4)
    p5 = (ts > c4) & (ts <= t_lab)
    gap = (ts > t_lab) & (ts <= t_cut)
    p6 = (ts > t_cut) & (ts <= t_end)

    return {
        "t_lab": t_lab,
        "t_cut": int(t_cut),
        "t_end": int(t_end),
        "delta_ts": int(delta_ts),
        "cutoffs": {"c1_p1": c1, "c2_p2": c2, "c3_p3": c3, "c4_p4": c4, "t_lab": t_lab},
        "masks": {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "GAP": gap, "P6": p6},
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
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    pc = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return {
        "brier": float(brier_score_loss(y_true, pc)),
        "log_loss": float(log_loss(y_true, pc, labels=[0, 1])),
        "ece": float(expected_calibration_error(y_true, pc, n_bins=15)),
    }


def ranking_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
    }


def apply_daily_capacity_policy(
    days: np.ndarray,
    scores: np.ndarray,
    k_per_day: int,
    positive_only_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Select up to k_per_day top-scoring transactions per day (optionally requiring positive_only_scores > 0)."""
    d_out = np.zeros(len(scores), dtype=np.int8)
    uniq_days = np.unique(days)
    for d in uniq_days:
        idx = np.flatnonzero(days == d)
        if positive_only_scores is not None:
            idx = idx[positive_only_scores[idx] > 0.0]
        if idx.size == 0:
            continue
        if idx.size <= k_per_day:
            d_out[idx] = 1
        else:
            # Top-k by scores[idx]
            part = np.argpartition(-scores[idx], k_per_day - 1)[:k_per_day]
            d_out[idx[part]] = 1
    return d_out


def evaluate_decisions(
    y: np.ndarray,
    amt: np.ndarray,
    decisions: np.ndarray,
    days: np.ndarray,
    c: float,
    q: float,
) -> Dict[str, float]:
    y_i = np.asarray(y, dtype=np.int8)
    a_f = np.asarray(amt, dtype=np.float64)
    d_i = np.asarray(decisions, dtype=np.int8)
    n = len(y_i)
    n_days = max(int(len(np.unique(days))), 1)

    tp = int(np.sum((y_i == 1) & (d_i == 1)))
    fp = int(np.sum((y_i == 0) & (d_i == 1)))
    n_pos = int(np.sum(y_i == 1))
    alerts = tp + fp
    prec_k = tp / alerts if alerts > 0 else 0.0
    rec_k = tp / n_pos if n_pos > 0 else 0.0
    f1 = (2 * prec_k * rec_k / (prec_k + rec_k)) if (prec_k + rec_k) > 0 else 0.0

    tot_fv = float(np.sum(a_f[y_i == 1]))
    cap_fv = float(np.sum(a_f[(y_i == 1) & (d_i == 1)]))
    fvc = cap_fv / tot_fv if tot_fv > 0 else 0.0

    cost = float(np.sum(a_f * y_i * (1.0 - q * d_i)) + c * alerts)
    do_nothing_cost = float(np.sum(a_f * y_i))
    net_value = do_nothing_cost - cost  # = q * cap_fv - c * alerts

    return {
        "alerts": alerts,
        "alerts_per_day": float(alerts / n_days),
        "alerts_per_10k": float(10000.0 * alerts / n) if n > 0 else 0.0,
        "tp": tp,
        "fp": fp,
        "precision_at_k": float(prec_k),
        "recall_at_k": float(rec_k),
        "f1": float(f1),
        "fraud_value_captured": float(fvc),
        "expected_cost": float(cost),
        "cost_per_10k": float(10000.0 * cost / n) if n > 0 else 0.0,
        "net_value": float(net_value),
        "net_value_per_10k": float(10000.0 * net_value / n) if n > 0 else 0.0,
    }


def daily_block_bootstrap_ci(
    days: np.ndarray,
    y: np.ndarray,
    amt: np.ndarray,
    p_a: np.ndarray,
    d_a: np.ndarray,
    d_b: Optional[np.ndarray],
    c: float,
    q: float,
    n_boot: int = 1000,
    seed: int = SEED,
    compute_pr_auc: bool = True,
) -> Dict[str, Any]:
    """Temporal block bootstrap resampling contiguous daily blocks with replacement."""
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(seed)
    uniq_days = np.unique(days)
    n_days = len(uniq_days)
    day_indices = [np.flatnonzero(days == d) for d in uniq_days]

    # Precompute per-day sufficient statistics for fast B=1,000 decision CIs
    day_n = np.array([len(idx) for idx in day_indices], dtype=np.float64)
    day_tot_fv = np.array([np.sum(amt[idx][y[idx] == 1]) for idx in day_indices], dtype=np.float64)
    day_cap_a = np.array([np.sum(amt[idx] * y[idx] * d_a[idx]) for idx in day_indices], dtype=np.float64)
    day_al_a = np.array([np.sum(d_a[idx]) for idx in day_indices], dtype=np.float64)
    day_tp_a = np.array([np.sum((y[idx] == 1) & (d_a[idx] == 1)) for idx in day_indices], dtype=np.float64)

    if d_b is not None:
        day_cap_b = np.array([np.sum(amt[idx] * y[idx] * d_b[idx]) for idx in day_indices], dtype=np.float64)
        day_al_b = np.array([np.sum(d_b[idx]) for idx in day_indices], dtype=np.float64)

    fvc_a = np.empty(n_boot, dtype=np.float64)
    nv10k_a = np.empty(n_boot, dtype=np.float64)
    prec_a = np.empty(n_boot, dtype=np.float64)
    diff_nv10k = np.empty(n_boot, dtype=np.float64) if d_b is not None else None
    b_days_all = rng.integers(0, n_days, size=(n_boot, n_days))

    for b in range(n_boot):
        b_days = b_days_all[b]
        tot_n = np.sum(day_n[b_days])
        tot_fv = np.sum(day_tot_fv[b_days])
        cap_a = np.sum(day_cap_a[b_days])
        al_a = np.sum(day_al_a[b_days])
        tp_a = np.sum(day_tp_a[b_days])

        fvc_a[b] = cap_a / tot_fv if tot_fv > 0 else 0.0
        nv_a = q * cap_a - c * al_a
        nv10k_a[b] = 10000.0 * nv_a / tot_n if tot_n > 0 else 0.0
        prec_a[b] = tp_a / al_a if al_a > 0 else 0.0

        if d_b is not None:
            cap_b = np.sum(day_cap_b[b_days])
            al_b = np.sum(day_al_b[b_days])
            nv_b = q * cap_b - c * al_b
            diff_nv10k[b] = nv10k_a[b] - (10000.0 * nv_b / tot_n if tot_n > 0 else 0.0)

    def _ci(arr: np.ndarray) -> List[float]:
        fin = arr[np.isfinite(arr)]
        return [float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))]

    out: Dict[str, Any] = {
        "n_blocks_days": n_days,
        "n_boot": n_boot,
        "fvc_ci95": _ci(fvc_a),
        "net_value_per_10k_ci95": _ci(nv10k_a),
        "precision_at_k_ci95": _ci(prec_a),
    }

    if compute_pr_auc:
        def _one_pr(b: int) -> float:
            idx_all = np.concatenate([day_indices[di] for di in b_days_all[b]])
            yb = y[idx_all]
            return float(average_precision_score(yb, p_a[idx_all])) if np.sum(yb == 1) > 0 else np.nan
        with ThreadPoolExecutor(max_workers=6) as ex:
            pr_aucs = np.array(list(ex.map(_one_pr, range(n_boot))), dtype=np.float64)
        out["pr_auc_ci95"] = _ci(pr_aucs)

    if diff_nv10k is not None:
        out["paired_diff_net_value_per_10k_ci95"] = _ci(diff_nv10k)
        out["paired_p_gt_0"] = float(np.mean(diff_nv10k > 0.0))
    return out
