"""Step 03: Train 5 Models on Base (Exp 1) and Full (Exp 4) Features + Latency (Exp 7).

Models (random seed = 42):
1. Logistic Regression (L2-regularized, scaled float32)
2. Random Forest (memory-safe constrained depth & subsampling on PaySim)
3. XGBoost (hist, CPU, early stopping on Validation PR-AUC)
4. Multi-Layer Perceptron (memory-safe mini-batch partial_fit with validation early stopping)
5. LightGBM (col-wise histogram, early stopping on Validation PR-AUC)

Strict zero-leakage preprocessing:
- Constant/all-null column filtering fitted ONLY on 70% Train.
- Median imputation + missingness indicator (where applicable) + StandardScaler
  fitted ONLY on 70% Train.
- Categorical ordinal encoding (unknown -> -1) fitted ONLY on 70% Train.
- Test split is used strictly ONCE for final out-of-time prediction & latency measurement.

Outputs:
- results/model_results.json
- results/oof_predictions/{dataset}_{variant}_{model}_{val|test}.parquet
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    DATA_PROC_DIR,
    OOF_DIR,
    RESULTS_DIR,
    SEED,
    compute_val_subsplit_cutoff,
    ensure_dirs,
    free_mem,
    get_rss_mb,
    load_json,
    ranking_metrics,
    save_json,
    set_seed,
    timer,
)

MODEL_ORDER = ["logreg", "rf", "xgb", "mlp", "lgbm"]


def load_dataset_splits(
    dataset: str,
    feature_cols: List[str],
    cat_cols: List[str],
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """Load only needed columns as float32/string to stay within RAM budget."""
    pq_path = DATA_PROC_DIR / f"{dataset}_features.parquet"
    ts_col = "step" if dataset == "paysim" else "TransactionDT"
    meta_cols = ["split", ts_col, "isFraud", "amount"]
    req_cols = list(dict.fromkeys(meta_cols + feature_cols))
    table = pq.read_table(pq_path, columns=req_cols)
    df = table.to_pandas(self_destruct=True)
    del table
    free_mem()

    split_arr = df["split"].to_numpy()
    ts_arr = df[ts_col].to_numpy(dtype=np.int64)
    y = df["isFraud"].to_numpy(dtype=np.int8)
    amt = df["amount"].to_numpy(dtype=np.float32)
    drop_only = [c for c in ["split", ts_col, "isFraud"] if c in df.columns]
    if "amount" not in feature_cols:
        drop_only.append("amount")
    df = df.drop(columns=drop_only)

    active_cats = [c for c in cat_cols if c in df.columns]
    active_nums = [c for c in feature_cols if c not in active_cats]

    # Downcast numeric columns to float32
    for c in active_nums:
        if df[c].dtype != np.float32:
            df[c] = df[c].astype(np.float32, copy=False)

    return df, split_arr, ts_arr, y, amt, active_nums, active_cats


def encode_categoricals_train_only(
    df: pd.DataFrame,
    cat_cols: List[str],
    train_mask: np.ndarray,
) -> None:
    """In-place train-only ordinal encoding (unseen/missing -> -1.0 float32)."""
    for c in cat_cols:
        tr_vals = df.loc[train_mask, c]
        uniq = pd.Index(tr_vals.dropna().astype(str).unique()).sort_values()
        mapping = {k: np.float32(i) for i, k in enumerate(uniq)}
        encoded = df[c].astype(str).map(mapping)
        # Preserve NaN/None as -1.0
        is_na = df[c].isna().to_numpy()
        arr = encoded.fillna(np.float32(-1.0)).to_numpy(dtype=np.float32, copy=True)
        arr[is_na] = np.float32(-1.0)
        df[c] = arr


def prepare_tree_matrix(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    train_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Build float32 X matrices for GBDTs, dropping all-NaN/constant Train columns."""
    cols = num_cols + cat_cols
    keep_cols: List[str] = []
    for c in cols:
        tr_col = df[c].to_numpy()[train_mask]
        finite = tr_col[np.isfinite(tr_col)]
        if finite.size == 0:
            continue
        if np.min(finite) == np.max(finite):
            continue
        keep_cols.append(c)

    val_mask = ~train_mask  # temporary split handled below
    X = np.empty((len(df), len(keep_cols)), dtype=np.float32)
    for j, c in enumerate(keep_cols):
        arr = df[c].to_numpy(dtype=np.float32, copy=False)
        # Replace inf with NaN (tree models handle NaN natively)
        if not np.isfinite(arr).all():
            arr = np.where(np.isinf(arr), np.nan, arr).astype(np.float32, copy=False)
        X[:, j] = arr
    return X, keep_cols, np.array([], dtype=np.int32), keep_cols


def fit_transform_dense_train_only(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    clip_val: float = 1e6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train-only median imputation + standardization + clipping (in-place friendly float32)."""
    n_feat = X_tr.shape[1]
    medians = np.zeros(n_feat, dtype=np.float32)
    means = np.zeros(n_feat, dtype=np.float32)
    stds = np.ones(n_feat, dtype=np.float32)

    for j in range(n_feat):
        col = X_tr[:, j]
        fin = col[np.isfinite(col)]
        med = np.float32(np.median(fin)) if fin.size > 0 else np.float32(0.0)
        medians[j] = med
        filled = np.where(np.isfinite(col), col, med)
        filled = np.clip(filled, -clip_val, clip_val)
        mu = np.float32(np.mean(filled))
        sd = np.float32(np.std(filled))
        means[j] = mu
        stds[j] = sd if sd > 1e-6 else np.float32(1.0)

    def _apply(X: np.ndarray) -> np.ndarray:
        out = np.empty_like(X, dtype=np.float32)
        for j in range(n_feat):
            col = X[:, j]
            filled = np.where(np.isfinite(col), col, medians[j])
            filled = np.clip(filled, -clip_val, clip_val)
            out[:, j] = np.clip((filled - means[j]) / stds[j], -10.0, 10.0)
        return out

    return _apply(X_tr), _apply(X_va), _apply(X_te)


def fit_transform_imputed_train_only(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    clip_val: float = 1e9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train-only median imputation for RandomForest (preserves scale)."""
    n_feat = X_tr.shape[1]
    medians = np.zeros(n_feat, dtype=np.float32)
    for j in range(n_feat):
        fin = X_tr[:, j][np.isfinite(X_tr[:, j])]
        medians[j] = np.float32(np.median(fin)) if fin.size > 0 else np.float32(0.0)

    def _apply(X: np.ndarray) -> np.ndarray:
        out = np.empty_like(X, dtype=np.float32)
        for j in range(n_feat):
            col = X[:, j]
            filled = np.where(np.isfinite(col), col, medians[j])
            out[:, j] = np.clip(filled, -clip_val, clip_val)
        return out

    return _apply(X_tr), _apply(X_va), _apply(X_te)


def measure_inference_latency_ms(predict_fn, X_te: np.ndarray, batch_size: int = 10000) -> Dict[str, float]:
    """Measure batched and single-row inference latency (ms/txn) after warmup."""
    n = len(X_te)
    # Warmup
    _ = predict_fn(X_te[: min(1024, n)])

    # Full batched throughput latency (ms per transaction)
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        _ = predict_fn(X_te[start : start + batch_size])
    batched_elapsed = time.perf_counter() - t0
    batched_ms_per_txn = 1000.0 * batched_elapsed / n

    # Single-transaction online latency (average over 200 rows)
    n_single = min(200, n)
    t0 = time.perf_counter()
    for i in range(n_single):
        _ = predict_fn(X_te[i : i + 1])
    single_elapsed = time.perf_counter() - t0
    single_ms_per_txn = 1000.0 * single_elapsed / n_single

    return {
        "batched_total_s": float(batched_elapsed),
        "batched_ms_per_txn": float(batched_ms_per_txn),
        "single_txn_ms": float(single_ms_per_txn),
    }


def save_preds(dataset: str, variant: str, model_name: str, split: str, y: np.ndarray, amt: np.ndarray, p: np.ndarray) -> None:
    out_path = OOF_DIR / f"{dataset}_{variant}_{model_name}_{split}.parquet"
    tbl = pa.table(
        {
            "isFraud": pa.array(y.astype(np.int8)),
            "amount": pa.array(amt.astype(np.float32)),
            "prob": pa.array(p.astype(np.float32)),
        }
    )
    pq.write_table(tbl, out_path, compression="zstd")


class FastMLPClassifier:
    """Memory-safe, BLAS-accelerated float32 ReLU MLP with Adam & BCE loss."""

    def __init__(self, layer_sizes: List[int], lr: float = 1e-3, weight_decay: float = 1e-4, seed: int = SEED):
        self.layer_sizes = layer_sizes
        self.lr = lr
        self.weight_decay = weight_decay
        rng = np.random.default_rng(seed)
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for d_in, d_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # He initialization for ReLU, Xavier-like for output
            scale = np.sqrt(2.0 / d_in) if d_out > 1 else np.sqrt(1.0 / d_in)
            self.W.append((rng.standard_normal((d_in, d_out)) * scale).astype(np.float32))
            self.b.append(np.zeros((1, d_out), dtype=np.float32))
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def _forward(self, X: np.ndarray):
        acts = [X]
        h = X
        for i in range(len(self.W) - 1):
            z = h @ self.W[i] + self.b[i]
            h = np.maximum(z, 0.0)
            acts.append(h)
        logits = np.clip(h @ self.W[-1] + self.b[-1], -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        return acts, p

    def step(self, Xb: np.ndarray, yb: np.ndarray) -> None:
        self.t += 1
        n = np.float32(Xb.shape[0])
        acts, p = self._forward(Xb)
        delta = (p - yb.reshape(-1, 1)) / n  # dL/dlogits for BCE

        b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
        bc1 = np.float32(1.0 - 0.9 ** self.t)
        bc2 = np.float32(1.0 - 0.999 ** self.t)

        for i in range(len(self.W) - 1, -1, -1):
            gW = acts[i].T @ delta + np.float32(self.weight_decay) * self.W[i]
            gb = np.sum(delta, axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.W[i].T) * (acts[i] > 0.0)
            self.mW[i] = b1 * self.mW[i] + (1.0 - b1) * gW
            self.vW[i] = b2 * self.vW[i] + (1.0 - b2) * (gW * gW)
            self.mb[i] = b1 * self.mb[i] + (1.0 - b1) * gb
            self.vb[i] = b2 * self.vb[i] + (1.0 - b2) * (gb * gb)
            mWh = self.mW[i] / bc1
            vWh = self.vW[i] / bc2
            mbh = self.mb[i] / bc1
            vbh = self.vb[i] / bc2
            self.W[i] -= np.float32(self.lr) * mWh / (np.sqrt(vWh) + eps)
            self.b[i] -= np.float32(self.lr) * mbh / (np.sqrt(vbh) + eps)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        _, p = self._forward(X.astype(np.float32, copy=False))
        p1 = p.ravel()
        return np.column_stack([1.0 - p1, p1])

    def get_state(self):
        return ([w.copy() for w in self.W], [b.copy() for b in self.b])

    def set_state(self, state) -> None:
        self.W = [w.copy() for w in state[0]]
        self.b = [b.copy() for b in state[1]]


def train_mlp_minibatch(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int = SEED,
    batch_size: int = 4096,
    max_epochs: int = 12,
    patience: int = 3,
    hidden: Tuple[int, ...] = (64, 32),
) -> Tuple[FastMLPClassifier, int]:
    """Memory-safe float32 mini-batch Adam MLP with Validation PR-AUC early stopping."""
    rng = np.random.default_rng(seed)
    clf = FastMLPClassifier([X_tr.shape[1], *hidden, 1], lr=1e-3, weight_decay=1e-4, seed=seed)
    y_tr_f = y_tr.astype(np.float32, copy=False)
    n = len(y_tr_f)
    best_ap = -1.0
    best_epoch = 0
    best_state = None
    no_imp = 0

    for epoch in range(1, max_epochs + 1):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            clf.step(X_tr[idx], y_tr_f[idx])

        pv = np.empty(len(y_va), dtype=np.float32)
        for start in range(0, len(y_va), 65536):
            pv[start : start + 65536] = clf.predict_proba(X_va[start : start + 65536])[:, 1]
        ap = float(average_precision_score(y_va, pv))
        print(f"    [MLP ep {epoch:02d}] val PR-AUC={ap:.5f}", flush=True)
        if ap > best_ap + 1e-5:
            best_ap = ap
            best_epoch = epoch
            best_state = clf.get_state()
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        clf.set_state(best_state)
    return clf, best_epoch


def run_dataset_variant(dataset: str, variant: str, manifest_entry: Dict[str, Any]) -> Dict[str, Any]:
    set_seed(SEED)
    group_a = list(manifest_entry["group_a_base"])
    group_b = list(manifest_entry["group_b_temporal"])
    group_c = list(manifest_entry["group_c_behavioural"])
    cat_cols = list(manifest_entry["categorical_cols"])

    feat_cols = group_a if variant == "base" else (group_a + group_b + group_c)
    print(f"\n{'='*70}\nDataset={dataset.upper()} | Variant={variant.upper()} | raw_feats={len(feat_cols)} | RSS={get_rss_mb():.0f}MB\n{'='*70}", flush=True)

    df, split_arr, ts_arr, y, amt, active_nums, active_cats = load_dataset_splits(dataset, feat_cols, cat_cols)
    tr_mask = split_arr == "train"
    va_mask = split_arr == "val"
    te_mask = split_arr == "test"

    # Chronological 50/50 split of Validation into Val-Train (early stop + calibration fit) and Val-Select (selection + threshold tuning)
    t_val_mid = compute_val_subsplit_cutoff(ts_arr[va_mask])
    va_tr_mask = va_mask & (ts_arr <= t_val_mid)
    va_sel_mask = va_mask & (ts_arr > t_val_mid)

    # Train-only ordinal encoding for categoricals
    if active_cats:
        encode_categoricals_train_only(df, active_cats, tr_mask)

    # Filter constant/all-NaN Train-only columns and construct compact float32 matrix
    X_all, keep_cols, _, _ = prepare_tree_matrix(df, active_nums, active_cats, tr_mask)
    del df
    free_mem()

    X_tr = X_all[tr_mask].copy()
    X_va_tr = X_all[va_tr_mask].copy()
    X_va_sel = X_all[va_sel_mask].copy()
    X_te = X_all[te_mask].copy()
    y_tr, y_va_tr, y_va_sel, y_te = y[tr_mask], y[va_tr_mask], y[va_sel_mask], y[te_mask]
    a_va_tr, a_va_sel, a_te = amt[va_tr_mask], amt[va_sel_mask], amt[te_mask]
    del X_all, split_arr, ts_arr, y, amt
    free_mem()

    print(
        f"Split shapes: X_tr={X_tr.shape}, X_va_tr={X_va_tr.shape}, X_va_sel={X_va_sel.shape}, "
        f"X_te={X_te.shape} (t_val_mid={t_val_mid}) | active_feats={len(keep_cols)}",
        flush=True,
    )

    is_paysim = dataset == "paysim"
    pos_cnt = int(np.sum(y_tr == 1))
    lgb_xgb_params_info = "scale_pos_weight=1.0 (natural prior; early stopping on Val-Train)"

    results: Dict[str, Any] = {
        "dataset": dataset,
        "variant": variant,
        "n_features_active": len(keep_cols),
        "t_val_mid": int(t_val_mid),
        "n_train": int(len(y_tr)),
        "n_val_train": int(len(y_va_tr)),
        "n_val_select": int(len(y_va_sel)),
        "n_test": int(len(y_te)),
        "train_pos": pos_cnt,
        "val_train_pos": int(np.sum(y_va_tr == 1)),
        "val_select_pos": int(np.sum(y_va_sel == 1)),
        "test_pos": int(np.sum(y_te == 1)),
        "note": lgb_xgb_params_info,
        "models": {},
    }

    # --- 1) LightGBM ---
    print("  [LGBM] training...", flush=True)
    t0 = time.perf_counter()
    lgbm_clf = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=50 if is_paysim else 30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=SEED,
        n_jobs=6,
        force_col_wise=True,
        verbose=-1,
    )
    lgbm_clf.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va_tr, y_va_tr)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    tr_time = time.perf_counter() - t0
    p_va_tr = lgbm_clf.predict_proba(X_va_tr)[:, 1].astype(np.float32)
    p_va_sel = lgbm_clf.predict_proba(X_va_sel)[:, 1].astype(np.float32)
    p_te = lgbm_clf.predict_proba(X_te)[:, 1].astype(np.float32)
    lat = measure_inference_latency_ms(lambda x: lgbm_clf.predict_proba(x)[:, 1], X_te)
    save_preds(dataset, variant, "lgbm", "val_train", y_va_tr, a_va_tr, p_va_tr)
    save_preds(dataset, variant, "lgbm", "val_select", y_va_sel, a_va_sel, p_va_sel)
    save_preds(dataset, variant, "lgbm", "test", y_te, a_te, p_te)
    results["models"]["lgbm"] = {
        "train_seconds": float(tr_time),
        "best_iteration": int(lgbm_clf.best_iteration_),
        "val_train": ranking_metrics(y_va_tr, p_va_tr),
        "val_select": ranking_metrics(y_va_sel, p_va_sel),
        "test": ranking_metrics(y_te, p_te),
        "latency": lat,
    }
    print(f"  [LGBM] ValSel PR-AUC={results['models']['lgbm']['val_select']['pr_auc']:.5f} | Test PR-AUC={results['models']['lgbm']['test']['pr_auc']:.5f} | train={tr_time:.1f}s | lat={lat['batched_ms_per_txn']*1000:.2f} us/txn", flush=True)
    del lgbm_clf, p_va_tr, p_va_sel, p_te
    free_mem()

    # --- 2) XGBoost ---
    print("  [XGB] training...", flush=True)
    t0 = time.perf_counter()
    xgb_clf = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        device="cpu",
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=SEED,
        n_jobs=8,
        verbosity=0,
    )
    xgb_clf.fit(X_tr, y_tr, eval_set=[(X_va_tr, y_va_tr)], verbose=False)
    tr_time = time.perf_counter() - t0
    p_va_tr = xgb_clf.predict_proba(X_va_tr)[:, 1].astype(np.float32)
    p_va_sel = xgb_clf.predict_proba(X_va_sel)[:, 1].astype(np.float32)
    p_te = xgb_clf.predict_proba(X_te)[:, 1].astype(np.float32)
    lat = measure_inference_latency_ms(lambda x: xgb_clf.predict_proba(x)[:, 1], X_te)
    save_preds(dataset, variant, "xgb", "val_train", y_va_tr, a_va_tr, p_va_tr)
    save_preds(dataset, variant, "xgb", "val_select", y_va_sel, a_va_sel, p_va_sel)
    save_preds(dataset, variant, "xgb", "test", y_te, a_te, p_te)
    results["models"]["xgb"] = {
        "train_seconds": float(tr_time),
        "best_iteration": int(xgb_clf.best_iteration),
        "val_train": ranking_metrics(y_va_tr, p_va_tr),
        "val_select": ranking_metrics(y_va_sel, p_va_sel),
        "test": ranking_metrics(y_te, p_te),
        "latency": lat,
    }
    print(f"  [XGB]  ValSel PR-AUC={results['models']['xgb']['val_select']['pr_auc']:.5f} | Test PR-AUC={results['models']['xgb']['test']['pr_auc']:.5f} | train={tr_time:.1f}s | lat={lat['batched_ms_per_txn']*1000:.2f} us/txn", flush=True)
    del xgb_clf, p_va_tr, p_va_sel, p_te
    free_mem()

    # --- 3) Random Forest (train-only median imputed) ---
    print("  [RF] preparing imputed matrices...", flush=True)
    X_tr_i, X_va_tr_i, X_va_sel_i, X_te_i = (
        *fit_transform_imputed_train_only(X_tr, X_va_tr, X_te)[:2],
        fit_transform_imputed_train_only(X_tr, X_va_sel, X_te)[1],
        fit_transform_imputed_train_only(X_tr, X_va_tr, X_te)[2],
    )
    print("  [RF] training...", flush=True)
    t0 = time.perf_counter()
    rf_clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=16 if is_paysim else 18,
        min_samples_leaf=5 if is_paysim else 3,
        max_samples=0.25 if is_paysim else None,
        max_features="sqrt",
        n_jobs=6,
        random_state=SEED,
    )
    rf_clf.fit(X_tr_i, y_tr)
    tr_time = time.perf_counter() - t0
    p_va_tr = rf_clf.predict_proba(X_va_tr_i)[:, 1].astype(np.float32)
    p_va_sel = rf_clf.predict_proba(X_va_sel_i)[:, 1].astype(np.float32)
    p_te = rf_clf.predict_proba(X_te_i)[:, 1].astype(np.float32)
    lat = measure_inference_latency_ms(lambda x: rf_clf.predict_proba(x)[:, 1], X_te_i)
    save_preds(dataset, variant, "rf", "val_train", y_va_tr, a_va_tr, p_va_tr)
    save_preds(dataset, variant, "rf", "val_select", y_va_sel, a_va_sel, p_va_sel)
    save_preds(dataset, variant, "rf", "test", y_te, a_te, p_te)
    results["models"]["rf"] = {
        "train_seconds": float(tr_time),
        "n_estimators": 100,
        "max_depth": 16 if is_paysim else 18,
        "max_samples": 0.25 if is_paysim else 1.0,
        "val_train": ranking_metrics(y_va_tr, p_va_tr),
        "val_select": ranking_metrics(y_va_sel, p_va_sel),
        "test": ranking_metrics(y_te, p_te),
        "latency": lat,
    }
    print(f"  [RF]   ValSel PR-AUC={results['models']['rf']['val_select']['pr_auc']:.5f} | Test PR-AUC={results['models']['rf']['test']['pr_auc']:.5f} | train={tr_time:.1f}s | lat={lat['batched_ms_per_txn']*1000:.2f} us/txn", flush=True)
    del rf_clf, X_tr_i, X_va_tr_i, X_va_sel_i, X_te_i, p_va_tr, p_va_sel, p_te
    free_mem()

    # --- 4) Logistic Regression & 5) MLP (train-only median imputed + standardized) ---
    print("  [SCALING] fitting train-only scaler for LogReg & MLP...", flush=True)
    X_tr_s, X_va_tr_s, X_te_s = fit_transform_dense_train_only(X_tr, X_va_tr, X_te)
    _, X_va_sel_s, _ = fit_transform_dense_train_only(X_tr, X_va_sel, X_te[:1])
    del X_tr, X_va_tr, X_va_sel, X_te
    free_mem()

    print("  [LOGREG] training...", flush=True)
    t0 = time.perf_counter()
    lr_clf = LogisticRegression(
        alpha=1.0,
        solver="lbfgs",
        max_iter=200,
        random_state=SEED,
    )
    lr_clf.fit(X_tr_s, y_tr)
    tr_time = time.perf_counter() - t0
    p_va_tr = lr_clf.predict_proba(X_va_tr_s)[:, 1].astype(np.float32)
    p_va_sel = lr_clf.predict_proba(X_va_sel_s)[:, 1].astype(np.float32)
    p_te = lr_clf.predict_proba(X_te_s)[:, 1].astype(np.float32)
    lat = measure_inference_latency_ms(lambda x: lr_clf.predict_proba(x)[:, 1], X_te_s)
    save_preds(dataset, variant, "logreg", "val_train", y_va_tr, a_va_tr, p_va_tr)
    save_preds(dataset, variant, "logreg", "val_select", y_va_sel, a_va_sel, p_va_sel)
    save_preds(dataset, variant, "logreg", "test", y_te, a_te, p_te)
    results["models"]["logreg"] = {
        "train_seconds": float(tr_time),
        "val_train": ranking_metrics(y_va_tr, p_va_tr),
        "val_select": ranking_metrics(y_va_sel, p_va_sel),
        "test": ranking_metrics(y_te, p_te),
        "latency": lat,
    }
    print(f"  [LR]   ValSel PR-AUC={results['models']['logreg']['val_select']['pr_auc']:.5f} | Test PR-AUC={results['models']['logreg']['test']['pr_auc']:.5f} | train={tr_time:.1f}s | lat={lat['batched_ms_per_txn']*1000:.2f} us/txn", flush=True)
    del lr_clf, p_va_tr, p_va_sel, p_te
    free_mem()

    print("  [MLP] training (mini-batch Adam with Val-Train PR-AUC early stop)...", flush=True)
    t0 = time.perf_counter()
    mlp_clf, best_epoch = train_mlp_minibatch(
        X_tr_s,
        y_tr,
        X_va_tr_s,
        y_va_tr,
        seed=SEED,
        batch_size=16384 if is_paysim else 2048,
        max_epochs=15 if is_paysim else 20,
        patience=3,
        hidden=(64, 32) if is_paysim else (128, 64),
    )
    tr_time = time.perf_counter() - t0
    def _batched_mlp_pred(X_in: np.ndarray) -> np.ndarray:
        out = np.empty(len(X_in), dtype=np.float32)
        for s in range(0, len(X_in), 32768):
            out[s : s + 32768] = mlp_clf.predict_proba(X_in[s : s + 32768])[:, 1]
        return out
    p_va_tr = _batched_mlp_pred(X_va_tr_s)
    p_va_sel = _batched_mlp_pred(X_va_sel_s)
    p_te = _batched_mlp_pred(X_te_s)
    lat = measure_inference_latency_ms(lambda x: mlp_clf.predict_proba(x)[:, 1], X_te_s)
    save_preds(dataset, variant, "mlp", "val_train", y_va_tr, a_va_tr, p_va_tr)
    save_preds(dataset, variant, "mlp", "val_select", y_va_sel, a_va_sel, p_va_sel)
    save_preds(dataset, variant, "mlp", "test", y_te, a_te, p_te)
    results["models"]["mlp"] = {
        "train_seconds": float(tr_time),
        "best_epoch": int(best_epoch),
        "val_train": ranking_metrics(y_va_tr, p_va_tr),
        "val_select": ranking_metrics(y_va_sel, p_va_sel),
        "test": ranking_metrics(y_te, p_te),
        "latency": lat,
    }
    print(f"  [MLP]  ValSel PR-AUC={results['models']['mlp']['val_select']['pr_auc']:.5f} | Test PR-AUC={results['models']['mlp']['test']['pr_auc']:.5f} | train={tr_time:.1f}s (ep={best_epoch}) | lat={lat['batched_ms_per_txn']*1000:.2f} us/txn", flush=True)
    del mlp_clf, X_tr_s, X_va_tr_s, X_va_sel_s, X_te_s, p_va_tr, p_va_sel, p_te
    free_mem()

    return results


def main() -> None:
    ensure_dirs()
    manifest = load_json(RESULTS_DIR / "feature_manifest.json")
    out_path = RESULTS_DIR / "model_results.json"
    all_res: Dict[str, Any] = load_json(out_path) if out_path.exists() else {}

    skip_existing = "--skip-existing" in sys.argv
    for dataset in ["paysim", "ieee_cis"]:
        all_res.setdefault(dataset, {})
        for variant in ["base", "full"]:
            if skip_existing and variant in all_res[dataset] and len(all_res[dataset][variant].get("models", {})) == 5:
                print(f"[SKIP] {dataset} {variant} already completed in model_results.json")
                continue
            with timer(f"Train {dataset} {variant}"):
                all_res[dataset][variant] = run_dataset_variant(dataset, variant, manifest[dataset])
            save_json(all_res, out_path)  # checkpoint after each run

    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
