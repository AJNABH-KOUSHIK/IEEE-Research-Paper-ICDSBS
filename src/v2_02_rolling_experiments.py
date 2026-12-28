"""V2 Step 02: Rolling-Origin Windows, Simulated Label Delays, 6-Partition Isolation, and 5-Seed Runs.

Executes:
- 3 rolling-origin windows (W1, W2, W3) x 4 label delays:
  * PaySim: 0d (0h), 1d (24h), 3d (72h), 7d (168h)
  * IEEE-CIS: 0d (0s), 1d (86400s), 7d (604800s), 30d (2592000s)
- At 0d delay across W1, W2, W3: trains all 5 converged models (LogReg, RF, XGB, MLP, LGBM).
- At 1d, 3d/7d, 7d/30d delays across W1, W2, W3: trains LGBM and MLP (leading tree & neural models).
- Multi-seed (42, 43, 44, 45, 46) on W2 (0d) for RF, XGB, MLP, LGBM to quantify seed variance.
- Strict 6-partition isolation:
  * P1 (65% of <= T_lab): Train + Fit imputers/scalers/encoders
  * P2 (10% of <= T_lab): Early stopping (binary_logloss / BCE loss)
  * P3 (10% of <= T_lab): Calibration fit (saved OOF)
  * P4 (7.5% of <= T_lab): Calibrator selection (saved OOF)
  * P5 (7.5% of <= T_lab): Policy & K selection (saved OOF)
  * P6 (T_cut < ts <= T_end): Future Test (saved OOF)

Saves: results/v2/rolling_results.json + results/v2/oof/*.parquet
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
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_utils import (
    DATA_V2_DIR,
    IEEE_DELAYS,
    IEEE_WINDOWS,
    OOF_V2_DIR,
    PAYSIM_DELAYS,
    PAYSIM_WINDOWS,
    RESULTS_V2_DIR,
    SEED,
    SEEDS_MULTI,
    compute_six_partitions,
    ensure_v2_dirs,
    free_mem,
    load_json,
    ranking_metrics,
    save_json,
    set_seed,
    timer,
)


class FastMLPClassifier:
    """Memory-safe BLAS float32 ReLU MLP with Adam & BCE loss."""

    def __init__(self, layer_sizes: List[int], lr: float = 1e-3, weight_decay: float = 1e-4, seed: int = SEED):
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.weight_decay = weight_decay
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for d_in, d_out in zip(layer_sizes[:-1], layer_sizes[1:]):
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
            h = np.maximum(h @ self.W[i] + self.b[i], 0.0)
            acts.append(h)
        logits = np.clip(h @ self.W[-1] + self.b[-1], -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        return acts, p

    def step(self, Xb: np.ndarray, yb: np.ndarray) -> None:
        self.t += 1
        n = np.float32(Xb.shape[0])
        acts, p = self._forward(Xb)
        delta = (p - yb.reshape(-1, 1)) / n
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
            self.W[i] -= np.float32(self.lr) * (self.mW[i] / bc1) / (np.sqrt(self.vW[i] / bc2) + eps)
            self.b[i] -= np.float32(self.lr) * (self.mb[i] / bc1) / (np.sqrt(self.vb[i] / bc2) + eps)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=np.float32)
        for s in range(0, len(X), 65536):
            _, p = self._forward(X[s : s + 65536].astype(np.float32, copy=False))
            out[s : s + 65536] = p.ravel()
        return np.column_stack([1.0 - out, out])

    def get_state(self):
        return ([w.copy() for w in self.W], [b.copy() for b in self.b])

    def set_state(self, state) -> None:
        self.W = [w.copy() for w in state[0]]
        self.b = [b.copy() for b in state[1]]


def train_mlp(
    X_p1: np.ndarray,
    y_p1: np.ndarray,
    X_p2: np.ndarray,
    y_p2: np.ndarray,
    seed: int,
    batch_size: int,
    max_epochs: int = 30,
    patience: int = 4,
    hidden: Tuple[int, ...] = (64, 32),
) -> Tuple[FastMLPClassifier, int]:
    rng = np.random.default_rng(seed)
    clf = FastMLPClassifier([X_p1.shape[1], *hidden, 1], lr=1e-3, weight_decay=1e-4, seed=seed)
    y_f = y_p1.astype(np.float32, copy=False)
    n = len(y_f)
    best_loss = float("inf")
    best_ep = 0
    best_state = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            clf.step(X_p1[idx], y_f[idx])
        p2 = np.clip(clf.predict_proba(X_p2)[:, 1], 1e-6, 1.0 - 1e-6)
        loss = float(log_loss(y_p2, p2, labels=[0, 1]))
        if loss < best_loss - 1e-5:
            best_loss = loss
            best_ep = ep
            best_state = clf.get_state()
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    if best_state is not None:
        clf.set_state(best_state)
    return clf, best_ep


def encode_cats_p1_only(df: pd.DataFrame, cat_cols: List[str], p1_mask: np.ndarray) -> pd.DataFrame:
    df = df.copy()
    for c in cat_cols:
        tr_vals = df.loc[p1_mask, c]
        uniq = pd.Index(tr_vals.dropna().astype(str).unique()).sort_values()
        mapping = {k: np.float32(i) for i, k in enumerate(uniq)}
        encoded = df[c].astype(str).map(mapping)
        is_na = df[c].isna().to_numpy()
        arr = encoded.fillna(np.float32(-1.0)).to_numpy(dtype=np.float32, copy=True)
        arr[is_na] = np.float32(-1.0)
        df[c] = arr
    return df


def build_p1_filtered_matrix(df: pd.DataFrame, cols: List[str], p1_mask: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    keep = []
    for c in cols:
        col = df[c].to_numpy()[p1_mask]
        fin = col[np.isfinite(col)]
        if fin.size == 0 or np.min(fin) == np.max(fin):
            continue
        keep.append(c)
    X = np.empty((len(df), len(keep)), dtype=np.float32)
    for j, c in enumerate(keep):
        arr = df[c].to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(arr).all():
            arr = np.where(np.isinf(arr), np.nan, arr).astype(np.float32, copy=False)
        X[:, j] = arr
    return X, keep


def fit_imputer_and_scaler_p1(X_p1: np.ndarray, standardize: bool = False):
    n_feat = X_p1.shape[1]
    medians = np.zeros(n_feat, dtype=np.float32)
    means = np.zeros(n_feat, dtype=np.float32)
    stds = np.ones(n_feat, dtype=np.float32)
    clip_val = 1e6 if standardize else 1e9
    for j in range(n_feat):
        fin = X_p1[:, j][np.isfinite(X_p1[:, j])]
        med = np.float32(np.median(fin)) if fin.size > 0 else np.float32(0.0)
        medians[j] = med
        if standardize:
            filled = np.clip(np.where(np.isfinite(X_p1[:, j]), X_p1[:, j], med), -clip_val, clip_val)
            means[j] = np.float32(np.mean(filled))
            sd = np.float32(np.std(filled))
            stds[j] = sd if sd > 1e-6 else np.float32(1.0)

    def _transform(X: np.ndarray) -> np.ndarray:
        out = np.empty_like(X, dtype=np.float32)
        for j in range(n_feat):
            filled = np.clip(np.where(np.isfinite(X[:, j]), X[:, j], medians[j]), -clip_val, clip_val)
            out[:, j] = np.clip((filled - means[j]) / stds[j], -10.0, 10.0) if standardize else filled
        return out

    return _transform


def save_oof(
    dataset: str,
    win_name: str,
    delay_name: str,
    model_name: str,
    seed: int,
    part_name: str,
    ts: np.ndarray,
    y: np.ndarray,
    amt: np.ndarray,
    prob: np.ndarray,
) -> None:
    out_path = OOF_V2_DIR / f"{dataset}_{win_name}_{delay_name}_{model_name}_s{seed}_{part_name}.parquet"
    tbl = pa.table(
        {
            "ts": pa.array(ts.astype(np.int64)),
            "isFraud": pa.array(y.astype(np.int8)),
            "amount": pa.array(amt.astype(np.float32)),
            "prob": pa.array(prob.astype(np.float32)),
        }
    )
    pq.write_table(tbl, out_path, compression="zstd")


def run_single_cell(
    dataset: str,
    df_raw: pd.DataFrame,
    ts_all: np.ndarray,
    y_all: np.ndarray,
    amt_all: np.ndarray,
    feat_cols: List[str],
    cat_cols: List[str],
    win: Dict[str, Any],
    delay: Dict[str, Any],
    models_to_run: List[str],
    seed: int = SEED,
) -> Dict[str, Any]:
    set_seed(seed)
    is_paysim = dataset == "paysim"
    parts = compute_six_partitions(ts_all, win["t_cut"], win["t_end"], delay["delta_ts"])
    m = parts["masks"]

    # Slice only rows <= T_end (ignore rows after T_end)
    active_mask = ts_all <= win["t_end"]
    df_sub = df_raw.loc[active_mask, feat_cols]
    ts = ts_all[active_mask]
    y = y_all[active_mask]
    amt = amt_all[active_mask]
    p1 = m["P1"][active_mask]
    p2 = m["P2"][active_mask]
    p3 = m["P3"][active_mask]
    p4 = m["P4"][active_mask]
    p5 = m["P5"][active_mask]
    p6 = m["P6"][active_mask]

    active_cats = [c for c in cat_cols if c in df_sub.columns]
    if active_cats:
        df_sub = encode_cats_p1_only(df_sub, active_cats, p1)

    X_all, keep_cols = build_p1_filtered_matrix(df_sub, feat_cols, p1)
    del df_sub
    free_mem()

    X_p1, y_p1 = X_all[p1], y[p1]
    X_p2, y_p2 = X_all[p2], y[p2]
    eval_slices = {
        "P3": (X_all[p3], ts[p3], y[p3], amt[p3]),
        "P4": (X_all[p4], ts[p4], y[p4], amt[p4]),
        "P5": (X_all[p5], ts[p5], y[p5], amt[p5]),
        "P6": (X_all[p6], ts[p6], y[p6], amt[p6]),
    }

    cell_out: Dict[str, Any] = {
        "dataset": dataset,
        "window": win["name"],
        "delay": delay["name"],
        "seed": seed,
        "t_lab": parts["t_lab"],
        "t_cut": parts["t_cut"],
        "t_end": parts["t_end"],
        "n_features": len(keep_cols),
        "counts": {
            k: {"rows": int(np.sum(m[k])), "frauds": int(np.sum(y_all[m[k]] == 1))}
            for k in ["P1", "P2", "P3", "P4", "P5", "GAP", "P6"]
        },
        "models": {},
    }

    def _record_oof(m_name: str, pred_fn, X_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> Dict[str, Any]:
        metrics = {}
        for pname, (Xp, tsp, yp, amtp) in X_map.items():
            pr = pred_fn(Xp).astype(np.float32)
            save_oof(dataset, win["name"], delay["name"], m_name, seed, pname, tsp, yp, amtp, pr)
            metrics[pname] = ranking_metrics(yp, pr)
        return metrics

    # 1) LightGBM (early stop on binary_logloss, n_estimators=2000)
    if "lgbm" in models_to_run:
        t0 = time.perf_counter()
        clf = lgb.LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50 if is_paysim else 30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=6,
            force_col_wise=True,
            verbose=-1,
        )
        clf.fit(
            X_p1, y_p1,
            eval_set=[(X_p2, y_p2)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        tr_s = time.perf_counter() - t0
        m_res = _record_oof("lgbm", lambda x: clf.predict_proba(x)[:, 1], eval_slices)
        cell_out["models"]["lgbm"] = {"train_s": float(tr_s), "best_iter": int(clf.best_iteration_), **m_res}
        print(f"    [LGBM s={seed}] iter={clf.best_iteration_:4d} | P6 PR-AUC={m_res['P6']['pr_auc']:.4f} | {tr_s:.1f}s", flush=True)
        del clf
        free_mem()

    # 2) XGBoost (early stop on logloss, n_estimators=2000)
    if "xgb" in models_to_run:
        t0 = time.perf_counter()
        clf = xgb.XGBClassifier(
            n_estimators=2000,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            device="cpu",
            eval_metric="auc",
            early_stopping_rounds=50,
            random_state=seed,
            n_jobs=8,
            verbosity=0,
        )
        clf.fit(X_p1, y_p1, eval_set=[(X_p2, y_p2)], verbose=False)
        tr_s = time.perf_counter() - t0
        m_res = _record_oof("xgb", lambda x: clf.predict_proba(x)[:, 1], eval_slices)
        cell_out["models"]["xgb"] = {"train_s": float(tr_s), "best_iter": int(clf.best_iteration), **m_res}
        print(f"    [XGB  s={seed}] iter={clf.best_iteration:4d} | P6 PR-AUC={m_res['P6']['pr_auc']:.4f} | {tr_s:.1f}s", flush=True)
        del clf
        free_mem()

    # 3) Random Forest (P1-fitted median imputer)
    if "rf" in models_to_run:
        imp_fn = fit_imputer_and_scaler_p1(X_p1, standardize=False)
        X_p1_i = imp_fn(X_p1)
        eval_i = {k: (imp_fn(v[0]), v[1], v[2], v[3]) for k, v in eval_slices.items()}
        t0 = time.perf_counter()
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=16 if is_paysim else 18,
            min_samples_leaf=5 if is_paysim else 3,
            max_samples=0.25 if is_paysim else None,
            max_features="sqrt",
            n_jobs=6,
            random_state=seed,
        )
        clf.fit(X_p1_i, y_p1)
        tr_s = time.perf_counter() - t0
        m_res = _record_oof("rf", lambda x: clf.predict_proba(x)[:, 1], eval_i)
        cell_out["models"]["rf"] = {"train_s": float(tr_s), **m_res}
        print(f"    [RF   s={seed}]          | P6 PR-AUC={m_res['P6']['pr_auc']:.4f} | {tr_s:.1f}s", flush=True)
        del clf, X_p1_i, eval_i
        free_mem()

    # 4) Logistic Regression & 5) MLP (P1-fitted median imputer + StandardScaler)
    if "logreg" in models_to_run or "mlp" in models_to_run:
        sc_fn = fit_imputer_and_scaler_p1(X_p1, standardize=True)
        X_p1_s = sc_fn(X_p1)
        X_p2_s = sc_fn(X_p2)
        eval_s = {k: (sc_fn(v[0]), v[1], v[2], v[3]) for k, v in eval_slices.items()}

        if "logreg" in models_to_run:
            t0 = time.perf_counter()
            clf = LogisticRegression(alpha=1.0, solver="lbfgs", max_iter=1000, random_state=seed)
            clf.fit(X_p1_s, y_p1)
            tr_s = time.perf_counter() - t0
            m_res = _record_oof("logreg", lambda x: clf.predict_proba(x)[:, 1], eval_s)
            cell_out["models"]["logreg"] = {"train_s": float(tr_s), "n_iter": int(clf.n_iter_[0]), **m_res}
            print(f"    [LR   s={seed}] iter={int(clf.n_iter_[0]):4d} | P6 PR-AUC={m_res['P6']['pr_auc']:.4f} | {tr_s:.1f}s", flush=True)
            del clf
            free_mem()

        if "mlp" in models_to_run:
            t0 = time.perf_counter()
            clf, best_ep = train_mlp(
                X_p1_s, y_p1, X_p2_s, y_p2,
                seed=seed,
                batch_size=16384 if is_paysim else 2048,
                max_epochs=30,
                patience=4,
                hidden=(64, 32) if is_paysim else (128, 64),
            )
            tr_s = time.perf_counter() - t0
            m_res = _record_oof("mlp", lambda x: clf.predict_proba(x)[:, 1], eval_s)
            cell_out["models"]["mlp"] = {"train_s": float(tr_s), "best_epoch": int(best_ep), **m_res}
            print(f"    [MLP  s={seed}] ep  ={best_ep:4d} | P6 PR-AUC={m_res['P6']['pr_auc']:.4f} | {tr_s:.1f}s", flush=True)
            del clf
            free_mem()

        del X_p1_s, X_p2_s, eval_s

    del X_all, X_p1, X_p2, eval_slices
    free_mem()
    return cell_out


def main() -> None:
    ensure_v2_dirs()
    mf = load_json(RESULTS_V2_DIR / "feature_audit_v2.json")
    out_path = RESULTS_V2_DIR / "rolling_results.json"
    all_out: Dict[str, Any] = load_json(out_path) if out_path.exists() else {"datasets": {}, "multi_seed_w2_0d": {}}

    configs = [
        ("paysim", "step", PAYSIM_WINDOWS, PAYSIM_DELAYS),
        ("ieee_cis", "TransactionDT", IEEE_WINDOWS, IEEE_DELAYS),
    ]

    for ds, ts_col, windows, delays in configs:
        entry = mf[ds]
        feat_cols = (
            entry["group_a_base"]
            + entry["group_b_temporal"]
            + entry["group_c_behavioural"]
            + entry["group_d_relational"]
        )
        cat_cols = entry["categorical_cols"]
        pq_path = DATA_V2_DIR / f"{ds}_v2.parquet"

        print(f"\n{'='*70}\nLoading V2 dataset: {ds.upper()} ({len(feat_cols)} features)\n{'='*70}", flush=True)
        req_cols = list(dict.fromkeys([ts_col, "isFraud", "amount"] + feat_cols))
        df = pq.read_table(pq_path, columns=req_cols).to_pandas(self_destruct=True)
        ts_all = df[ts_col].to_numpy(dtype=np.int64)
        y_all = df["isFraud"].to_numpy(dtype=np.int8)
        amt_all = df["amount"].to_numpy(dtype=np.float32)
        for c in feat_cols:
            if c not in cat_cols and df[c].dtype != np.float32:
                df[c] = df[c].astype(np.float32, copy=False)

        all_out["datasets"].setdefault(ds, {})
        for win in windows:
            for delay in delays:
                cell_key = f"{win['name']}_{delay['name']}"
                models_to_run = ["lgbm", "xgb", "rf", "logreg", "mlp"] if delay["name"] == "0d" else ["lgbm", "mlp"]
                if cell_key in all_out["datasets"][ds]:
                    print(f"  [SKIP] {ds} {cell_key} already done")
                    continue
                print(f"\n  [{ds.upper()} | {win['name']} | delay={delay['name']}] models={models_to_run}", flush=True)
                with timer(f"{ds} {cell_key}"):
                    all_out["datasets"][ds][cell_key] = run_single_cell(
                        ds, df, ts_all, y_all, amt_all, feat_cols, cat_cols, win, delay, models_to_run, seed=SEED
                    )
                save_json(all_out, out_path)

        # Multi-seed on W2, 0d delay (seeds 43..46; seed 42 already in datasets[ds]['W2_0d'])
        all_out["multi_seed_w2_0d"].setdefault(ds, {"42": all_out["datasets"][ds]["W2_0d"]["models"]})
        w2 = windows[1]
        d0 = delays[0]
        for s in SEEDS_MULTI[1:]:
            s_key = str(s)
            if s_key in all_out["multi_seed_w2_0d"][ds]:
                print(f"  [SKIP] {ds} W2_0d seed={s} already done")
                continue
            print(f"\n  [{ds.upper()} | W2_0d | seed={s}]", flush=True)
            res_s = run_single_cell(
                ds, df, ts_all, y_all, amt_all, feat_cols, cat_cols, w2, d0, ["lgbm", "xgb", "rf", "mlp"], seed=s
            )
            all_out["multi_seed_w2_0d"][ds][s_key] = res_s["models"]
            save_json(all_out, out_path)

        del df, ts_all, y_all, amt_all
        free_mem()

    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
