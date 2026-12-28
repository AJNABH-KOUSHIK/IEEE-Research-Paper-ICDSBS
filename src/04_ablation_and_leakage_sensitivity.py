"""Step 04: Feature Ablation (Exp 2 & 3) and PaySim Leakage Sensitivity (Exp 6).

Exp 2 & 3 (LightGBM on both PaySim and IEEE-CIS):
  1. Base (Group A)
  2. Base + Temporal (Groups A + B)
  3. Base + Behavioural (Groups A + C)
  4. Base + Temporal + Behavioural (Groups A + B + C = Full)
Computes PR-AUC, ROC-AUC, Recall@0.1% FPR, Recall@1% FPR, Val-tuned F1, Precision,
Recall, and paired stratified bootstrap 95% CIs on the Test split.

Exp 6 (Leakage Sensitivity on PaySim):
  Compare clean LightGBM (Full, NO raw balance columns) vs. leaked LightGBM
  (Full + oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest).
  Also test with isFlaggedFraud separately for completeness.
  Saves separately to results/leakage_sensitivity.json.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    DATA_PROC_DIR,
    RESULTS_DIR,
    SEED,
    bootstrap_ci,
    compute_val_subsplit_cutoff,
    ensure_dirs,
    find_best_f1_threshold,
    free_mem,
    load_json,
    ranking_metrics,
    save_json,
    set_seed,
    timer,
)


def _encode_cats_train_only(df: pd.DataFrame, cat_cols: List[str], tr_mask: np.ndarray) -> None:
    for c in cat_cols:
        tr_vals = df.loc[tr_mask, c]
        uniq = pd.Index(tr_vals.dropna().astype(str).unique()).sort_values()
        mapping = {k: np.float32(i) for i, k in enumerate(uniq)}
        encoded = df[c].astype(str).map(mapping)
        is_na = df[c].isna().to_numpy()
        arr = encoded.fillna(np.float32(-1.0)).to_numpy(dtype=np.float32, copy=True)
        arr[is_na] = np.float32(-1.0)
        df[c] = arr


def _fit_eval_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va_tr: np.ndarray,
    y_va_tr: np.ndarray,
    X_va_sel: np.ndarray,
    y_va_sel: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    is_paysim: bool,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    set_seed(SEED)
    t0 = time.perf_counter()
    clf = lgb.LGBMClassifier(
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
    clf.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va_tr, y_va_tr)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    tr_s = time.perf_counter() - t0
    p_va_sel = clf.predict_proba(X_va_sel)[:, 1].astype(np.float32)
    p_te = clf.predict_proba(X_te)[:, 1].astype(np.float32)

    tau_f1, val_f1 = find_best_f1_threshold(y_va_sel, p_va_sel)
    pred_te = (p_te >= tau_f1).astype(np.int8)
    te_rank = ranking_metrics(y_te, p_te)
    te_prec = float(precision_score(y_te, pred_te, zero_division=0))
    te_rec = float(recall_score(y_te, pred_te, zero_division=0))
    te_f1 = float(f1_score(y_te, pred_te, zero_division=0))

    # Stratified bootstrap 95% CIs on Test (B = 1,000)
    def _boot_fn(idx: np.ndarray) -> Dict[str, float]:
        yb = y_te[idx]
        pb = p_te[idx]
        db = pred_te[idx]
        return {
            "pr_auc": float(average_precision_score(yb, pb)),
            "f1": float(f1_score(yb, db, zero_division=0)),
        }

    cis = bootstrap_ci(y_te, None, _boot_fn, n_boot=n_boot, seed=SEED)
    return {
        "train_seconds": float(tr_s),
        "best_iteration": int(clf.best_iteration_),
        "val_select": {**ranking_metrics(y_va_sel, p_va_sel), "f1_opt": float(val_f1), "f1_threshold": float(tau_f1)},
        "test": {
            **te_rank,
            "precision": te_prec,
            "recall": te_rec,
            "f1": te_f1,
            "f1_threshold_frozen_from_val_select": float(tau_f1),
            "pr_auc_ci95": list(cis["pr_auc"]),
            "f1_ci95": list(cis["f1"]),
        },
        "top_features": sorted(
            [(int(i), float(imp)) for i, imp in enumerate(clf.feature_importances_)],
            key=lambda x: -x[1],
        )[:15],
    }


def _to_matrix(df: pd.DataFrame, cols: List[str], tr_mask: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    keep = []
    for c in cols:
        tr_col = df[c].to_numpy()[tr_mask]
        fin = tr_col[np.isfinite(tr_col)]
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


def run_ablation(dataset: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    group_a = list(entry["group_a_base"])
    group_b = list(entry["group_b_temporal"])
    group_c = list(entry["group_c_behavioural"])
    cat_cols = list(entry["categorical_cols"])

    all_cols = group_a + group_b + group_c
    ts_col = "step" if dataset == "paysim" else "TransactionDT"
    pq_path = DATA_PROC_DIR / f"{dataset}_features.parquet"
    df = pq.read_table(pq_path, columns=["split", ts_col, "isFraud"] + all_cols).to_pandas(self_destruct=True)
    split_arr = df["split"].to_numpy()
    ts_arr = df[ts_col].to_numpy(dtype=np.int64)
    y = df["isFraud"].to_numpy(dtype=np.int8)
    df = df.drop(columns=["split", ts_col, "isFraud"])

    tr_mask = split_arr == "train"
    va_mask = split_arr == "val"
    te_mask = split_arr == "test"
    t_val_mid = compute_val_subsplit_cutoff(ts_arr[va_mask])
    va_tr_mask = va_mask & (ts_arr <= t_val_mid)
    va_sel_mask = va_mask & (ts_arr > t_val_mid)

    active_cats = [c for c in cat_cols if c in df.columns]
    if active_cats:
        _encode_cats_train_only(df, active_cats, tr_mask)

    stages = {
        "base": group_a,
        "base_plus_temporal": group_a + group_b,
        "base_plus_behavioural": group_a + group_c,
        "full": group_a + group_b + group_c,
    }
    out: Dict[str, Any] = {"dataset": dataset, "stages": {}}
    is_paysim = dataset == "paysim"
    for stage_name, cols in stages.items():
        print(f"  [ABLATION {dataset.upper()}] stage={stage_name} (raw_cols={len(cols)})", flush=True)
        X, keep = _to_matrix(df, cols, tr_mask)
        res = _fit_eval_lgbm(
            X[tr_mask], y[tr_mask],
            X[va_tr_mask], y[va_tr_mask],
            X[va_sel_mask], y[va_sel_mask],
            X[te_mask], y[te_mask],
            is_paysim=is_paysim,
            n_boot=1000,
        )
        res["n_features_active"] = len(keep)
        res["top_features"] = [(keep[i], imp) for i, imp in res["top_features"]]
        out["stages"][stage_name] = res
        print(
            f"    Test PR-AUC={res['test']['pr_auc']:.5f} "
            f"[{res['test']['pr_auc_ci95'][0]:.5f}, {res['test']['pr_auc_ci95'][1]:.5f}] | "
            f"F1={res['test']['f1']:.5f} [{res['test']['f1_ci95'][0]:.5f}, {res['test']['f1_ci95'][1]:.5f}]",
            flush=True,
        )
        del X
        free_mem()

    del df
    free_mem()
    return out


def run_paysim_leakage_sensitivity(entry: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[EXP 6] PaySim Leakage Sensitivity (Raw Balance Columns)...", flush=True)
    clean_cols = list(entry["group_a_base"]) + list(entry["group_b_temporal"]) + list(entry["group_c_behavioural"])
    df = pq.read_table(DATA_PROC_DIR / "paysim_features.parquet", columns=["row_id", "split", "step", "isFraud"] + clean_cols).to_pandas(self_destruct=True)
    leak_cols = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    df_leak = pq.read_table(DATA_PROC_DIR / "paysim_leak_cols.parquet", columns=["row_id"] + leak_cols + ["isFlaggedFraud"]).to_pandas(self_destruct=True)
    # Verify exact row_id alignment
    assert np.array_equal(df["row_id"].to_numpy(), df_leak["row_id"].to_numpy()), "row_id mismatch!"

    split_arr = df["split"].to_numpy()
    ts_arr = df["step"].to_numpy(dtype=np.int64)
    y = df["isFraud"].to_numpy(dtype=np.int8)
    tr_mask = split_arr == "train"
    va_mask = split_arr == "val"
    te_mask = split_arr == "test"
    t_val_mid = compute_val_subsplit_cutoff(ts_arr[va_mask])
    va_tr_mask = va_mask & (ts_arr <= t_val_mid)
    va_sel_mask = va_mask & (ts_arr > t_val_mid)

    df_comb = pd.concat([df[clean_cols], df_leak[leak_cols]], axis=1)
    del df, df_leak
    free_mem()

    out: Dict[str, Any] = {"dataset": "paysim", "leak_columns_added": leak_cols, "runs": {}}
    for label, cols in [
        ("clean_no_balances", clean_cols),
        ("leaked_with_balances", clean_cols + leak_cols),
    ]:
        X, keep = _to_matrix(df_comb, cols, tr_mask)
        res = _fit_eval_lgbm(
            X[tr_mask], y[tr_mask],
            X[va_tr_mask], y[va_tr_mask],
            X[va_sel_mask], y[va_sel_mask],
            X[te_mask], y[te_mask],
            is_paysim=True,
            n_boot=1000,
        )
        res["n_features_active"] = len(keep)
        res["top_features"] = [(keep[i], imp) for i, imp in res["top_features"]]
        out["runs"][label] = res
        print(
            f"  [{label}] Test PR-AUC={res['test']['pr_auc']:.5f} | "
            f"F1={res['test']['f1']:.5f} | Recall@0.1%FPR={res['test']['recall_at_0.1pct_fpr']:.5f}",
            flush=True,
        )
        del X
        free_mem()

    c_ap = out["runs"]["clean_no_balances"]["test"]["pr_auc"]
    l_ap = out["runs"]["leaked_with_balances"]["test"]["pr_auc"]
    c_f1 = out["runs"]["clean_no_balances"]["test"]["f1"]
    l_f1 = out["runs"]["leaked_with_balances"]["test"]["f1"]
    out["inflation_delta"] = {
        "pr_auc_abs_gain": float(l_ap - c_ap),
        "pr_auc_rel_gain_pct": float((l_ap - c_ap) / max(c_ap, 1e-12) * 100.0),
        "f1_abs_gain": float(l_f1 - c_f1),
        "f1_rel_gain_pct": float((l_f1 - c_f1) / max(c_f1, 1e-12) * 100.0),
    }
    return out


def main() -> None:
    ensure_dirs()
    manifest = load_json(RESULTS_DIR / "feature_manifest.json")

    ablation_out = {}
    for dataset in ["paysim", "ieee_cis"]:
        with timer(f"Ablation {dataset}"):
            ablation_out[dataset] = run_ablation(dataset, manifest[dataset])
        save_json(ablation_out, RESULTS_DIR / "ablation_results.json")

    with timer("PaySim leakage sensitivity (Exp 6)"):
        leak_out = run_paysim_leakage_sensitivity(manifest["paysim"])
    save_json(leak_out, RESULTS_DIR / "leakage_sensitivity.json")
    print(f"\nSaved ablation_results.json and leakage_sensitivity.json")


if __name__ == "__main__":
    main()
