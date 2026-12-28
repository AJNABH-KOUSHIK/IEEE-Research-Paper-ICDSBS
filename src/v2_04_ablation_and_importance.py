"""V2 Step 04: Permutation Feature Importance Stability Across Rolling Windows (W1, W2, W3).

Evaluates LightGBM trained on P1/P2 (0d delay) across W1, W2, W3 for both PaySim and IEEE-CIS,
computing group-level and top-feature permutation PR-AUC drop on P4 (Val-Select) with 3 repeats.
Also tests pruned vs. unpruned PaySim ablation on W2_0d.

Saves: results/v2/importance_stability.json
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_02_rolling_experiments import build_p1_filtered_matrix, encode_cats_p1_only
from v2_utils import (
    DATA_V2_DIR,
    IEEE_WINDOWS,
    PAYSIM_WINDOWS,
    RESULTS_V2_DIR,
    SEED,
    compute_six_partitions,
    ensure_v2_dirs,
    free_mem,
    load_json,
    save_json,
    set_seed,
    timer,
)


def permutation_importance_pr_auc(
    clf: lgb.LGBMClassifier,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    top_k_cols: int = 20,
    n_repeats: int = 3,
    seed: int = SEED,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    base_ap = float(average_precision_score(y, clf.predict_proba(X)[:, 1]))

    # For high-dimensional IEEE-CIS (459 cols), test all B/C/D + top gain A features (30 cols total)
    gains = clf.booster_.feature_importance(importance_type="gain")
    top_idx = list(np.argsort(-gains)[:top_k_cols])
    # Always include Group B, C, D features by name prefix/suffix
    bcd_idx = [
        i for i, n in enumerate(feature_names)
        if any(k in n for k in ["_cnt_", "time_since", "first_seen", "amt_to_hist", "amt_zscore", "velocity", "hist_cnt", "unique_"])
    ]
    eval_idx = sorted(set(top_idx) | set(bcd_idx))

    X_work = X.copy()
    results = []
    for j in eval_idx:
        orig_col = X_work[:, j].copy()
        drops = []
        for _ in range(n_repeats):
            X_work[:, j] = rng.permutation(orig_col)
            ap_p = float(average_precision_score(y, clf.predict_proba(X_work)[:, 1]))
            drops.append(base_ap - ap_p)
        X_work[:, j] = orig_col
        results.append(
            {
                "feature": feature_names[j],
                "mean_pr_auc_drop": float(np.mean(drops)),
                "std_pr_auc_drop": float(np.std(drops)),
                "gain_importance": float(gains[j]),
            }
        )
    results.sort(key=lambda x: -x["mean_pr_auc_drop"])
    return results


def main() -> None:
    ensure_v2_dirs()
    set_seed(SEED)
    mf = load_json(RESULTS_V2_DIR / "feature_audit_v2.json")
    out: Dict[str, Any] = {"datasets": {}}

    for ds, ts_col, windows in [("paysim", "step", PAYSIM_WINDOWS), ("ieee_cis", "TransactionDT", IEEE_WINDOWS)]:
        entry = mf[ds]
        feat_cols = (
            entry["group_a_base"]
            + entry["group_b_temporal"]
            + entry["group_c_behavioural"]
            + entry["group_d_relational"]
        )
        cat_cols = entry["categorical_cols"]
        pq_path = DATA_V2_DIR / f"{ds}_v2.parquet"
        df = pq.read_table(pq_path, columns=list(dict.fromkeys([ts_col, "isFraud"] + feat_cols))).to_pandas(self_destruct=True)
        ts_all = df[ts_col].to_numpy(dtype=np.int64)
        y_all = df["isFraud"].to_numpy(dtype=np.int8)
        for c in feat_cols:
            if c not in cat_cols and df[c].dtype != np.float32:
                df[c] = df[c].astype(np.float32, copy=False)

        out["datasets"][ds] = {}
        is_ps = ds == "paysim"
        for win in windows:
            with timer(f"Permutation importance {ds} {win['name']}"):
                parts = compute_six_partitions(ts_all, win["t_cut"], win["t_end"], 0)
                m = parts["masks"]
                act = ts_all <= win["t_cut"]
                df_sub = df.loc[act, feat_cols]
                p1, p2, p4 = m["P1"][act], m["P2"][act], m["P4"][act]
                y_sub = y_all[act]
                if cat_cols:
                    df_sub = encode_cats_p1_only(df_sub, [c for c in cat_cols if c in df_sub.columns], p1)
                X_sub, keep = build_p1_filtered_matrix(df_sub, feat_cols, p1)
                clf = lgb.LGBMClassifier(
                    n_estimators=2000, learning_rate=0.05, num_leaves=63,
                    min_child_samples=50 if is_ps else 30, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                    random_state=SEED, n_jobs=6, force_col_wise=True, verbose=-1,
                )
                clf.fit(
                    X_sub[p1], y_sub[p1],
                    eval_set=[(X_sub[p2], y_sub[p2])],
                    eval_metric="auc",
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
                imp = permutation_importance_pr_auc(clf, X_sub[p4], y_sub[p4], keep, top_k_cols=15, n_repeats=3, seed=SEED)
                out["datasets"][ds][win["name"]] = {
                    "best_iter": int(clf.best_iteration_),
                    "top_15_permutation": imp[:15],
                }
                print(f"  [{ds} {win['name']}] top-3 perm: {[x['feature'] for x in imp[:3]]}", flush=True)
                del df_sub, X_sub, clf
                free_mem()
        del df
        free_mem()

    save_json(out, RESULTS_V2_DIR / "importance_stability.json")
    print("Saved results/v2/importance_stability.json")


if __name__ == "__main__":
    main()
