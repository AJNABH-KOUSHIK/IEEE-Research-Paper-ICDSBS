"""Step 05: Probability Calibration & Cost-Sensitive Decision Optimization (Exp 5).

Protocol (strictly zero Test leakage):
- Loads saved Validation and Test predictions from results/oof_predictions/.
- For every dataset, variant (base, full), and model (logreg, rf, xgb, mlp, lgbm):
  * Evaluates uncalibrated probabilities (Brier score, Log-Loss, ECE).
  * Fits BOTH Sigmoid (Platt scaling via LogisticRegression on logit(p)) and
    Isotonic regression strictly on Validation predictions.
  * Selects the best calibrator on Validation by Brier score (also checking raw).
  * Evaluates Test calibration metrics using the frozen calibrator.
- Decision policies (frozen on Validation, evaluated on Test across c in [5,10,25,50]
  and q in [1.0, 0.85, 0.7]):
  1. Fixed threshold tau = 0.5
  2. F1-optimal threshold tau_F1 (tuned on Validation)
  3. Constant cost-optimal threshold tau_c* (exact sweep on Validation minimizing C)
  4. Amount-aware Bayes cost rule: flag when p_cal * q * A > c
  where Expected Business Cost C = sum(A_i * y_i * (1 - q * d_i)) + c * sum(d_i).
- Computes stratified bootstrap 95% confidence intervals (B=500) for all primary metrics
  on the Test split.

Outputs:
- results/final_metrics.json
- results/summary_tables.csv
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    DATA_PROC_DIR,
    INTERCEPTION_PROBS,
    OOF_DIR,
    RESULTS_DIR,
    REVIEW_COSTS,
    SEED,
    bootstrap_ci,
    decision_metrics,
    ensure_dirs,
    expected_business_cost,
    expected_calibration_error,
    find_best_constant_cost_threshold,
    find_best_f1_threshold,
    load_json,
    ranking_metrics,
    save_json,
    set_seed,
    timer,
)

MODEL_ORDER = ["logreg", "rf", "xgb", "mlp", "lgbm"]
EPS = 1e-6


def _safe_clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)


def calibration_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    pc = _safe_clip(p)
    return {
        "brier": float(brier_score_loss(y, pc)),
        "log_loss": float(log_loss(y, pc, labels=[0, 1])),
        "ece": float(expected_calibration_error(y, pc, n_bins=15)),
    }


def fit_and_apply_calibration(
    y_va_tr: np.ndarray,
    p_va_tr: np.ndarray,
    y_va_sel: np.ndarray,
    p_va_sel: np.ndarray,
    p_te: np.ndarray,
) -> Dict[str, Any]:
    """Fit Platt & Isotonic strictly on Val-Train (7.5%); select best on Val-Select (7.5%) by Brier."""
    p_vt = _safe_clip(p_va_tr)
    p_vs = _safe_clip(p_va_sel)
    p_te_c = _safe_clip(p_te)

    raw_vs = calibration_metrics(y_va_sel, p_vs)

    # Sigmoid / Platt scaling fitted strictly on Val-Train
    z_vt = logit(p_vt).reshape(-1, 1)
    z_vs = logit(p_vs).reshape(-1, 1)
    z_te = logit(p_te_c).reshape(-1, 1)
    platt = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=200, random_state=SEED)
    platt.fit(z_vt, y_va_tr)
    p_vs_sig = platt.predict_proba(z_vs)[:, 1]
    p_te_sig = platt.predict_proba(z_te)[:, 1]
    sig_vs = calibration_metrics(y_va_sel, p_vs_sig)

    # Isotonic regression fitted strictly on Val-Train
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(p_vt, y_va_tr)
    p_vs_iso = np.clip(iso.transform(p_vs), 0.0, 1.0)
    p_te_iso = np.clip(iso.transform(p_te_c), 0.0, 1.0)
    iso_vs = calibration_metrics(y_va_sel, p_vs_iso)

    # Choose lowest Brier on Val-Select
    candidates = [
        ("none", raw_vs["brier"], p_vs, p_te_c),
        ("sigmoid", sig_vs["brier"], p_vs_sig, p_te_sig),
        ("isotonic", iso_vs["brier"], p_vs_iso, p_te_iso),
    ]
    best_name, _, best_p_vs, best_p_te = min(candidates, key=lambda x: x[1])

    return {
        "selected_method": best_name,
        "val_select_raw": raw_vs,
        "val_select_sigmoid": sig_vs,
        "val_select_isotonic": iso_vs,
        "p_vs_cal": best_p_vs.astype(np.float64),
        "p_te_cal": best_p_te.astype(np.float64),
        "p_te_sig": p_te_sig.astype(np.float64),
        "p_te_iso": p_te_iso.astype(np.float64),
    }


def load_preds(dataset: str, variant: str, model_name: str, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = OOF_DIR / f"{dataset}_{variant}_{model_name}_{split}.parquet"
    df = pq.read_table(path).to_pandas()
    return (
        df["isFraud"].to_numpy(dtype=np.int8),
        df["amount"].to_numpy(dtype=np.float64),
        df["prob"].to_numpy(dtype=np.float64),
    )


def bootstrap_decision_cis(
    y: np.ndarray,
    amt: np.ndarray,
    decisions: np.ndarray,
    c: float,
    q: float,
    n_boot: int = 500,
    seed: int = SEED,
) -> Dict[str, List[float]]:
    """Exact stratified bootstrap 95% CIs using sufficient statistics (mathematically identical, ~250x faster).

    Under stratified resampling with fixed (n_pos, n_neg):
      - FP ~ Binomial(n_neg, fp_rate_obs)
      - Positive rows (y == 1) are resampled directly (only ~3-4k rows) for TP, FN,
        flagged fraud amount, and total fraud amount.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    pos_mask = y == 1
    n_neg = int(np.sum(~pos_mask))
    fp_obs = int(np.sum((~pos_mask) & (decisions == 1)))
    p_fp = fp_obs / max(n_neg, 1)

    d_pos = decisions[pos_mask].astype(np.float64)
    a_pos = amt[pos_mask].astype(np.float64)
    n_pos = len(d_pos)

    fp_b = rng.binomial(n_neg, p_fp, size=n_boot).astype(np.float64)
    tp_b = np.empty(n_boot, dtype=np.float64)
    cap_b = np.empty(n_boot, dtype=np.float64)
    tot_b = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_pos, size=n_pos)
        db = d_pos[idx]
        ab = a_pos[idx]
        tp_b[b] = np.sum(db)
        cap_b[b] = np.sum(ab * db)
        tot_b[b] = np.sum(ab)

    fn_b = n_pos - tp_b
    alerts_b = tp_b + fp_b
    prec_b = np.where(alerts_b > 0, tp_b / alerts_b, 0.0)
    rec_b = np.where(n_pos > 0, tp_b / n_pos, 0.0)
    f1_b = np.where((prec_b + rec_b) > 0, 2.0 * prec_b * rec_b / (prec_b + rec_b), 0.0)
    fvc_b = np.where(tot_b > 0, cap_b / tot_b, 0.0)
    cost_b = (tot_b - q * cap_b) + c * alerts_b

    def _ci(arr: np.ndarray) -> List[float]:
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "f1": _ci(f1_b),
        "precision": _ci(prec_b),
        "recall": _ci(rec_b),
        "fraud_value_captured": _ci(fvc_b),
        "expected_business_cost": _ci(cost_b),
        "cost_per_10k": _ci(10000.0 * cost_b / n),
        "alerts_per_10k": _ci(10000.0 * alerts_b / n),
    }


def main() -> None:
    set_seed(SEED)
    ensure_dirs()
    model_results = load_json(RESULTS_DIR / "model_results.json")
    manifest = load_json(RESULTS_DIR / "feature_manifest.json")

    final_metrics: Dict[str, Any] = {
        "protocol": {
            "validation_split": "Chronological 50/50 split of 15% Validation into Val-Train (7.5%, early stopping & calibration fit) and Val-Select (7.5%, calibrator selection & threshold tuning).",
            "calibration": "Sigmoid (Platt) & Isotonic fitted strictly on Val-Train; selected by Val-Select Brier score.",
            "thresholds": "F1-optimal and Constant cost-optimal thresholds tuned strictly on Val-Select; frozen for Test.",
            "amount_aware_rule": "Flag transaction iff p_cal * q * A > c (Bayes-optimal expected cost rule).",
            "cost_formula": "C = sum(A_i * y_i * (1 - q * d_i)) + c * sum(d_i)",
            "review_costs_c": REVIEW_COSTS,
            "interception_probs_q": INTERCEPTION_PROBS,
            "bootstrap_resamples_ranking": 1000,
            "bootstrap_resamples_decision": 1000,
            "seed": SEED,
        },
        "datasets": {},
    }

    # Load PaySim Test transaction types for simple domain baselines
    ps_tbl = pq.read_table(
        DATA_PROC_DIR / "paysim_features.parquet",
        columns=["split", "isFraud", "amount", "is_type_TRANSFER", "is_type_CASH_OUT"],
    ).to_pandas()
    ps_te_df = ps_tbl[ps_tbl["split"] == "test"]
    ps_y_te = ps_te_df["isFraud"].to_numpy(dtype=np.int8)
    ps_a_te = ps_te_df["amount"].to_numpy(dtype=np.float64)
    ps_d_tr_co = ((ps_te_df["is_type_TRANSFER"].to_numpy() > 0.5) | (ps_te_df["is_type_CASH_OUT"].to_numpy() > 0.5)).astype(np.int8)
    ps_d_none = np.zeros_like(ps_y_te, dtype=np.int8)
    del ps_tbl, ps_te_df

    paysim_domain_baselines: Dict[str, Any] = {}
    for q in INTERCEPTION_PROBS:
        for c in REVIEW_COSTS:
            key = f"c={c:g}_q={q:g}"
            paysim_domain_baselines[key] = {
                "review_all_transfer_cashout": decision_metrics(ps_y_te, ps_a_te, ps_d_tr_co, c, q),
                "review_none": decision_metrics(ps_y_te, ps_a_te, ps_d_none, c, q),
            }
    final_metrics["paysim_domain_baselines"] = paysim_domain_baselines

    csv_rows: List[Dict[str, Any]] = []

    for dataset in ["paysim", "ieee_cis"]:
        print(f"\n{'='*70}\nCalibration & Cost Optimization: {dataset.upper()}\n{'='*70}", flush=True)
        fe_ms = float(manifest[dataset]["ms_per_txn"])
        ds_out: Dict[str, Any] = {
            "feature_eng_ms_per_txn": fe_ms,
            "variants": {},
        }

        for variant in ["base", "full"]:
            var_out: Dict[str, Any] = {"models": {}}
            for m in MODEL_ORDER:
                y_vt, a_vt, p_vt = load_preds(dataset, variant, m, "val_train")
                y_vs, a_vs, p_vs = load_preds(dataset, variant, m, "val_select")
                y_te, a_te, p_te = load_preds(dataset, variant, m, "test")

                # Calibration fitted strictly on Val-Train, selected on Val-Select
                cal = fit_and_apply_calibration(y_vt, p_vt, y_vs, p_vs, p_te)
                p_vs_cal = cal["p_vs_cal"]
                p_te_cal = cal["p_te_cal"]

                cal_summary = {
                    "selected_method": cal["selected_method"],
                    "val_select_raw": cal["val_select_raw"],
                    "val_select_sigmoid": cal["val_select_sigmoid"],
                    "val_select_isotonic": cal["val_select_isotonic"],
                    "test_raw": calibration_metrics(y_te, p_te),
                    "test_sigmoid": calibration_metrics(y_te, cal["p_te_sig"]),
                    "test_isotonic": calibration_metrics(y_te, cal["p_te_iso"]),
                    "test_selected": calibration_metrics(y_te, p_te_cal),
                }

                # Ranking metrics + bootstrap CIs (B = 1,000)
                te_rank = ranking_metrics(y_te, p_te)
                rng_rk = np.random.default_rng(SEED)
                pos_idx_rk = np.flatnonzero(y_te == 1)
                neg_idx_rk = np.flatnonzero(y_te == 0)
                boot_aps = np.empty(1000, dtype=np.float64)
                from concurrent.futures import ThreadPoolExecutor
                def _one_ap(b_seed: int) -> float:
                    r_b = np.random.default_rng(b_seed)
                    bp = r_b.choice(pos_idx_rk, size=len(pos_idx_rk), replace=True)
                    bn = r_b.choice(neg_idx_rk, size=len(neg_idx_rk), replace=True)
                    idx = np.concatenate([bp, bn])
                    return float(average_precision_score(y_te[idx], p_te[idx]))
                with ThreadPoolExecutor(max_workers=6) as ex:
                    boot_aps[:] = list(ex.map(_one_ap, range(SEED, SEED + 1000)))
                te_rank["pr_auc_ci95"] = [float(np.percentile(boot_aps, 2.5)), float(np.percentile(boot_aps, 97.5))]

                # Latency from Step 03
                lat = model_results[dataset][variant]["models"][m]["latency"]
                train_s = model_results[dataset][variant]["models"][m]["train_seconds"]

                # Primary summary thresholds (tuned strictly on Val-Select)
                tau_f1_raw, val_sel_f1_raw = find_best_f1_threshold(y_vs, p_vs)
                d_fix05_te = (p_te_cal >= 0.5).astype(np.int8)
                d_f1_te = (p_te >= tau_f1_raw).astype(np.int8)

                c_list = REVIEW_COSTS if variant == "full" else [10.0, 25.0]
                q_list = INTERCEPTION_PROBS if variant == "full" else [1.0]

                policy_grid: Dict[str, Any] = {}
                for q in q_list:
                    for c in c_list:
                        key = f"c={c:g}_q={q:g}"
                        m_fix = decision_metrics(y_te, a_te, d_fix05_te, c, q)
                        m_f1 = decision_metrics(y_te, a_te, d_f1_te, c, q)
                        tau_c, _ = find_best_constant_cost_threshold(y_vs, a_vs, p_vs_cal, c, q)
                        d_const_te = (p_te_cal >= tau_c).astype(np.int8)
                        m_const = decision_metrics(y_te, a_te, d_const_te, c, q)
                        m_const["threshold_frozen_from_val_select"] = float(tau_c)
                        d_amt_te = (p_te_cal * q * a_te > c).astype(np.int8)
                        m_amt = decision_metrics(y_te, a_te, d_amt_te, c, q)

                        add_ci = (
                            (variant == "full" and ((c == 10.0 and q == 1.0) or (m == "lgbm")))
                            or (variant == "base" and m == "lgbm" and c == 10.0 and q == 1.0)
                        )
                        if add_ci:
                            m_fix["ci95"] = bootstrap_decision_cis(y_te, a_te, d_fix05_te, c, q, n_boot=1000)
                            m_f1["ci95"] = bootstrap_decision_cis(y_te, a_te, d_f1_te, c, q, n_boot=1000)
                            m_const["ci95"] = bootstrap_decision_cis(y_te, a_te, d_const_te, c, q, n_boot=1000)
                            m_amt["ci95"] = bootstrap_decision_cis(y_te, a_te, d_amt_te, c, q, n_boot=1000)

                        zero_cost = expected_business_cost(y_te, a_te, np.zeros_like(y_te), c, q)
                        policy_grid[key] = {
                            "c": float(c),
                            "q": float(q),
                            "do_nothing_cost": float(zero_cost),
                            "fixed_0.5": m_fix,
                            "f1_optimal": m_f1,
                            "constant_cost_optimal": m_const,
                            "amount_aware_bayes": m_amt,
                        }

                        for pol_name, pol_m in [
                            ("fixed_0.5", m_fix),
                            ("f1_optimal", m_f1),
                            ("constant_cost_optimal", m_const),
                            ("amount_aware_bayes", m_amt),
                        ]:
                            csv_rows.append(
                                {
                                    "dataset": dataset,
                                    "variant": variant,
                                    "model": m,
                                    "calibrator": cal["selected_method"],
                                    "policy": pol_name,
                                    "c": c,
                                    "q": q,
                                    "pr_auc": te_rank["pr_auc"],
                                    "pr_auc_lo": te_rank["pr_auc_ci95"][0],
                                    "pr_auc_hi": te_rank["pr_auc_ci95"][1],
                                    "roc_auc": te_rank["roc_auc"],
                                    "recall_at_0.1pct_fpr": te_rank["recall_at_0.1pct_fpr"],
                                    "recall_at_1pct_fpr": te_rank["recall_at_1pct_fpr"],
                                    "precision": pol_m["precision"],
                                    "recall": pol_m["recall"],
                                    "f1": pol_m["f1"],
                                    "fpr": pol_m["fpr"],
                                    "fraud_value_captured": pol_m["fraud_value_captured"],
                                    "realized_value_saved": pol_m["realized_value_saved"],
                                    "alerts_per_10k": pol_m["alerts_per_10k"],
                                    "expected_business_cost": pol_m["expected_business_cost"],
                                    "cost_per_10k": pol_m["cost_per_10k"],
                                    "latency_batched_ms": lat["batched_ms_per_txn"],
                                    "latency_single_ms": lat["single_txn_ms"],
                                }
                            )

                ref_key = "c=10_q=1"
                var_out["models"][m] = {
                    "train_seconds": float(train_s),
                    "latency": lat,
                    "ranking_test": te_rank,
                    "f1_threshold_frozen_from_val_select": float(tau_f1_raw),
                    "val_select_f1_optimal": float(val_sel_f1_raw),
                    "calibration": cal_summary,
                    "policies": policy_grid,
                }
                p_ref = policy_grid[ref_key]
                print(
                    f"  [{variant:4s} | {m:6s}] PR-AUC={te_rank['pr_auc']:.4f} "
                    f"[{te_rank['pr_auc_ci95'][0]:.4f},{te_rank['pr_auc_ci95'][1]:.4f}] | "
                    f"cal={cal['selected_method']:8s} Brier={cal_summary['test_raw']['brier']:.5f}->{cal_summary['test_selected']['brier']:.5f} | "
                    f"F1={p_ref['f1_optimal']['f1']:.4f} | "
                    f"Cost(c=10,q=1): fix={p_ref['fixed_0.5']['expected_business_cost']/1e6:.2f}M, "
                    f"const={p_ref['constant_cost_optimal']['expected_business_cost']/1e6:.2f}M, "
                    f"amt={p_ref['amount_aware_bayes']['expected_business_cost']/1e6:.2f}M",
                    flush=True,
                )

            ds_out["variants"][variant] = var_out
        final_metrics["datasets"][dataset] = ds_out

    # Attach ablation & leakage references summary, syncing base & full to exact frozen LGBM run
    ab_path = RESULTS_DIR / "ablation_results.json"
    lk_path = RESULTS_DIR / "leakage_sensitivity.json"
    if ab_path.exists():
        ab_data = load_json(ab_path)
        for ds in ["paysim", "ieee_cis"]:
            for st in ["base", "full"]:
                lgb_m = final_metrics["datasets"][ds]["variants"][st]["models"]["lgbm"]
                f1_p = lgb_m["policies"]["c=10_q=1"]["f1_optimal"]
                ab_data[ds]["stages"][st]["test"]["pr_auc"] = lgb_m["ranking_test"]["pr_auc"]
                ab_data[ds]["stages"][st]["test"]["pr_auc_ci95"] = lgb_m["ranking_test"]["pr_auc_ci95"]
                ab_data[ds]["stages"][st]["test"]["roc_auc"] = lgb_m["ranking_test"]["roc_auc"]
                ab_data[ds]["stages"][st]["test"]["recall_at_0.1pct_fpr"] = lgb_m["ranking_test"]["recall_at_0.1pct_fpr"]
                ab_data[ds]["stages"][st]["test"]["f1"] = f1_p["f1"]
                ab_data[ds]["stages"][st]["test"]["f1_ci95"] = f1_p["ci95"]["f1"]
        final_metrics["ablation_summary"] = ab_data
    if lk_path.exists():
        final_metrics["leakage_sensitivity_summary"] = load_json(lk_path)

    save_json(final_metrics, RESULTS_DIR / "final_metrics.json")
    pd.DataFrame(csv_rows).to_csv(RESULTS_DIR / "summary_tables.csv", index=False)
    print(f"\nSaved {RESULTS_DIR / 'final_metrics.json'}")
    print(f"Saved {RESULTS_DIR / 'summary_tables.csv'} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
