"""V2 Step 03: Strict 6-Partition Calibration, Capacity-K Policies, and Temporal Block Bootstrap.

Protocol (zero P6 Test leakage):
- Fits Platt sigmoid & Isotonic regression strictly on P3.
- Selects best calibrator strictly by P4 Brier score.
- Selects optimal daily capacity K* (among {50, 100, 250, 500}) strictly on P5 Net Value.
- Evaluates frozen calibrator & policies on P6 (Test):
  * Capacity-Constrained EV: S_i = p_cal,i * q * A_i - c > 0, up to K per day.
  * Matched-Budget Probability-Only: top n_d by p_cal,i per day (exact same daily budget n_d as Cap-EV).
  * Matched-Budget Amount-Only: top n_d by A_i per day (exact same daily budget n_d as Cap-EV).
  * Unconstrained Bayes: all S_i > 0.
- Computes Temporal Daily Block Bootstrap (B = 1,000) 95% CIs and paired Net Value differences
  (Cap-EV vs. Matched-Budget Prob-Only).
- Aggregates 5-seed mean +/- std on W2_0d.

Saves: results/v2/final_metrics_v2.json and results/v2/summary_tables_v2.csv
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_utils import (
    CAPACITY_GRID,
    IEEE_DELAYS,
    IEEE_WINDOWS,
    OOF_V2_DIR,
    PAYSIM_DELAYS,
    PAYSIM_WINDOWS,
    RESULTS_V2_DIR,
    SEED,
    SEEDS_MULTI,
    apply_daily_capacity_policy,
    calibration_metrics,
    daily_block_bootstrap_ci,
    ensure_v2_dirs,
    evaluate_decisions,
    load_json,
    ranking_metrics,
    save_json,
    set_seed,
)

EPS = 1e-6


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)


def load_oof(ds: str, win: str, delay: str, mod: str, seed: int, part: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = OOF_V2_DIR / f"{ds}_{win}_{delay}_{mod}_s{seed}_{part}.parquet"
    df = pq.read_table(p).to_pandas()
    return (
        df["ts"].to_numpy(dtype=np.int64),
        df["isFraud"].to_numpy(dtype=np.int8),
        df["amount"].to_numpy(dtype=np.float64),
        df["prob"].to_numpy(dtype=np.float64),
    )


def fit_p3_select_p4_calibration(
    y3: np.ndarray, p3: np.ndarray,
    y4: np.ndarray, p4: np.ndarray,
    p5: np.ndarray, p6: np.ndarray,
) -> Dict[str, Any]:
    p3c, p4c, p5c, p6c = _clip(p3), _clip(p4), _clip(p5), _clip(p6)
    raw_p4 = calibration_metrics(y4, p4c)

    # Sigmoid / Platt fitted on P3 only
    platt = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=200, random_state=SEED)
    platt.fit(logit(p3c).reshape(-1, 1), y3)
    p4_sig = platt.predict_proba(logit(p4c).reshape(-1, 1))[:, 1]
    p5_sig = platt.predict_proba(logit(p5c).reshape(-1, 1))[:, 1]
    p6_sig = platt.predict_proba(logit(p6c).reshape(-1, 1))[:, 1]
    sig_p4 = calibration_metrics(y4, p4_sig)

    # Isotonic fitted on P3 only
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(p3c, y3)
    p4_iso = np.clip(iso.transform(p4c), 0.0, 1.0)
    p5_iso = np.clip(iso.transform(p5c), 0.0, 1.0)
    p6_iso = np.clip(iso.transform(p6c), 0.0, 1.0)
    iso_p4 = calibration_metrics(y4, p4_iso)

    cands = [
        ("none", raw_p4["brier"], p5c, p6c),
        ("sigmoid", sig_p4["brier"], p5_sig, p6_sig),
        ("isotonic", iso_p4["brier"], p5_iso, p6_iso),
    ]
    best_name, _, p5_cal, p6_cal = min(cands, key=lambda x: x[1])
    return {
        "selected_method": best_name,
        "p4_raw": raw_p4,
        "p4_sigmoid": sig_p4,
        "p4_isotonic": iso_p4,
        "p5_cal": p5_cal,
        "p6_cal": p6_cal,
    }


def apply_matched_daily_budget(days: np.ndarray, scores: np.ndarray, d_ref: np.ndarray) -> np.ndarray:
    """Select top n_d items per day by `scores`, where n_d is the exact count flagged by `d_ref` on day d."""
    d_out = np.zeros(len(scores), dtype=np.int8)
    for d in np.unique(days):
        idx = np.flatnonzero(days == d)
        n_d = int(np.sum(d_ref[idx] == 1))
        if n_d <= 0:
            continue
        if n_d >= idx.size:
            d_out[idx] = 1
        else:
            part = np.argpartition(-scores[idx], n_d - 1)[:n_d]
            d_out[idx[part]] = 1
    return d_out


def eval_capacity_suite(
    ds: str,
    win: str,
    delay: str,
    mod: str,
    seed: int,
    c: float = 10.0,
    q: float = 1.0,
    run_bootstrap: bool = True,
) -> Dict[str, Any]:
    day_div = 24 if ds == "paysim" else 86400
    ts3, y3, a3, p3 = load_oof(ds, win, delay, mod, seed, "P3")
    ts4, y4, a4, p4 = load_oof(ds, win, delay, mod, seed, "P4")
    ts5, y5, a5, p5 = load_oof(ds, win, delay, mod, seed, "P5")
    ts6, y6, a6, p6 = load_oof(ds, win, delay, mod, seed, "P6")

    cal = fit_p3_select_p4_calibration(y3, p3, y4, p4, p5, p6)
    p5_cal, p6_cal = cal["p5_cal"], cal["p6_cal"]

    days5 = ts5 // day_div
    days6 = ts6 // day_div
    s5 = p5_cal * q * a5 - c
    s6 = p6_cal * q * a6 - c

    # Select K* on P5 (strictly no P6 access)
    p5_by_k = {}
    best_k = CAPACITY_GRID[0]
    best_p5_nv = -float("inf")
    for k in CAPACITY_GRID:
        d5_ev = apply_daily_capacity_policy(days5, s5, k, positive_only_scores=s5)
        m5 = evaluate_decisions(y5, a5, d5_ev, days5, c, q)
        p5_by_k[str(k)] = m5
        if m5["net_value"] > best_p5_nv:
            best_p5_nv = m5["net_value"]
            best_k = k

    # Evaluate on P6 across fixed K grid + P5-selected K* + unconstrained
    p6_by_k = {}
    pr_auc_boot_done = False
    for k in CAPACITY_GRID:
        d6_ev = apply_daily_capacity_policy(days6, s6, k, positive_only_scores=s6)
        d6_prob = apply_matched_daily_budget(days6, p6_cal, d6_ev)
        d6_amt = apply_matched_daily_budget(days6, a6, d6_ev)
        res_k = {
            "cap_ev": evaluate_decisions(y6, a6, d6_ev, days6, c, q),
            "cap_prob_matched": evaluate_decisions(y6, a6, d6_prob, days6, c, q),
            "cap_amt_matched": evaluate_decisions(y6, a6, d6_amt, days6, c, q),
        }
        if run_bootstrap and (k == best_k or k == 100):
            res_k["block_bootstrap_ev_vs_prob"] = daily_block_bootstrap_ci(
                days6, y6, a6, p6, d6_ev, d6_prob, c, q, n_boot=1000, seed=SEED,
                compute_pr_auc=(not pr_auc_boot_done),
            )
            pr_auc_boot_done = True
        p6_by_k[str(k)] = res_k

    d6_unc = (s6 > 0.0).astype(np.int8)
    p6_unc = evaluate_decisions(y6, a6, d6_unc, days6, c, q)

    return {
        "ranking_p6": ranking_metrics(y6, p6),
        "calibration": {
            "selected_method": cal["selected_method"],
            "p4_raw": cal["p4_raw"],
            "p4_sigmoid": cal["p4_sigmoid"],
            "p4_isotonic": cal["p4_isotonic"],
            "p6_raw": calibration_metrics(y6, p6),
            "p6_calibrated": calibration_metrics(y6, p6_cal),
        },
        "p5_selected_k_star": int(best_k),
        "p5_by_k": p5_by_k,
        "p6_by_k": p6_by_k,
        "p6_unconstrained_ev": p6_unc,
    }


def main() -> None:
    ensure_v2_dirs()
    set_seed(SEED)
    rolling = load_json(RESULTS_V2_DIR / "rolling_results.json")

    final_v2: Dict[str, Any] = {
        "protocol": {
            "partitions": "P1 (Train 65%), P2 (Early-Stop 10%), P3 (Cal-Fit 10%), P4 (Cal-Select 7.5%), P5 (Policy/K-Select 7.5%), P6 (Future Test)",
            "capacity_grid_per_day": CAPACITY_GRID,
            "bootstrap": "Daily temporal block bootstrap (B = 1,000), paired Cap-EV vs Matched-Budget Prob-Only",
            "c": 10.0,
            "q": 1.0,
        },
        "datasets": {},
        "multi_seed_summary_w2_0d": {},
    }
    csv_rows: List[Dict[str, Any]] = []

    configs = [
        ("paysim", PAYSIM_WINDOWS, PAYSIM_DELAYS),
        ("ieee_cis", IEEE_WINDOWS, IEEE_DELAYS),
    ]

    for ds, windows, delays in configs:
        print(f"\n{'='*70}\nV2 Calibration & Capacity-K Optimization: {ds.upper()}\n{'='*70}", flush=True)
        final_v2["datasets"][ds] = {}
        for win in windows:
            for delay in delays:
                ck = f"{win['name']}_{delay['name']}"
                models_avail = list(rolling["datasets"][ds][ck]["models"].keys())
                final_v2["datasets"][ds][ck] = {}
                for mod in models_avail:
                    # Run full block bootstrap on 0d across W1-W3 and on all delays for LGBM/MLP
                    do_boot = (mod in ("lgbm", "mlp")) or (delay["name"] == "0d")
                    res = eval_capacity_suite(ds, win["name"], delay["name"], mod, SEED, c=10.0, q=1.0, run_bootstrap=do_boot)
                    final_v2["datasets"][ds][ck][mod] = res
                    k_star = str(res["p5_selected_k_star"])
                    ev_star = res["p6_by_k"][k_star]["cap_ev"]
                    pr_star = res["p6_by_k"][k_star]["cap_prob_matched"]
                    am_star = res["p6_by_k"][k_star]["cap_amt_matched"]
                    print(
                        f"  [{ck:6s} | {mod:6s}] PR-AUC={res['ranking_p6']['pr_auc']:.4f} | "
                        f"cal={res['calibration']['selected_method']:8s} ECE={res['calibration']['p6_raw']['ece']:.4f}->{res['calibration']['p6_calibrated']['ece']:.4f} | "
                        f"K*={k_star:3s}: NV/10k EV={ev_star['net_value_per_10k']:,.1f}, Prob={pr_star['net_value_per_10k']:,.1f}, Amt={am_star['net_value_per_10k']:,.1f}",
                        flush=True,
                    )
                    for k_str, k_blk in res["p6_by_k"].items():
                        for pol_name in ["cap_ev", "cap_prob_matched", "cap_amt_matched"]:
                            pm = k_blk[pol_name]
                            csv_rows.append(
                                {
                                    "dataset": ds,
                                    "window": win["name"],
                                    "delay": delay["name"],
                                    "model": mod,
                                    "k_cap": int(k_str),
                                    "is_k_star": int(k_str) == res["p5_selected_k_star"],
                                    "policy": pol_name,
                                    "pr_auc": res["ranking_p6"]["pr_auc"],
                                    "calibrator": res["calibration"]["selected_method"],
                                    "p6_brier": res["calibration"]["p6_calibrated"]["brier"],
                                    "p6_ece": res["calibration"]["p6_calibrated"]["ece"],
                                    **pm,
                                }
                            )

        # Multi-seed summary on W2_0d
        ms_out: Dict[str, Any] = {}
        for mod in ["lgbm", "xgb", "rf", "mlp"]:
            seed_recs = []
            for s in SEEDS_MULTI:
                r_s = eval_capacity_suite(ds, "W2", "0d", mod, s, c=10.0, q=1.0, run_bootstrap=False)
                k100 = r_s["p6_by_k"]["100"]["cap_ev"]
                seed_recs.append(
                    {
                        "seed": s,
                        "pr_auc": r_s["ranking_p6"]["pr_auc"],
                        "p6_brier": r_s["calibration"]["p6_calibrated"]["brier"],
                        "p6_ece": r_s["calibration"]["p6_calibrated"]["ece"],
                        "k100_fvc": k100["fraud_value_captured"],
                        "k100_nv10k": k100["net_value_per_10k"],
                    }
                )
            ms_out[mod] = {
                "per_seed": seed_recs,
                "pr_auc_mean": float(np.mean([x["pr_auc"] for x in seed_recs])),
                "pr_auc_std": float(np.std([x["pr_auc"] for x in seed_recs], ddof=1)),
                "brier_mean": float(np.mean([x["p6_brier"] for x in seed_recs])),
                "brier_std": float(np.std([x["p6_brier"] for x in seed_recs], ddof=1)),
                "k100_nv10k_mean": float(np.mean([x["k100_nv10k"] for x in seed_recs])),
                "k100_nv10k_std": float(np.std([x["k100_nv10k"] for x in seed_recs], ddof=1)),
            }
            print(
                f"  [MULTI-SEED {ds.upper()} W2_0d {mod:4s}] PR-AUC = {ms_out[mod]['pr_auc_mean']:.4f} +/- {ms_out[mod]['pr_auc_std']:.4f} | "
                f"K=100 NV/10k = {ms_out[mod]['k100_nv10k_mean']:,.1f} +/- {ms_out[mod]['k100_nv10k_std']:,.1f}",
                flush=True,
            )
        final_v2["multi_seed_summary_w2_0d"][ds] = ms_out

    save_json(final_v2, RESULTS_V2_DIR / "final_metrics_v2.json")
    pd.DataFrame(csv_rows).to_csv(RESULTS_V2_DIR / "summary_tables_v2.csv", index=False)
    print(f"\nSaved results/v2/final_metrics_v2.json and summary_tables_v2.csv ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
