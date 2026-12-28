"""V2 Step 05: Generate V2 Publication-Ready Figures (300 DPI PDF & PNG) in figures/v2/.

Generates:
1. fig_v2_architecture.{png,pdf}: Complete 6-partition rolling-origin & capacity-K system diagram.
2. fig_v2_rolling_delay.{png,pdf}: P6 Test PR-AUC across rolling windows (W1, W2, W3) and
   label delays (0d-7d PaySim; 0d-30d IEEE-CIS) for LightGBM & MLP.
3. fig_v2_capacity.{png,pdf}: Capacity-constrained Net Value / 10k & Fraud Value Captured (%)
   across daily review capacities K in {50, 100, 250, 500} on W2_0d (Cap-EV vs Matched Prob vs Matched Amt).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_utils import CAPACITY_GRID, FIGURES_V2_DIR, RESULTS_V2_DIR, ensure_v2_dirs, load_json

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.35,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def make_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#F4F7FB", ec="#1F4E79"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.1,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=8.0, color="#333333")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))

    # Top row: Data -> Rolling & Delay -> Past-Only Features
    box(0.2, 4.9, 2.7, 1.0, "1. Raw Streams", "PaySim (6.36M) & IEEE-CIS (590k)", fc="#EEF5FC", ec="#0072B2")
    box(3.55, 4.9, 2.9, 1.0, "2. Rolling Cutoff & Delay", "W1-W3, T_lab = T_cut - Δ", fc="#EEF5FC", ec="#0072B2")
    box(7.1, 4.9, 2.7, 1.0, "3. Past-Only Features", "Groups A+B+C+D (1 PRECEDING)", fc="#EEF5FC", ec="#0072B2")
    arrow(2.98, 5.4, 3.47, 5.4)
    arrow(6.53, 5.4, 7.02, 5.4)

    # Middle band: 6-Partition Chronological Split
    box(0.2, 3.2, 9.6, 1.15, "4. Disjoint 6-Partition Chronological Isolation (≤ T_lab, Gap Δ, > T_cut)",
        "P1 Train (65%) | P2 Early-Stop (10%) | P3 Cal-Fit (10%) | P4 Cal-Sel (7.5%) | P5 Pol/K-Sel (7.5%) | Gap Δ | P6 Test",
        fc="#FFF8EC", ec="#D55E00")
    arrow(8.45, 4.82, 8.45, 4.43)

    # Lower row: Models -> Calibration -> Capacity Policy -> Block Bootstrap
    box(0.2, 1.6, 2.2, 1.05, "5. 5 Models (P1/P2)", "LR, RF, XGB, MLP, LGBM", fc="#F2F9F5", ec="#009E73")
    box(2.75, 1.6, 2.25, 1.05, "6. Calibration (P3/P4)", "Platt / Isotonic (Brier)", fc="#F2F9F5", ec="#009E73")
    box(5.35, 1.6, 2.25, 1.05, "7. Capacity-K (P5)", "S_i = p_cal·q·A_i - c > 0", fc="#F2F9F5", ec="#009E73")
    box(7.95, 1.6, 1.85, 1.05, "8. Eval (P6)", "Block Boot. (B=1k)", fc="#F9F2F7", ec="#CC79A7")
    arrow(1.3, 3.12, 1.3, 2.73)
    arrow(2.48, 2.12, 2.67, 2.12)
    arrow(5.08, 2.12, 5.27, 2.12)
    arrow(7.68, 2.12, 7.87, 2.12)

    # Bottom bar: Audit & Verification
    box(0.2, 0.2, 9.6, 0.9, "Automated Verification & Statistical Controls",
        "Cross-Entity & Future-Mutation Tests | 5-Seed Variance (W2) | Matched-Budget Prob-Only & Amt-Only Baselines",
        fc="#F3F3F3", ec="#555555")
    arrow(8.87, 1.52, 8.87, 1.18)

    fig.tight_layout(pad=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_V2_DIR / f"fig_v2_architecture.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig_v2_architecture.{png,pdf}")


def make_rolling_delay_figure() -> None:
    fm = load_json(RESULTS_V2_DIR / "final_metrics_v2.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=False)

    configs = [
        ("paysim", "PaySim (Rolling P6 PR-AUC)", ["0d", "1d", "3d", "7d"]),
        ("ieee_cis", "IEEE-CIS (Rolling P6 PR-AUC)", ["0d", "1d", "7d", "30d"]),
    ]
    styles = {
        ("W1", "lgbm"): ("#0072B2", "-", "o"),
        ("W2", "lgbm"): ("#0072B2", "--", "s"),
        ("W3", "lgbm"): ("#0072B2", ":", "^"),
        ("W1", "mlp"): ("#CC79A7", "-", "o"),
        ("W2", "mlp"): ("#CC79A7", "--", "s"),
        ("W3", "mlp"): ("#CC79A7", ":", "^"),
    }

    handles, labels = [], []
    for ax_idx, (ax, (ds, title, delays)) in enumerate(zip(axes, configs)):
        x = np.arange(len(delays))
        for mod, mlabel in [("lgbm", "LGBM"), ("mlp", "MLP")]:
            for w in ["W1", "W2", "W3"]:
                vals = [fm["datasets"][ds][f"{w}_{d}"][mod]["ranking_p6"]["pr_auc"] for d in delays]
                c, ls, mk = styles[(w, mod)]
                (h,) = ax.plot(x, vals, color=c, linestyle=ls, marker=mk, markersize=4.8, linewidth=1.6, label=f"{mlabel} {w}")
                if ax_idx == 0:
                    handles.append(h)
                    labels.append(f"{mlabel} {w}")
        ax.set_title(title, pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(delays)
        ax.set_xlabel("Simulated Label Delay (Δ)")
        ax.set_ylabel("P6 Test PR-AUC")
        ax.set_ylim(0.0, 0.70)
        ax.grid(True)

    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, edgecolor="#CCCCCC", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0.0, 0.14, 1.0, 1.0], w_pad=1.8)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_V2_DIR / f"fig_v2_rolling_delay.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig_v2_rolling_delay.{png,pdf}")


def make_capacity_figure() -> None:
    fm = load_json(RESULTS_V2_DIR / "final_metrics_v2.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), sharex=True)
    x = np.arange(len(CAPACITY_GRID))
    pols = [
        ("cap_ev", r"Cap-EV ($S_i = p_{\mathrm{cal}}\cdot q\cdot A_i - c > 0$)", "#0072B2", "-", "D"),
        ("cap_prob_matched", "Matched-Budget Prob-Only", "#D55E00", "--", "o"),
        ("cap_amt_matched", "Matched-Budget Amt-Only", "#009E73", "-.", "^"),
    ]

    handles, labels = [], []
    for col_idx, (ds, ds_name) in enumerate([("paysim", "PaySim (W2, 0d)"), ("ieee_cis", "IEEE-CIS (W2, 0d)")]):
        blk = fm["datasets"][ds]["W2_0d"]["lgbm"]["p6_by_k"]
        ax_nv = axes[0, col_idx]
        ax_fv = axes[1, col_idx]
        for pkey, plab, col, ls, mk in pols:
            nv = [blk[str(k)][pkey]["net_value_per_10k"] for k in CAPACITY_GRID]
            fv = [blk[str(k)][pkey]["fraud_value_captured"] * 100.0 for k in CAPACITY_GRID]
            (h,) = ax_nv.plot(x, nv, color=col, linestyle=ls, marker=mk, markersize=5.0, linewidth=1.7, label=plab)
            ax_fv.plot(x, fv, color=col, linestyle=ls, marker=mk, markersize=5.0, linewidth=1.7)
            if col_idx == 0:
                handles.append(h)
                labels.append(plab)

        ax_nv.set_title(ds_name, pad=6)
        ax_nv.set_ylabel("Net Value / 10k ($)")
        ax_nv.grid(True)
        ax_fv.set_ylabel("Fraud Value Captured (%)")
        ax_fv.set_xlabel("Daily Capacity Cap K (alerts/day)")
        ax_fv.set_xticks(x)
        ax_fv.set_xticklabels([str(k) for k in CAPACITY_GRID])
        ax_fv.grid(True)

    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, edgecolor="#CCCCCC", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0.01, 0.11, 1.0, 1.0], h_pad=1.0, w_pad=2.0)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_V2_DIR / f"fig_v2_capacity.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig_v2_capacity.{png,pdf}")


def main() -> None:
    ensure_v2_dirs()
    make_architecture_diagram()
    make_rolling_delay_figure()
    make_capacity_figure()


if __name__ == "__main__":
    main()
