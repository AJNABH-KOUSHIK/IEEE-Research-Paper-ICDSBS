"""Step 06: Generate 300-DPI IEEE Publication-Ready Figures (PDF & PNG).

Figures written to figures/:
1. fig1_pr_curves.{png,pdf}: True step-function Precision-Recall curves across all 5
   models (Full features) for PaySim and IEEE-CIS, with non-overlapping shared legend
   and >= 9 pt typography.
2. fig2_ablation_comparison.{png,pdf}: Grouped bar chart of Test PR-AUC and F1 across
   the 4 LightGBM ablation stages with 95% CI error bars.
3. fig3_cost_tradeoff.{png,pdf}: Expected Business Cost (log scale for PaySim, linear
   for IEEE-CIS) and Alerts per 10,000 transactions across review costs c in {5,10,25,50}
   for calibrated LightGBM (q = 1.0), with >= 9 pt typography.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import FIGURES_DIR, OOF_DIR, RESULTS_DIR, ensure_dirs, load_json

# IEEE-style clean typography (>= 9 pt at final column size) & colorblind-safe Okabe-Ito palette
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

MODEL_STYLES = {
    "lgbm": ("LightGBM", "#0072B2", "-", 1.9),
    "xgb": ("XGBoost", "#D55E00", "--", 1.7),
    "rf": ("Random Forest", "#009E73", "-.", 1.6),
    "mlp": ("MLP", "#CC79A7", ":", 1.8),
    "logreg": ("Logistic Reg.", "#555555", (0, (3, 1, 1, 1)), 1.5),
}


def _step_downsample(recall: np.ndarray, precision: np.ndarray, max_pts: int = 2500):
    """Preserve recall endpoints and step structure while keeping vector PDF compact."""
    # precision_recall_curve returns recall decreasing from 1 -> 0; reverse to increasing 0 -> 1
    r = recall[::-1]
    p = precision[::-1]
    if len(r) <= max_pts:
        return r, p
    idx = np.unique(np.concatenate([[0], np.linspace(0, len(r) - 1, max_pts, dtype=int), [len(r) - 1]]))
    return r[idx], p[idx]


def make_fig1_pr_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45), sharey=False)
    titles = [("paysim", "(a) PaySim (Test Split)"), ("ieee_cis", "(b) IEEE-CIS (Test Split)")]

    legend_handles = {}
    for ax, (ds, title) in zip(axes, titles):
        base_rate = None
        for m in ["lgbm", "xgb", "rf", "mlp", "logreg"]:
            path = OOF_DIR / f"{ds}_full_{m}_test.parquet"
            df = pq.read_table(path, columns=["isFraud", "prob"]).to_pandas()
            y = df["isFraud"].to_numpy(dtype=np.int8)
            p = df["prob"].to_numpy(dtype=np.float64)
            if base_rate is None:
                base_rate = float(np.mean(y))
            ap = float(average_precision_score(y, p))
            prec, rec, _ = precision_recall_curve(y, p)
            rec_d, prec_d = _step_downsample(rec, prec)
            name, color, ls, lw = MODEL_STYLES[m]
            (line,) = ax.step(
                rec_d, prec_d, where="post",
                label=f"{name}", color=color, linestyle=ls, linewidth=lw,
            )
            legend_handles[name] = line
            # Annotate PR-AUC cleanly in corner box or per-panel legend?
            # Use per-panel compact legend? No, outside shared legend + clean panel text or per-panel non-overlapping legend.
            # Actually, putting PR-AUC in a dedicated per-panel upper-right/lower-left box is super clear if non-overlapping!
        h_ns = ax.axhline(base_rate, color="#888888", linestyle=":", linewidth=1.0)
        legend_handles["No-skill baseline"] = h_ns

        ax.set_title(title, pad=6)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True)

    # Place shared legend cleanly below both panels (zero overlap with curves)
    fig.legend(
        legend_handles.values(),
        legend_handles.keys(),
        loc="lower center",
        ncol=3,
        frameon=True,
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=[0.0, 0.14, 1.0, 1.0], w_pad=1.8)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig1_pr_curves.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig1_pr_curves.{png,pdf}")


def make_fig2_ablation() -> None:
    fm = load_json(RESULTS_DIR / "final_metrics.json")
    ab = fm["ablation_summary"]
    stages = ["base", "base_plus_temporal", "base_plus_behavioural", "full"]
    stage_labels = ["Base\n(A)", "Base+\nTemp.", "Base+\nBehav.", "Full\n(A+B+C)"]
    x = np.arange(len(stages))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, (ds, title) in zip(axes, [("paysim", "(a) PaySim (LightGBM)"), ("ieee_cis", "(b) IEEE-CIS (LightGBM)")]):
        pr_vals, pr_err_lo, pr_err_hi = [], [], []
        f1_vals, f1_err_lo, f1_err_hi = [], [], []
        for s in stages:
            t = ab[ds]["stages"][s]["test"]
            pr = t["pr_auc"]
            pr_lo, pr_hi = t["pr_auc_ci95"]
            f1 = t["f1"]
            f1_lo, f1_hi = t["f1_ci95"]
            pr_vals.append(pr)
            pr_err_lo.append(max(0.0, pr - pr_lo))
            pr_err_hi.append(max(0.0, pr_hi - pr))
            f1_vals.append(f1)
            f1_err_lo.append(max(0.0, f1 - f1_lo))
            f1_err_hi.append(max(0.0, f1_hi - f1))

        b1 = ax.bar(
            x - width / 2, pr_vals, width,
            yerr=[pr_err_lo, pr_err_hi], capsize=2.5, error_kw={"lw": 0.9},
            color="#0072B2", edgecolor="black", linewidth=0.5, label="PR-AUC",
        )
        b2 = ax.bar(
            x + width / 2, f1_vals, width,
            yerr=[f1_err_lo, f1_err_hi], capsize=2.5, error_kw={"lw": 0.9},
            color="#E69F00", edgecolor="black", linewidth=0.5, label="F1 (Val-Select)",
        )
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5,
                )

        ax.set_title(title, pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(stage_labels)
        ax.set_ylabel("Test Score (95% CI)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, axis="y")
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    fig.tight_layout(w_pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig2_ablation_comparison.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig2_ablation_comparison.{png,pdf}")


def make_fig3_cost_tradeoff() -> None:
    fm = load_json(RESULTS_DIR / "final_metrics.json")
    cs = [5.0, 10.0, 25.0, 50.0]
    pols = [
        ("fixed_0.5", "Fixed (τ=0.5)", "#555555", ":", "o"),
        ("f1_optimal", "F1-Optimal (Val-Select)", "#CC79A7", "-.", "s"),
        ("constant_cost_optimal", "Const. Cost-Opt.", "#E69F00", "--", "^"),
        ("amount_aware_bayes", r"Amt-Aware ($p_{\mathrm{cal}}\cdot q\cdot A > c$)", "#0072B2", "-", "D"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.15), sharex=True)
    datasets = [("paysim", "PaySim"), ("ieee_cis", "IEEE-CIS")]
    q = 1.0

    handles = []
    labels = []
    for col_idx, (ds, ds_name) in enumerate(datasets):
        p_dict = fm["datasets"][ds]["variants"]["full"]["models"]["lgbm"]["policies"]
        ax_cost = axes[0, col_idx]
        ax_alert = axes[1, col_idx]

        for p_key, label, color, ls, marker in pols:
            costs_10k = []
            alerts_10k = []
            for c in cs:
                m = p_dict[f"c={c:g}_q={q:g}"][p_key]
                costs_10k.append(m["cost_per_10k"])
                alerts_10k.append(m["alerts_per_10k"])

            (h,) = ax_cost.plot(
                cs, costs_10k, label=label, color=color, linestyle=ls,
                marker=marker, markersize=5.0, linewidth=1.8,
            )
            ax_alert.plot(
                cs, alerts_10k, label=label, color=color, linestyle=ls,
                marker=marker, markersize=5.0, linewidth=1.8,
            )
            if col_idx == 0:
                handles.append(h)
                labels.append(label)

        ax_cost.set_title(f"{ds_name} (LightGBM, q={q:g})", pad=6)
        if ds == "paysim":
            ax_cost.set_yscale("log")
            ax_cost.set_ylabel("Expected Cost / 10k ($, log)")
        else:
            ax_cost.set_ylabel("Expected Cost / 10k ($)")
        ax_cost.grid(True, which="both" if ds == "paysim" else "major")

        ax_alert.set_xlabel("Manual Review Cost c ($)")
        ax_alert.set_ylabel("Alerts / 10k Txns")
        ax_alert.set_xticks(cs)
        ax_alert.grid(True)

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=True,
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=[0.02, 0.11, 1.0, 1.0], h_pad=1.1, w_pad=2.0)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig3_cost_tradeoff.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig3_cost_tradeoff.{png,pdf}")


def main() -> None:
    ensure_dirs()
    make_fig1_pr_curves()
    make_fig2_ablation()
    make_fig3_cost_tradeoff()


if __name__ == "__main__":
    main()
