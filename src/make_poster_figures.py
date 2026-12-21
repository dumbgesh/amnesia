from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def fig1_feedback_loop():
    fig, ax = plt.subplots(figsize=(6.9, 5.2), dpi=300)
    ax.set_xlim(-0.4, 10.3)
    ax.set_ylim(-0.3, 8.0)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#1f2937"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.22", fc=fc, ec=ec, lw=2
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=11, fontweight="bold", color="#111827"
        )

    box(3.1, 6.4, 4.0, 1.0, "Applicant Cohort\n(Features X1–X23)", "#e0f2fe")
    box(3.1, 4.3, 4.0, 1.0, "Credit-Risk Model\n(Scores Risk p)", "#ede9fe")
    box(0.8, 2.1, 3.6, 1.15, "Approved (60%)\nOutcome Y Observed", "#dcfce7", "#15803d")
    box(5.7, 2.1, 3.6, 1.15, "Rejected (40%)\nOutcome Y Hidden", "#fee2e2", "#b91c1c")
    box(0.8, 0.25, 3.6, 0.9, "Retrain Model\n(Biased Sample)", "#fef9c3", "#a16207")
    box(5.7, 0.25, 3.6, 0.9, "Blind Spot Grows\n(Unless Audited / IPW)", "#ffedd5", "#c2410c")

    arrow = dict(arrowstyle="-|>", lw=2, color="#374151", mutation_scale=16)
    ax.annotate("", xy=(5.1, 5.55), xytext=(5.1, 6.15), arrowprops=arrow)
    ax.annotate("", xy=(2.6, 3.5), xytext=(4.2, 4.05), arrowprops=arrow)
    ax.annotate("", xy=(7.5, 3.5), xytext=(6.0, 4.05), arrowprops=arrow)
    ax.annotate("", xy=(2.6, 1.4), xytext=(2.6, 1.85), arrowprops=arrow)
    ax.annotate("", xy=(7.5, 1.4), xytext=(7.5, 1.85), arrowprops=arrow)
    ax.plot([0.55, 0.0, 0.0, 2.75], [0.7, 0.7, 4.8, 4.8], color="#a16207", lw=2.2)
    ax.annotate(
        "", xy=(2.85, 4.8), xytext=(2.55, 4.8),
        arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#a16207", mutation_scale=16),
    )

    ax.set_title("Selective-Feedback Loop in Credit Decisions", pad=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_feedback_loop.png", dpi=300)
    plt.close(fig)


def fig2_illusion_of_stability(paper_df):
    lr = paper_df[paper_df["model"] == "LogisticRegression"]
    mean_df = lr.groupby(["condition", "cycle"]).mean(numeric_only=True).reset_index()

    sel = mean_df[mean_df["condition"] == "selective_60"]
    full = mean_df[mean_df["condition"] == "full"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=300)

    # Left: What the bank sees (approved-only metrics)
    ax1.plot(sel["cycle"], sel["obs_auc"], marker="o", lw=2.5, color="#16a34a", label="Observed-only ROC-AUC (Approved 60%)")
    ax1.plot(sel["cycle"], sel["obs_brier"], marker="s", lw=2.5, color="#0284c7", label="Observed-only Brier Error (lower = better)")
    ax1.set_title("What the Bank Sees (Approved Only)\nLooks Healthy & Improving")
    ax1.set_xlabel("Retraining Cycle")
    ax1.set_ylabel("Score")
    ax1.set_xticks(range(8))
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=10.5)

    # Right: What happens on the full population
    ax2.plot(full["cycle"], full["full_recall20"], marker="o", lw=2.5, color="#2563eb", label="Full-Outcome Top-20% Recall")
    ax2.plot(sel["cycle"], sel["full_recall20"], marker="o", lw=2.5, color="#dc2626", label="Selective-60 Top-20% Recall (Drops)")
    ax2.set_title("Reality on Full Population (100%)\nHigh-Risk Recall Quietly Drops")
    ax2.set_xlabel("Retraining Cycle")
    ax2.set_ylabel("Top-20% Risk Recall")
    ax2.set_xticks(range(8))
    ax2.set_ylim(0.435, 0.495)
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, fontsize=10.5)

    fig.suptitle("The Illusion of Stability (Logistic Regression, 5-Seed Mean)", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_illusion_of_stability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_subgroup_shift(sub_df):
    sel = sub_df[(sub_df["condition"] == "selective_60") & (sub_df["scheme"] == "limit_tier")]
    low = sel[sel["group"] == "low_limit"]
    high = sel[sel["group"] == "high_limit"]

    fig, ax = plt.subplots(figsize=(6.9, 5.2), dpi=300)
    for model_name, ls, marker in [("LogisticRegression", "-", "o"), ("RandomForest", "--", "s")]:
        l_m = low[low["model"] == model_name]
        h_m = high[high["model"] == model_name]
        ax.plot(l_m["cycle"], l_m["train_share"] * 100, ls=ls, marker=marker, lw=2.3, color="#dc2626", label=f"{model_name} Low Limit (<=50k)")
        ax.plot(h_m["cycle"], h_m["train_share"] * 100, ls=ls, marker=marker, lw=2.3, color="#2563eb", label=f"{model_name} High Limit (>200k)")

    ax.set_title("Training Share Shift Under 60% Approval")
    ax.set_xlabel("Retraining Cycle")
    ax.set_ylabel("Share of Observed Training Data (%)")
    ax.set_xticks(range(5))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_subgroup_shift.png", dpi=300)
    plt.close(fig)


def fig4_early_warning(paper_df):
    mean_df = paper_df.groupby(["model", "condition", "cycle"]).mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(figsize=(6.9, 5.2), dpi=300)

    styles = [
        ("LogisticRegression", "selective_60", "#dc2626", "-", "o", "LR Selective-60"),
        ("RandomForest", "selective_60", "#ea580c", "--", "s", "RF Selective-60"),
        ("LogisticRegression", "full", "#2563eb", "-", "^", "LR Full Outcome"),
        ("RandomForest", "full", "#16a34a", "--", "d", "RF Full Outcome"),
    ]
    for model, cond, color, ls, marker, label in styles:
        sub = mean_df[(mean_df["model"] == model) & (mean_df["condition"] == cond)]
        ax.plot(sub["cycle"], sub["warning_score"], color=color, ls=ls, marker=marker, lw=2.3, label=label)

    ax.set_title("Early-Warning Blind-Spot Index (5-Seed Mean)")
    ax.set_xlabel("Retraining Cycle")
    ax.set_ylabel("Warning Score (Rep. Shift + ECE Drift)")
    ax.set_xticks(range(8))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_early_warning.png", dpi=300)
    plt.close(fig)


def fig5_mitigation_comparison(mit_df, paper_df):
    m7 = mit_df[(mit_df["model"] == "LogisticRegression") & (mit_df["cycle"] == 7)].groupby("condition").mean(numeric_only=True)
    p7 = paper_df[(paper_df["model"] == "LogisticRegression") & (paper_df["cycle"] == 7)].groupby("condition").mean(numeric_only=True)

    labels = ["Selective\n(0% Audit)", "Audit\n(5%)", "Audit\n(10%)", "IPW\n(10% Weighted)", "Full\nOutcome"]
    recalls = [
        m7.loc["selective_60", "top20_recall"],
        m7.loc["audit_5", "top20_recall"],
        m7.loc["audit_10", "top20_recall"],
        p7.loc["ipw_10", "full_recall20"],
        m7.loc["full", "top20_recall"],
    ]
    colors = ["#dc2626", "#f59e0b", "#eab308", "#16a34a", "#2563eb"]

    fig, ax = plt.subplots(figsize=(6.9, 5.2), dpi=300)
    bars = ax.bar(labels, recalls, color=colors, width=0.58)
    for bar, val in zip(bars, recalls):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.0015, f"{val:.3f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")

    ax.set_title("Cycle 7 Recall Recovery (Logistic Regression)")
    ax.set_ylabel("Top-20% Risk Recall")
    ax.set_ylim(0.42, 0.495)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_mitigation_comparison.png", dpi=300)
    plt.close(fig)


def main():
    paper_df = pd.read_csv(Path("data/processed/paper_experiments.csv"))
    sub_df = pd.read_csv(Path("data/processed/subgroup_results.csv"))
    mit_df = pd.read_csv(Path("data/processed/mitigation_audit_results.csv"))

    fig1_feedback_loop()
    fig2_illusion_of_stability(paper_df)
    fig3_subgroup_shift(sub_df)
    fig4_early_warning(paper_df)
    fig5_mitigation_comparison(mit_df, paper_df)
    print(f"Generated 5 poster figures in {OUT_DIR}/")


if __name__ == "__main__":
    main()
