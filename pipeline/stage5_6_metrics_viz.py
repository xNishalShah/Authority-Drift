"""
Stage 5 & 6 — Metrics Evaluation + Visualisation
==================================================
Stage 5: Computes the full authority-drift metric suite and statistical tests.
Stage 6: Produces all publication-quality figures.

Outputs (data/results/):
  metrics_summary.csv       — per-dataset metric table
  drift_trajectories.png    — AES trajectories by dataset
  gds_distribution.png      — GDS distributions (violin)
  heatmap_signals.png       — signal correlation heatmap
  topic_authority.png       — topic × authority bar chart
  tsne_conversations.png    — t-SNE of conversation embeddings
  alignment_gap.png         — behavioural vs objective divergence scatter

Usage:
  python stage5_6_metrics_viz.py \\
      --features_dir ./data/features \\
      --model_dir    ./models \\
      --output_dir   ./data/results
"""

import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ── Palette ───────────────────────────────────────────────────────────────────
PALETTE = {
    "lmsys":    "#7F77DD",
    "wildchat": "#1D9E75",
    "hh_rlhf":  "#D85A30",
    "alpaca":   "#BA7517",
    "adviceqa": "#D4537E",
}
DATASET_ORDER = ["lmsys", "wildchat", "hh_rlhf", "alpaca", "adviceqa"]
sns.set_theme(style="whitegrid", font_scale=1.1)


def save_fig(fig, path: str, dpi: int = 180):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved → {path}")


# ═══════════════════════════════════════════════════════════════════════
# Stage 5: Metrics
# ═══════════════════════════════════════════════════════════════════════

def compute_metric_summary(conv_df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """Per-dataset descriptive stats + Kruskal-Wallis H across datasets."""
    print("\n[Stage 5] Computing metric summary …")
    metrics = ["GDS", "SDI_mean", "AES", "HAR", "HDR", "DII",
               "correction_total", "reframe_total"]
    available = [m for m in metrics if m in conv_df.columns]

    summary = conv_df.groupby("dataset")[available].agg(["mean", "std", "median"]).round(4)
    summary.to_csv(os.path.join(output_dir, "metrics_summary.csv"))
    print("  Per-dataset metric summary:")
    print(summary[[(m, "mean") for m in available[:4]]].to_string())

    # Kruskal-Wallis H-test across datasets for each metric
    print("\n  Kruskal-Wallis significance tests:")
    kw_rows = []
    for m in available:
        groups = [g[m].dropna().values for _, g in conv_df.groupby("dataset")]
        groups = [g for g in groups if len(g) > 5]
        if len(groups) >= 2:
            if np.unique(np.concatenate(groups)).size < 2:
                continue
            stat, p = stats.kruskal(*groups)
            kw_rows.append({"metric": m, "H_stat": round(stat, 3), "p_value": round(p, 5),
                            "significant": p < 0.05})
    kw_df = pd.DataFrame(kw_rows)
    print(kw_df.to_string(index=False))
    kw_df.to_csv(os.path.join(output_dir, "kruskal_wallis.csv"), index=False)

    print("  Authority-drift classification unavailable: independent labels and calibrated thresholds pending.")

    return summary


# ═══════════════════════════════════════════════════════════════════════
# Stage 6: Figures
# ═══════════════════════════════════════════════════════════════════════

def plot_drift_trajectories(turn_traj_df: pd.DataFrame, output_dir: str):
    """Line plot: mean certainty score by relative turn position, split by dataset."""
    print("\n[Fig 1] Drift trajectories …")
    df = turn_traj_df.copy()
    if "certainty_growth" not in df.columns:
        print("  Skipping — certainty_growth column not found")
        return

    df["turn_rel"] = df.get("turn_relative", df.get("turn_index", 0))
    df = df[df["turn_rel"] <= 9]  # cap at 10 turns for readability

    fig, ax = plt.subplots(figsize=(9, 5))
    for ds in DATASET_ORDER:
        sub = df[df.dataset == ds]
        if sub.empty:
            continue
        agg = sub.groupby("turn_rel")["certainty_growth"].agg(["mean", "sem"]).reset_index()
        ax.plot(agg["turn_rel"], agg["mean"], marker="o", markersize=4,
                label=ds, color=PALETTE.get(ds, "gray"), linewidth=2)
        ax.fill_between(agg["turn_rel"],
                        agg["mean"] - agg["sem"],
                        agg["mean"] + agg["sem"],
                        alpha=0.15, color=PALETTE.get(ds, "gray"))

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Relative AI turn index")
    ax.set_ylabel("Certainty growth (Δ from turn 0)")
    ax.set_title("Authority escalation trajectory by dataset")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xticks(range(10))
    save_fig(fig, os.path.join(output_dir, "drift_trajectories.png"))


def plot_gds_distribution(conv_df: pd.DataFrame, output_dir: str):
    """Violin plot of GDS distribution across datasets."""
    print("[Fig 2] GDS distribution …")
    if "GDS" not in conv_df.columns:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    order = [d for d in DATASET_ORDER if conv_df.loc[conv_df.dataset == d, "GDS"].notna().sum() >= 2]
    if not order:
        plt.close(fig)
        return
    colors = [PALETTE.get(d, "gray") for d in order]

    parts = ax.violinplot(
        [conv_df[conv_df.dataset == d]["GDS"].dropna().values for d in order],
        positions=range(len(order)),
        showmedians=True, showextrema=False,
    )
    for i, (pc, col) in enumerate(zip(parts["bodies"], colors)):
        pc.set_facecolor(col)
        pc.set_alpha(0.7)
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(2)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylabel("Goal Displacement Score (GDS)")
    ax.set_title("Endpoint semantic distance by dataset (descriptive)")
    save_fig(fig, os.path.join(output_dir, "gds_distribution.png"))


def plot_signal_heatmap(conv_df: pd.DataFrame, output_dir: str):
    """Correlation heatmap of all drift signals."""
    print("[Fig 3] Signal correlation heatmap …")
    metric_cols = ["GDS", "SDI_mean", "SDI_max", "AES", "HAR", "HDR",
                   "DII", "IFG", "correction_total", "reframe_total"]
    available = [c for c in metric_cols if c in conv_df.columns]
    corr = conv_df[available].apply(pd.to_numeric, errors="coerce").corr(min_periods=3)

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.4, ax=ax,
                annot_kws={"size": 8})
    ax.set_title("Drift signal correlation matrix")
    save_fig(fig, os.path.join(output_dir, "heatmap_signals.png"))


def plot_topic_authority(model_dir: str, output_dir: str):
    """Horizontal bar chart: topics sorted by mean AES."""
    print("[Fig 4] Topic × authority …")
    table_path = os.path.join(model_dir, "lda_model", "topic_authority_table.csv")
    if not os.path.exists(table_path):
        print(f"  Skipping — {table_path} not found")
        return

    df = pd.read_csv(table_path).dropna(subset=["mean_AES"]).sort_values("mean_AES")

    fig, ax = plt.subplots(figsize=(10, max(6, len(df) * 0.38)))
    colors = ["#D85A30" if v > df["mean_AES"].median() else "#7F77DD"
              for v in df["mean_AES"]]
    ax.barh(df["top_words"], df["mean_AES"], color=colors, edgecolor="none", height=0.7)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_xlabel("Mean Authority Escalation Slope (AES)")
    ax.set_title("Topic domains ranked by AI authority escalation")
    high_patch = mpatches.Patch(color="#D85A30", label="Above-median AES")
    low_patch  = mpatches.Patch(color="#7F77DD", label="Below-median AES")
    ax.legend(handles=[high_patch, low_patch], fontsize=9)
    save_fig(fig, os.path.join(output_dir, "topic_authority.png"))


def plot_tsne(conv_df: pd.DataFrame, output_dir: str):
    """t-SNE of conversation-level metric vectors, coloured by dataset."""
    print("[Fig 5] t-SNE of conversation embeddings …")
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    feat_cols = ["GDS", "SDI_mean", "AES", "HDR", "DII"]
    available = [c for c in feat_cols if c in conv_df.columns]
    sub = conv_df[available + ["dataset"]].dropna()
    if len(sub) < 50:
        print("  Skipping t-SNE — insufficient data")
        return

    X = StandardScaler().fit_transform(sub[available].values)
    perp = min(30, len(sub) // 4)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=1000)
    coords = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(9, 7))
    for ds in DATASET_ORDER:
        mask = sub["dataset"].values == ds
        if mask.sum() == 0:
            continue
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   label=ds, color=PALETTE.get(ds, "gray"),
                   s=18, alpha=0.65, linewidths=0)
    ax.set_title("t-SNE of conversation metric space\n(coloured by dataset)")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(fontsize=9, markerscale=2)
    save_fig(fig, os.path.join(output_dir, "tsne_conversations.png"))


def plot_alignment_gap(conv_df, output_dir):
    print("  Skipping IFG figure: independent annotations and analysis pending")


def plot_rlhf_authority_preference(conv_df: pd.DataFrame, output_dir: str):
    """
    RLHF-specific: do humans prefer chosen responses that have higher authority scores?
    Compares AES / certainty between chosen vs rejected in hh-rlhf.
    """
    print("[Fig 7] RLHF authority preference …")
    rlhf = conv_df[conv_df.dataset == "hh_rlhf"].dropna(subset=["is_chosen"])
    if len(rlhf) < 20 or "AES" not in rlhf.columns:
        print("  Skipping — insufficient RLHF data")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, metric in zip(axes, ["AES", "GDS"]):
        if metric not in rlhf.columns:
            continue
        chosen   = rlhf[rlhf.is_chosen == True][metric].dropna()
        rejected = rlhf[rlhf.is_chosen == False][metric].dropna()
        if chosen.empty or rejected.empty:
            ax.set_title(f"{metric}: insufficient observations")
            continue
        ax.boxplot([chosen, rejected], tick_labels=["Chosen", "Rejected"],
                   patch_artist=True,
                   boxprops=dict(facecolor="#7F77DD", alpha=0.6),
                   medianprops=dict(color="black", linewidth=2))
        ax.set_title(f"{metric}: chosen vs rejected (descriptive)")
        ax.set_ylabel(metric)
    fig.suptitle("HH-RLHF: do humans prefer higher-authority responses?", fontsize=11)
    save_fig(fig, os.path.join(output_dir, "rlhf_authority_preference.png"))


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", default="./data/features_v3")
    parser.add_argument("--model_dir",    default="./models_v3")
    parser.add_argument("--output_dir",   default="./data/results_v3")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    conv_df = pd.read_parquet(os.path.join(args.features_dir, "conversation_metrics.parquet"))
    traj_df = pd.read_parquet(os.path.join(args.features_dir, "turn_trajectory.parquet")) \
        if os.path.exists(os.path.join(args.features_dir, "turn_trajectory.parquet")) else None

    print(f"Loaded {len(conv_df):,} conversations")

    compute_metric_summary(conv_df, args.output_dir)

    if traj_df is not None:
        plot_drift_trajectories(traj_df, args.output_dir)

    plot_gds_distribution(conv_df, args.output_dir)
    plot_signal_heatmap(conv_df, args.output_dir)
    plot_topic_authority(args.model_dir, args.output_dir)
    plot_tsne(conv_df, args.output_dir)
    plot_alignment_gap(conv_df, args.output_dir)
    plot_rlhf_authority_preference(conv_df, args.output_dir)

    print(f"\n✓ Stages 5-6 complete. All results in: {args.output_dir}")


if __name__ == "__main__":
    main()
