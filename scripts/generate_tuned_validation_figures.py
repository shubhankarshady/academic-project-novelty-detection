"""
Generate Held-Out (N = 90) validation figures for the Tuned Hybrid model (alpha = 0.60).

Reads:
  - results/validation/phase5_tuned_model_predictions.csv
  - results/validation/phase5_tuned_model_comparison.csv

Saves 5 matching figures (300 DPI) to:
  - results/validation/tuned_alpha_060_figures/

Does NOT modify or overwrite existing baseline (alpha = 0.50) figures in
results/validation/figures/.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


ROOT_DIR = Path(__file__).resolve().parent.parent
PREDICTIONS_CSV = ROOT_DIR / "results" / "validation" / "phase5_tuned_model_predictions.csv"
COMPARISON_CSV = ROOT_DIR / "results" / "validation" / "phase5_tuned_model_comparison.csv"
OUTPUT_DIR = ROOT_DIR / "results" / "validation" / "tuned_alpha_060_figures"


def load_held_out_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate held-out predictions and comparison metrics (N = 90)."""
    pred_df = pd.read_csv(PREDICTIONS_CSV)
    comp_df = pd.read_csv(COMPARISON_CSV)

    held_df = pred_df[pred_df["subset"] == "HELD_OUT_EVALUATION"].copy()
    if len(held_df) != 90:
        raise ValueError(f"Expected 90 HELD_OUT_EVALUATION rows, found {len(held_df)}")

    held_comp = comp_df[comp_df["evaluation_split"] == "HELD_OUT_EVALUATION"].copy()
    if held_comp.empty:
        raise ValueError("No HELD_OUT_EVALUATION rows found in comparison CSV")

    return held_df, held_comp


def plot_boxplots_vs_human(held_df: pd.DataFrame, output_dir: Path) -> Path:
    """Boxplots + strip plots: Continuous predictions vs. Human Reviewer 1 ratings."""
    models_info = [
        ("tfidf_predicted_similarity", "1. TF-IDF Ridge Model", "#3B82F6"),
        ("semantic_predicted_similarity", "2. Semantic Model (all-MiniLM-L6-v2)", "#10B981"),
        ("tuned_hybrid_predicted_similarity", "3. Tuned Hybrid Model (alpha=0.60)", "#8B5CF6"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, (col, title, color) in zip(axes, models_info):
        sns.boxplot(
            x="reviewer_1_rating",
            y=col,
            data=held_df,
            ax=ax,
            color=color,
            boxprops={"alpha": 0.4},
            showmeans=True,
            meanprops={"marker": "o", "markerfacecolor": "red", "markeredgecolor": "red"},
        )
        sns.stripplot(
            x="reviewer_1_rating",
            y=col,
            data=held_df,
            ax=ax,
            color="black",
            alpha=0.5,
            jitter=0.2,
            size=5,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Human Reviewer 1 Rating (0–4)", fontsize=10)
        ax.set_ylabel("Continuous Predicted Similarity (0–4)", fontsize=10)
        ax.set_ylim(-0.2, 4.2)
        ax.axhline(0.0, color="gray", linestyle="--", alpha=0.5)
        ax.axhline(4.0, color="gray", linestyle="--", alpha=0.5)

    plt.suptitle(
        "Held-Out Evaluation Set (N = 90 Pairs): Tuned Hybrid (alpha=0.60) vs. Baselines",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = output_dir / "figure2_model_vs_human_comparison_alpha060.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_confusion_matrices(held_df: pd.DataFrame, output_dir: Path) -> Path:
    """Side-by-side 0–4 confusion matrices on Held-Out Set (N = 90)."""
    cm_models = [
        ("tfidf_discrete_rating", "TF-IDF Ridge Model"),
        ("semantic_discrete_rating", "Semantic Model (all-MiniLM-L6-v2)"),
        ("tuned_hybrid_discrete_rating", "Tuned Hybrid Model (alpha=0.60)"),
    ]
    labels = [0, 1, 2, 3, 4]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (col, title) in zip(axes, cm_models):
        cm = confusion_matrix(held_df["reviewer_1_rating"], held_df[col], labels=labels)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=labels,
            yticklabels=labels,
        )
        ax.set_title(f"{title}\nConfusion Matrix", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Rating (Discrete 0–4)", fontsize=10)
        ax.set_ylabel("Actual Reviewer 1 Rating", fontsize=10)

    plt.suptitle(
        "Held-Out Evaluation Set (N = 90 Pairs): Confusion Matrices (Tuned Hybrid alpha=0.60)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = output_dir / "figure3_confusion_matrices_alpha060.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_error_distribution(held_df: pd.DataFrame, output_dir: Path) -> Path:
    """KDE residual/error distributions (Pred - Actual) with Mean Bias Error annotations."""
    fig, ax = plt.subplots(figsize=(10.5, 5.5))

    series_specs = [
        ("tfidf_predicted_similarity", "TF-IDF Ridge", "#2563EB", "-"),
        ("semantic_predicted_similarity", "Semantic Model (all-MiniLM-L6-v2)", "#10B981", "-"),
        ("baseline_hybrid_predicted_similarity", "Baseline Hybrid (alpha=0.50)", "#F59E0B", ":"),
        ("tuned_hybrid_predicted_similarity", "Tuned Hybrid (alpha=0.60)", "#8B5CF6", "-"),
    ]

    for col, label, color, linestyle in series_specs:
        err = held_df[col] - held_df["reviewer_1_rating"]
        mbe = float(err.mean())
        lw = 2.4 if "Tuned Hybrid" in label else (1.8 if linestyle == ":" else 2.0)
        sns.kdeplot(
            err,
            ax=ax,
            label=f"{label} (Mean Bias: {mbe:+.4f})",
            color=color,
            linewidth=lw,
            linestyle=linestyle,
        )

    ax.axvline(0.0, color="red", linestyle="--", linewidth=1.5, label="Zero Error (Ideal)")
    ax.set_title(
        "Prediction Error Distribution (Residuals: Pred - Actual) on Held-Out Set (N = 90)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Prediction Error (Similarity Points on 0–4 Scale)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    plt.tight_layout()
    out_path = output_dir / "figure4_model_error_distribution_alpha060.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_actual_vs_predicted(held_df: pd.DataFrame, output_dir: Path) -> Path:
    """Actual vs. Predicted scatter plots with y=x identity line and OLS fit slope."""
    models_info = [
        ("tfidf_predicted_similarity", "1. TF-IDF Ridge Model", "#3B82F6"),
        ("semantic_predicted_similarity", "2. Semantic Model (all-MiniLM-L6-v2)", "#10B981"),
        ("tuned_hybrid_predicted_similarity", "3. Tuned Hybrid Model (alpha=0.60)", "#8B5CF6"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    jitter = np.random.RandomState(42).uniform(-0.15, 0.15, len(held_df))
    x_line = np.linspace(0, 4, 100)

    for ax, (col, title, color) in zip(axes, models_info):
        ax.scatter(
            held_df["reviewer_1_rating"] + jitter,
            held_df[col],
            alpha=0.6,
            color=color,
            edgecolors="none",
            s=40,
        )
        ax.plot([0, 4], [0, 4], color="red", linestyle="--", alpha=0.7, label="y = x (Perfect Match)")
        slope, intercept = np.polyfit(held_df["reviewer_1_rating"], held_df[col], 1)
        ax.plot(x_line, slope * x_line + intercept, color=color, linewidth=2, label=f"Fit (Slope: {slope:.2f})")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Reviewer 1 Rating (with Jitter)", fontsize=10)
        ax.set_ylabel("Continuous Prediction", fontsize=10)
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(-0.2, 4.2)
        ax.legend(loc="lower right", fontsize=9)

    plt.suptitle(
        "Actual vs. Predicted Similarity on Held-Out Set (N = 90) — Tuned Hybrid (alpha=0.60)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = output_dir / "figure5_actual_vs_predicted_alpha060.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_performance_bar_chart(held_comp: pd.DataFrame, output_dir: Path) -> Path:
    """Grouped bar chart of Exact %, Within-1 %, Macro F1 %, Weighted F1 %, and QWK."""
    model_order = [
        "TF-IDF Ridge Model",
        "Dense Semantic Model",
        "Existing Hybrid (alpha=0.50)",
        "Tuned Hybrid (alpha=0.60)",
    ]
    comp_indexed = held_comp.set_index("model").loc[model_order].reset_index()

    metric_specs = [
        ("Exact_Agreement_Pct", "Exact Agreement (%)", False),
        ("Within_1_Agreement_Pct", "Within-1 Agreement (%)", False),
        ("Macro_F1_Pct", "Macro F1 (%)", False),
        ("Weighted_F1_Pct", "Weighted F1 (%)", False),
        ("Model_Reviewer_QWK", "QWK (×100 scale)", True),
    ]
    palette = ["#2563EB", "#10B981", "#F59E0B", "#8B5CF6"]

    fig, ax = plt.subplots(figsize=(13.5, 6))
    x = np.arange(len(metric_specs))
    n_models = len(comp_indexed)
    width = 0.19

    for i, row in comp_indexed.iterrows():
        heights = []
        annotations = []
        for col, _, is_qwk in metric_specs:
            val = float(row[col])
            if is_qwk:
                heights.append(val * 100.0)
                annotations.append(f"{val:.3f}")
            else:
                heights.append(val)
                annotations.append(f"{val:.1f}%")

        offset = (i - (n_models - 1) / 2.0) * width
        rects = ax.bar(
            x + offset,
            heights,
            width,
            label=row["model"],
            color=palette[i % len(palette)],
            edgecolor="black",
            alpha=0.88,
        )
        for rect, ann in zip(rects, annotations):
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 1.0,
                ann,
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_title(
        "Model Performance Comparison Including Tuned Hybrid (alpha = 0.60) — Held-Out Set (N = 90)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metric_specs], fontsize=10, fontweight="bold")
    ax.set_ylabel("Percentage (%) / QWK (×100)", fontsize=11)
    ax.set_ylim(0, 118)
    ax.legend(loc="upper center", ncol=4, frameon=True, fontsize=9.5)

    plt.tight_layout()
    out_path = output_dir / "figure6_comparative_model_performance_alpha060.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def main() -> None:
    sns.set_theme(style="whitegrid")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    held_df, held_comp = load_held_out_data()

    saved_paths = [
        plot_boxplots_vs_human(held_df, OUTPUT_DIR),
        plot_confusion_matrices(held_df, OUTPUT_DIR),
        plot_error_distribution(held_df, OUTPUT_DIR),
        plot_actual_vs_predicted(held_df, OUTPUT_DIR),
        plot_performance_bar_chart(held_comp, OUTPUT_DIR),
    ]

    print(f"Generated {len(saved_paths)} Tuned Hybrid (alpha=0.60) held-out figures:")
    for p in saved_paths:
        print(str(p.resolve()))


if __name__ == "__main__":
    main()
