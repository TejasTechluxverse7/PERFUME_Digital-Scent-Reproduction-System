"""Reproducible Matplotlib/Seaborn evaluation plots (headless Agg backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from digital_scent.config import DOCS_IMAGES_DIR
from digital_scent.models.pca_mlp import PCAMLPReproducer, RegressionMetrics


def _apply_style() -> None:
    sns.set_theme(style="darkgrid")


def plot_pca_variance(
    explained_variance_ratio: Sequence[float],
    output_path: Path,
) -> Path:
    """Plot individual and cumulative explained variance across PCA components."""
    _apply_style()
    ratios = np.asarray(explained_variance_ratio, dtype=float)
    comps = np.arange(1, len(ratios) + 1)
    cumulative = np.cumsum(ratios)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(comps, cumulative * 100.0, marker="o", color="#1f77b4", linewidth=2)
    ax1.axhline(95.0, color="#d62728", linestyle="--", label="95% Threshold")
    ax1.set_title("Cumulative Explained Variance (PCA)")
    ax1.set_xlabel("Number of Components")
    ax1.set_ylabel("Cumulative Variance Explained (%)")
    ax1.set_xticks(comps)
    ax1.legend()

    ax2.bar(comps, ratios * 100.0, color="#87ceeb")
    ax2.set_title("Individual Explained Variance per Component")
    ax2.set_xlabel("Principal Component")
    ax2.set_ylabel("Variance Explained (%)")
    ax2.set_xticks(comps)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_sensor_vs_pca_distribution(
    X_raw: np.ndarray,
    X_pca: np.ndarray,
    output_path: Path,
) -> Path:
    """Compare raw 28-channel sensor spread against 9 PCA-compressed features."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.boxplot([X_raw[:, i] for i in range(X_raw.shape[1])])
    ax1.set_title("Original 28 Sensor Readings Distribution")
    ax1.set_xlabel("Reading Index (1-28 s)")
    ax1.set_ylabel("Odor Meter Value")

    ax2.boxplot([X_pca[:, i] for i in range(X_pca.shape[1])])
    ax2.set_title(f"PCA-Reduced {X_pca.shape[1]} Features Distribution")
    ax2.set_xlabel("PCA Component Index")
    ax2.set_ylabel("Component Value")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_training_loss(loss_history: Sequence[float], output_path: Path) -> Path:
    """Plot epoch-by-epoch MSE training loss curve."""
    _apply_style()
    epochs = np.arange(1, len(loss_history) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, loss_history, color="#e94f64", linewidth=1.8, label="Training Loss (MSE)")
    ax.set_yscale("log")
    ax.set_title("PCAMLPReproducer Training Loss Over Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (log scale)")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_prediction_diagnostics(
    names: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> Path:
    """Create 2x2 evaluation grid: scatter, residual histogram, per-perfume MAE, and heatmap."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # 1. Predicted vs Actual
    ax = axes[0, 0]
    ax.scatter(y_true.ravel(), y_pred.ravel(), alpha=0.45, color="#e94f64", s=24)
    ax.plot([0, 1], [0, 1], "r--", linewidth=1.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Predicted vs Actual Volumes (All Cartridges)")
    ax.set_xlabel("Actual Volume")
    ax.set_ylabel("Predicted Volume")

    # 2. Residual Histogram
    ax = axes[0, 1]
    errors = (y_pred - y_true).ravel()
    ax.hist(errors, bins=30, color="#f5b041", edgecolor="#555555", alpha=0.85)
    ax.set_title("Distribution of Prediction Errors")
    ax.set_xlabel("Prediction Error (Pred - True)")
    ax.set_ylabel("Frequency")

    # 3. Mean Absolute Error per Perfume
    ax = axes[1, 0]
    mae_per_perfume = np.mean(np.abs(y_true - y_pred), axis=1)
    idx = np.arange(len(names))
    ax.bar(idx, mae_per_perfume, color="#3a9d3a")
    ax.set_title("Mean Absolute Error per Perfume")
    ax.set_xlabel("Perfume")
    ax.set_ylabel("MAE")
    ax.set_xticks(idx)
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)

    # 4. Predicted Cartridge Heatmap
    ax = axes[1, 1]
    sns.heatmap(y_pred, ax=ax, cmap="YlOrRd", cbar_kws={"label": "Predicted Volume"})
    ax.set_title("Predicted Cartridge Volumes Heatmap")
    ax.set_xlabel("Cartridge Index (0-24)")
    ax.set_ylabel("Perfume Index")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_overall_metrics(metrics: RegressionMetrics, output_path: Path, title_suffix: str = "") -> Path:
    """Plot MSE, MAE, and Overall R^2 summary bar chart."""
    _apply_style()
    labels = ["MSE", "MAE", "R² (Overall)"]
    values = [metrics.mse, metrics.mae, metrics.r2_overall]
    colors = ["#e74c3c", "#f39c12", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="#444444", linewidth=0.8)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylim(0, max(1.05, max(values) + 0.12))
    ax.set_ylabel("Score")
    ax.set_title(f"Model Performance Metrics{title_suffix}")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_perfume_comparisons(
    names: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot 4x5 grid of ground truth vs predicted 25-cartridge profiles."""
    _apply_style()
    n_items = min(20, len(names))
    fig, axes = plt.subplots(4, 5, figsize=(18, 12), sharey=True)
    x = np.arange(y_true.shape[1])
    width = 0.4

    for idx, ax in enumerate(axes.ravel()):
        if idx >= n_items:
            ax.axis("off")
            continue
        ax.bar(x - width / 2, y_true[idx], width, label="True", color="#6ec6e8")
        ax.bar(x + width / 2, y_pred[idx], width, label="Predicted", color="#f08080")
        ax.set_title(names[idx], fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1.1)
        if idx == 0:
            ax.legend(fontsize=8)

    fig.suptitle("Ground Truth vs Model Prediction (25 Cartridge Volumes)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_absolute_error_heatmap(
    names: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot 20x25 per-perfume per-cartridge absolute error heatmap."""
    _apply_style()
    abs_err = np.abs(y_true - y_pred)
    fig, ax = plt.subplots(figsize=(16, 9))
    sns.heatmap(
        abs_err,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=[f"C{i + 1}" for i in range(y_true.shape[1])],
        yticklabels=list(names),
        cbar_kws={"label": "Absolute Error"},
        ax=ax,
        annot_kws={"size": 7},
    )
    ax.set_title("Absolute Error Heatmap (Lower = Better)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Cartridge Index")
    ax.set_ylabel("Perfume")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_all_uci_plots(
    reproducer: PCAMLPReproducer,
    names: Sequence[str],
    X_raw: np.ndarray,
    y_true: np.ndarray,
    metrics: RegressionMetrics,
    output_dir: Path | None = None,
) -> list[Path]:
    """Generate the complete evaluation chart suite for PCAMLPReproducer."""
    target_dir = output_dir or DOCS_IMAGES_DIR
    X_pca = reproducer.transform(X_raw)
    y_pred = reproducer.predict(X_raw)

    paths = [
        plot_pca_variance(reproducer.pca.explained_variance_ratio_, target_dir / "pca_explained_variance.png"),
        plot_sensor_vs_pca_distribution(X_raw, X_pca, target_dir / "sensor_distribution_pca.png"),
        plot_training_loss(reproducer.loss_history, target_dir / "training_loss_curve.png"),
        plot_prediction_diagnostics(names, y_true, y_pred, target_dir / "prediction_evaluation_grid.png"),
        plot_overall_metrics(metrics, target_dir / "overall_metrics.png", title_suffix=" (In-Sample Fit)"),
        plot_perfume_comparisons(names, y_true, y_pred, target_dir / "ground_truth_vs_prediction_20.png"),
        plot_absolute_error_heatmap(names, y_true, y_pred, target_dir / "absolute_error_heatmap.png"),
    ]
    return paths
