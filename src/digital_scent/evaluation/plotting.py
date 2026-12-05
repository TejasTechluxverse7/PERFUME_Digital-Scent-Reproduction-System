"""Reproducible Matplotlib/Seaborn evaluation plots (headless Agg backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from digital_scent.config import DOCS_IMAGES_DIR
from digital_scent.models.pca_mlp import PCAMLPReproducer, RegressionMetrics
from digital_scent.models.sensor_array_nn import SensorArrayTrainingResult


def _apply_style() -> None:
    sns.set_theme(style="darkgrid")


def plot_pca_variance(
    explained_variance_ratio: Sequence[float],
    output_path: Path,
) -> Path:
    """Plot cumulative and log-scale individual explained variance across PCA components."""
    _apply_style()
    ratios = np.asarray(explained_variance_ratio, dtype=float)
    pct = ratios * 100.0
    comps = np.arange(1, len(ratios) + 1)
    cumulative = np.cumsum(pct)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(comps, cumulative, marker="o", color="#1f77b4", linewidth=2)
    ax1.axhline(95.0, color="#d62728", linestyle="--", label="95% Threshold")
    for c, cum_val in zip(comps, cumulative):
        if c in (1, 3, len(comps)):
            ax1.annotate(
                f"{cum_val:.2f}%",
                (c, cum_val),
                textcoords="offset points",
                xytext=(0, -14 if c == 1 else 6),
                ha="center",
                fontsize=8,
            )
    ax1.set_title("Cumulative Explained Variance (PCA)")
    ax1.set_xlabel("Number of Components")
    ax1.set_ylabel("Cumulative Variance Explained (%)")
    ax1.set_xticks(comps)
    ax1.set_ylim(94.5, 100.3)
    ax1.legend()

    bars = ax2.bar(comps, pct, color="#5dade2", edgecolor="#2c3e50", linewidth=0.6)
    ax2.set_yscale("log")
    ax2.set_ylim(max(pct.min() * 0.4, 1e-3), 250.0)
    for bar, val in zip(bars, pct):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.18,
            f"{val:.2f}%" if val >= 0.1 else f"{val:.3f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax2.set_title("Individual Explained Variance per Component (Log Scale)")
    ax2.set_xlabel("Principal Component")
    ax2.set_ylabel("Variance Explained (%, log scale)")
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
    """Compare raw 28-channel sensor spread against 9 whitened PCA-compressed features."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.boxplot([X_raw[:, i] for i in range(X_raw.shape[1])])
    ax1.set_title("Original 28 OMX-GR Readings Distribution")
    ax1.set_xlabel("Reading Index (1-28 s)")
    ax1.set_ylabel("Odor Meter Value")

    ax2.boxplot([X_pca[:, i] for i in range(X_pca.shape[1])])
    ax2.set_title(f"Whitened PCA-Reduced {X_pca.shape[1]} Features Distribution")
    ax2.set_xlabel("PCA Component Index")
    ax2.set_ylabel("Standardized Component Score")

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
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Predicted vs Actual
    ax = axes[0, 0]
    ax.scatter(y_true.ravel(), y_pred.ravel(), alpha=0.45, color="#e94f64", s=24)
    ax.plot([0, 1], [0, 1], "r--", linewidth=1.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Predicted vs Actual Volumes (In-Sample Fit, All Cartridges)")
    ax.set_xlabel("Actual Normalized Volume")
    ax.set_ylabel("Predicted Normalized Volume")

    # 2. Residual Histogram
    ax = axes[0, 1]
    errors = (y_pred - y_true).ravel()
    ax.hist(errors, bins=30, color="#f5b041", edgecolor="#555555", alpha=0.85)
    ax.set_title("Distribution of Prediction Errors")
    ax.set_xlabel("Prediction Error (Predicted - Actual)")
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
    ax.set_xticklabels(names, rotation=55, ha="right", fontsize=8)

    # 4. Predicted Cartridge Heatmap
    ax = axes[1, 1]
    sns.heatmap(
        y_pred,
        ax=ax,
        cmap="YlOrRd",
        xticklabels=[f"C{i + 1}" for i in range(y_pred.shape[1])],
        yticklabels=list(names),
        cbar_kws={"label": "Predicted Normalized Volume"},
    )
    ax.set_title("Predicted Cartridge Volumes Heatmap (25-Note Base)")
    ax.set_xlabel("Cartridge Index (C1-C25)")
    ax.set_ylabel("Perfume")
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_overall_metrics(
    metrics: RegressionMetrics,
    output_path: Path,
    loocv_metrics: RegressionMetrics | None = None,
) -> Path:
    """Plot error metrics and variance explained separately for in-sample fit vs LOOCV."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: Error magnitudes (RMSE, MAE)
    err_labels = ["RMSE", "MAE"]
    in_sample_errs = [metrics.rmse, metrics.mae]
    x = np.arange(len(err_labels))
    width = 0.34 if loocv_metrics is not None else 0.48

    if loocv_metrics is not None:
        loocv_errs = [loocv_metrics.rmse, loocv_metrics.mae]
        b1 = ax1.bar(x - width / 2, in_sample_errs, width, label="In-Sample Fit", color="#2ecc71")
        b2 = ax1.bar(x + width / 2, loocv_errs, width, label="Leave-One-Out CV", color="#e67e22")
        for bar, val in zip(b1, in_sample_errs):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.4f}", ha="center", fontsize=9)
        for bar, val in zip(b2, loocv_errs):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.4f}", ha="center", fontsize=9)
        ax1.set_ylim(0, max(max(loocv_errs), max(in_sample_errs)) * 1.2)
        ax1.legend()
    else:
        b1 = ax1.bar(x, in_sample_errs, width, color="#2ecc71")
        for bar, val in zip(b1, in_sample_errs):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", fontsize=9)
        ax1.set_ylim(0, max(in_sample_errs) * 1.3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(err_labels)
    ax1.set_ylabel("Error (Normalized [0, 1] Scale)")
    ax1.set_title("Prediction Error Comparison")

    # Right panel: R^2 scores (In-Sample vs LOOCV)
    r2_labels = ["R² (Pooled)", "R² (Var-Weighted)"]
    in_sample_r2 = [metrics.r2_overall, metrics.r2_weighted]
    xr = np.arange(len(r2_labels))
    if loocv_metrics is not None:
        loocv_r2 = [loocv_metrics.r2_overall, loocv_metrics.r2_weighted]
        r1 = ax2.bar(xr - width / 2, in_sample_r2, width, label="In-Sample Fit", color="#3498db")
        r2b = ax2.bar(xr + width / 2, loocv_r2, width, label="Leave-One-Out CV", color="#e74c3c")
        for bar, val in zip(r1, in_sample_r2):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.04,
                f"{val:.4f}",
                ha="center",
                fontsize=9,
            )
        for bar, val in zip(r2b, loocv_r2):
            offset = -0.09 if val < 0 else 0.04
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{val:.4f}",
                ha="center",
                fontsize=9,
            )
        min_y = min(min(loocv_r2), 0.0) - 0.22
        ax2.set_ylim(min_y, 1.32)
        ax2.axhline(0.0, color="#333333", linewidth=0.9)
        ax2.legend(loc="upper right", ncol=2, fontsize=8.5)
    else:
        r1 = ax2.bar(xr, in_sample_r2, width, color="#3498db")
        for bar, val in zip(r1, in_sample_r2):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.4f}", ha="center", fontsize=9)
        ax2.set_ylim(0, 1.15)

    ax2.set_xticks(xr)
    ax2.set_xticklabels(r2_labels)
    ax2.set_ylabel("Coefficient of Determination (R²)")
    ax2.set_title("Variance Explained (Calibration vs Out-of-Sample)")

    fig.suptitle("UCI OMX-GR PCA+MLP Evaluation Summary", fontsize=13, fontweight="bold")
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
        ax.bar(x - width / 2, y_true[idx], width, label="Target", color="#5dade2")
        ax.bar(x + width / 2, y_pred[idx], width, label="Predicted", color="#ec7063")
        ax.set_title(names[idx], fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.set_xticks([0, 6, 12, 18, 24])
        if idx >= 15:
            ax.set_xlabel("Note Index (0-24)", fontsize=8)
        if idx % 5 == 0:
            ax.set_ylabel("Norm. Vol", fontsize=8)
        if idx == 0:
            ax.legend(fontsize=8)

    fig.suptitle("Target vs Predicted 25-Note Profiles (UCI OMX-GR In-Sample Fit)", fontsize=14, fontweight="bold")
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
    ax.set_xlabel("Cartridge Index (25-Note Taxonomy)")
    ax.set_ylabel("Perfume")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_sensor_array_evaluation(
    history: Mapping[str, Sequence[float]],
    y_test: np.ndarray,
    y_pred: np.ndarray,
    target_names: Sequence[str],
    result: SensorArrayTrainingResult,
    output_path: Path,
) -> Path:
    """Plot Track B 9-sensor array training curve and per-note test MAE."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    epochs = np.arange(1, len(history["loss"]) + 1)
    ax1.plot(epochs, history["loss"], label="Train MSE (scaled)", linewidth=2)
    if "val_loss" in history:
        ax1.plot(epochs, history["val_loss"], label="Val MSE (scaled)", linewidth=2)
    ax1.set_title(
        f"9-Sensor Array MLP Training ({result.backend}, Test MAE={result.test_mae:.2f} mL, R²={result.test_r2:.3f})"
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE Loss (Standardized Targets)")
    ax1.legend()

    per_note_mae = np.mean(np.abs(y_test - y_pred), axis=0)
    idx = np.arange(len(target_names))
    short_names = [n.replace("_ml", "").replace("_", " ") for n in target_names]
    ax2.bar(idx, per_note_mae, color="#5b8db8")
    ax2.axhline(result.test_mae, color="#c0392b", linestyle="--", label=f"Mean MAE = {result.test_mae:.2f} mL")
    ax2.set_title("Per-Ingredient Test MAE (80/20 Split, n=200 Test Samples)")
    ax2.set_ylabel("MAE (mL)")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(short_names, rotation=65, ha="right", fontsize=7.5)
    ax2.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_synthesis_dynamics(
    time_series_df: pd.DataFrame,
    environmental_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot Track C synthetic 60-second evaporation profile and environmental baseline drift."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    first_series_id = int(time_series_df["series_id"].iloc[0])
    sample_ts = time_series_df[time_series_df["series_id"] == first_series_id]
    perfume_id = int(sample_ts["perfume_id"].iloc[0])
    for col, label in [("mq3", "MQ-3"), ("mq135", "MQ-135"), ("mq138", "MQ-138"), ("ccs811_voc", "CCS811 VOC")]:
        ax1.plot(sample_ts["time_sec"], sample_ts[col], marker="o", markersize=3, label=label)
    ax1.set_title(f"Synthetic Vapor Rise & Decay Curve (Series #{first_series_id}, Perfume ID {perfume_id})")
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Sensor Reading (clamped >= 0)")
    ax1.legend()

    env_order = ["cold_dry", "cool_dry", "normal", "ideal", "hot_humid"]
    present = [e for e in env_order if e in set(environmental_df["environment"])]
    grouped = environmental_df.groupby("environment")[["mq3_baseline", "mq135_baseline", "mq138_baseline"]].mean().loc[present]
    x = np.arange(len(present))
    w = 0.25
    ax2.bar(x - w, grouped["mq3_baseline"], w, label="MQ-3 Baseline")
    ax2.bar(x, grouped["mq135_baseline"], w, label="MQ-135 Baseline")
    ax2.bar(x + w, grouped["mq138_baseline"], w, label="MQ-138 Baseline")
    ax2.set_xticks(x)
    ax2.set_xticklabels(present)
    ax2.set_ylim(0, float(grouped.max().max()) * 1.24)
    ax2.set_title("Ambient Baseline Sensitivity Across Environmental Regimes")
    ax2.set_ylabel("Mean Baseline Reading")
    ax2.legend(loc="upper left", ncol=3, fontsize=8)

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
    loocv_metrics: RegressionMetrics | None = None,
    output_dir: Path | None = None,
) -> list[Path]:
    """Generate the complete evaluation chart suite for PCAMLPReproducer."""
    target_dir = output_dir or DOCS_IMAGES_DIR
    X_pca = reproducer.transform(X_raw)
    y_pred = reproducer.predict(X_raw)

    return [
        plot_pca_variance(reproducer.pca.explained_variance_ratio_, target_dir / "pca_explained_variance.png"),
        plot_sensor_vs_pca_distribution(X_raw, X_pca, target_dir / "sensor_distribution_pca.png"),
        plot_training_loss(reproducer.loss_history, target_dir / "training_loss_curve.png"),
        plot_prediction_diagnostics(names, y_true, y_pred, target_dir / "prediction_evaluation_grid.png"),
        plot_overall_metrics(metrics, target_dir / "overall_metrics.png", loocv_metrics=loocv_metrics),
        plot_perfume_comparisons(names, y_true, y_pred, target_dir / "ground_truth_vs_prediction_20.png"),
        plot_absolute_error_heatmap(names, y_true, y_pred, target_dir / "absolute_error_heatmap.png"),
    ]
