"""Tests for the PyTorch PCA + MLP digital scent reproduction model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from digital_scent.data import load_uci_dataset
from digital_scent.models import PCAMLPReproducer


def test_pca_mlp_fit_eval_deterministic_predict_and_roundtrip(tmp_path: Path) -> None:
    dataset = load_uci_dataset()
    model = PCAMLPReproducer(seed=42)
    result = model.fit(dataset.X_raw, dataset.y_recipes, epochs=80, batch_size=8)

    assert len(result.loss_history) == 80
    assert sum(result.explained_variance_ratio) > 0.99
    assert 0.0 <= result.metrics.mae <= 1.0

    # Deterministic eval-mode inference (dropout disabled)
    pred1 = model.predict(dataset.X_raw)
    pred2 = model.predict(dataset.X_raw)
    assert np.allclose(pred1, pred2, atol=1e-6)
    assert np.all((pred1 >= 0.0) & (pred1 <= 1.0))

    # Single sample prediction scaling
    volumes = model.predict_one(dataset.X_raw[0], max_dose_ml=2.5)
    assert len(volumes) == 25
    assert all(0.0 <= v <= 2.5 for v in volumes.values())

    # Save & load round-trip
    save_dir = model.save(tmp_path / "uci_model")
    restored = PCAMLPReproducer.load(save_dir)
    pred_restored = restored.predict(dataset.X_raw)
    assert np.allclose(pred1, pred_restored, atol=1e-6)


def test_pca_mlp_input_validation_and_loocv() -> None:
    dataset = load_uci_dataset()
    model = PCAMLPReproducer(seed=7)

    with pytest.raises(RuntimeError):
        model.predict(dataset.X_raw)

    with pytest.raises(ValueError):
        model.fit(dataset.X_raw[:, :10], dataset.y_recipes, epochs=5)

    bad_x = dataset.X_raw.copy()
    bad_x[0, 0] = np.nan
    with pytest.raises(ValueError):
        model.fit(bad_x, dataset.y_recipes, epochs=5)

    # Verify LOOCV runs cleanly on a compact 6-sample subset
    loocv_metrics, oof = PCAMLPReproducer.cross_validate_loocv(
        dataset.X_raw[:6], dataset.y_recipes[:6], epochs=15, batch_size=3, seed=42
    )
    assert oof.shape == (6, 25)
    assert np.isfinite(loocv_metrics.mae)
