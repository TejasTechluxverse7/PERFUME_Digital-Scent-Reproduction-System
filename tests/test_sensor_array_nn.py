"""Tests for the 9-sensor array formulation predictor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from digital_scent.config import RAW_DATA_DIR, SENSOR_ARRAY_DATASET_FILENAME
from digital_scent.models import SensorArrayFormulationPredictor


@pytest.mark.parametrize("backend", ["pytorch", "sklearn"])
def test_sensor_array_predictor_respects_custom_path_and_roundtrips(
    tmp_path: Path, backend: str
) -> None:
    src_csv = RAW_DATA_DIR / SENSOR_ARRAY_DATASET_FILENAME
    subset_csv = tmp_path / "custom_subset.csv"
    pd.read_csv(src_csv).head(120).to_csv(subset_csv, index=False)

    predictor = SensorArrayFormulationPredictor(backend=backend, random_state=42)  # type: ignore[arg-type]
    X, y, df = predictor.load_and_preprocess_data(file_path=subset_csv)
    assert len(df) == 120
    assert X.shape == (120, 9)
    assert y.shape == (120, 25)

    res, (X_test, y_test, test_preds) = predictor.train(
        file_path=subset_csv, epochs=250 if backend == "sklearn" else 20
    )
    assert res.backend == backend
    assert X_test.shape[0] == y_test.shape[0] == test_preds.shape[0]
    assert np.all(test_preds >= 0.0)

    sample = [100.0, 80.0, 40.0, 45.0, 38.0, 570.0, 260.0, 25.0, 50.0]
    pred = predictor.predict_formulation(sample, normalize_total_ml=100.0)
    assert len(pred) == 25
    assert sum(pred.values()) == pytest.approx(100.0, rel=1e-4)
    assert all(v >= 0.0 for v in pred.values())

    saved_dir = predictor.save(tmp_path / f"sensor_model_{backend}")
    reloaded = SensorArrayFormulationPredictor.load(saved_dir)
    pred_reloaded = reloaded.predict_formulation(sample, normalize_total_ml=100.0)
    for k in pred:
        assert pred[k] == pytest.approx(pred_reloaded[k], rel=1e-4)


def test_sensor_array_rejects_invalid_inputs() -> None:
    predictor = SensorArrayFormulationPredictor(backend="sklearn")
    with pytest.raises(RuntimeError):
        predictor.predict_formulation([1.0] * 9)

    predictor.train(epochs=250)
    with pytest.raises(ValueError):
        predictor.predict_formulation([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        predictor.predict_formulation([np.nan] + [1.0] * 8)
