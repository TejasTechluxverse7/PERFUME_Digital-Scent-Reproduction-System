"""Tests for project configuration and UCI Perfume Dataset loading."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from digital_scent.config import (
    CARTRIDGE_TARGET_COLUMNS,
    FRAGRANCE_NOTES_25,
    NUM_CARTRIDGES,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SENSOR_ARRAY_COLUMNS,
    UCI_NUM_READINGS,
    HardwareConfig,
    configure_local_runtime_dirs,
)
from digital_scent.data.uci_loader import (
    CANONICAL_UCI_RECIPES,
    _read_xlsx_without_openpyxl,
    load_uci_dataset,
    normalize_perfume_name,
    resolve_recipe,
)


def test_config_taxonomy_and_hardware_defaults() -> None:
    assert len(FRAGRANCE_NOTES_25) == NUM_CARTRIDGES == 25
    assert len(CARTRIDGE_TARGET_COLUMNS) == 25
    assert len(SENSOR_ARRAY_COLUMNS) == 9

    cfg = HardwareConfig()
    assert len(cfg.bottle_positions_steps) == 25
    assert cfg.bottle_positions_steps[0] == 200
    assert cfg.bottle_positions_steps[-1] == 200 + 24 * 160

    with pytest.raises(ValueError):
        HardwareConfig(steps_per_ml=0.0)


def test_uci_dataset_loads_all_20_perfumes() -> None:
    dataset = load_uci_dataset()
    assert len(dataset.names) == 20
    assert dataset.X_raw.shape == (20, UCI_NUM_READINGS)
    assert dataset.y_recipes.shape == (20, NUM_CARTRIDGES)
    assert np.isfinite(dataset.X_raw).all()
    assert np.all((dataset.y_recipes >= 0.0) & (dataset.y_recipes <= 1.0))

    # Every canonical perfume and every cartridge must have active representation
    row_sums = dataset.y_recipes.sum(axis=1)
    col_sums = dataset.y_recipes.sum(axis=0)
    assert np.all(row_sums > 0.0)
    assert np.all(col_sums > 0.0)


def test_xlsx_stdlib_fallback_matches_expected_shape() -> None:
    rows = _read_xlsx_without_openpyxl(RAW_DATA_DIR / "perfume_data.xlsx")
    assert len(rows) == 20
    assert all(len(r) == 29 for r in rows)


def test_name_normalization_and_recipe_resolution() -> None:
    assert normalize_perfume_name("Burberry") == "burberrry"
    assert normalize_perfume_name("Oudh_Ma'alattar") == "oudhmaalattar"
    assert len(CANONICAL_UCI_RECIPES) == 20

    unseen = resolve_recipe("Wild Rose Musk")
    assert unseen.shape == (25,)
    assert unseen[6] == pytest.approx(1.0)
    assert unseen[15] == pytest.approx(0.9)
    assert unseen[22] == pytest.approx(0.6)


def test_local_runtime_dirs_stay_inside_project() -> None:
    configure_local_runtime_dirs()
    for var in ("TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR", "TORCH_HOME", "JOBLIB_TEMP_FOLDER"):
        resolved = Path(os.environ[var]).resolve()
        assert PROJECT_ROOT in resolved.parents or resolved == PROJECT_ROOT
