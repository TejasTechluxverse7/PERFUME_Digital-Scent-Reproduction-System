"""Tests for synthetic fragrance dataset generation."""

from __future__ import annotations

from pathlib import Path

from digital_scent.data import PerfumeSynthesisGenerator


def test_synthesis_generator_determinism_and_non_negative_sensors(tmp_path: Path) -> None:
    gen1 = PerfumeSynthesisGenerator(random_seed=123)
    ds1 = gen1.generate_all(n_series=6, n_training_samples=30, n_env_samples=15)

    gen2 = PerfumeSynthesisGenerator(random_seed=123)
    ds2 = gen2.generate_all(n_series=6, n_training_samples=30, n_env_samples=15)

    assert set(ds1.keys()) == {
        "base_fragrances",
        "perfume_mixtures",
        "sensor_time_series",
        "training_data",
        "environmental_data",
        "combined_training",
    }
    assert ds1["base_fragrances"].shape == (10, 15)
    assert ds1["perfume_mixtures"].shape == (8, 19)
    assert ds1["sensor_time_series"].shape == (6 * 31, 13)
    assert ds1["training_data"].shape == (30, 22)
    assert ds1["environmental_data"].shape == (15, 11)
    assert "mq3_ts_max" in ds1["combined_training"].columns
    assert "mq3_ts_mean" in ds1["combined_training"].columns

    # Sensor time-series readings must never be negative
    ts = ds1["sensor_time_series"]
    for col in ("mq3", "mq135", "mq138", "mq2", "mq9", "ccs811_voc", "ccs811_eco2"):
        assert (ts[col] >= 0).all()

    # Exact reproducibility
    assert ds1["training_data"].equals(ds2["training_data"])

    saved = gen1.save_datasets(ds1, output_dir=tmp_path)
    assert len(saved) == 6
    assert all(p.exists() for p in saved)
