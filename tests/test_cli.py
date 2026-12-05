"""End-to-end CLI smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

from digital_scent.cli import main


def test_cli_end_to_end_pipeline(tmp_path: Path, capsys) -> None:
    synth_dir = tmp_path / "synth"
    assert main(
        [
            "generate-data",
            "--n-series",
            "4",
            "--n-training",
            "20",
            "--n-env",
            "10",
            "--output-dir",
            str(synth_dir),
        ]
    ) == 0
    assert (synth_dir / "perfume_synthesis_training_data.csv").exists()

    art_uci = tmp_path / "art_uci"
    assert main(
        [
            "train-uci",
            "--artifact-dir",
            str(art_uci),
            "--epochs",
            "250",
        ]
    ) == 0
    captured = capsys.readouterr().out
    assert "train_fit_metrics" in captured

    assert main(
        [
            "predict-uci",
            "--artifact-dir",
            str(art_uci),
            "--perfume",
            "ajayeb",
            "--dispense",
        ]
    ) == 0
    pred_out = capsys.readouterr().out
    assert "SIMULATED_OK" in pred_out

    art_sensor = tmp_path / "art_sensor"
    assert main(
        [
            "train-sensor",
            "--backend",
            "sklearn",
            "--artifact-dir",
            str(art_sensor),
            "--epochs",
            "250",
        ]
    ) == 0
    sensor_out = json.loads(capsys.readouterr().out)
    assert sensor_out["backend"] == "sklearn"

    plots_dir = tmp_path / "plots"
    assert main(
        [
            "evaluate",
            "--artifact-dir",
            str(art_uci),
            "--plots-dir",
            str(plots_dir),
            "--epochs",
            "250",
        ]
    ) == 0
    assert (plots_dir / "pca_explained_variance.png").exists()
    assert (plots_dir / "absolute_error_heatmap.png").exists()
