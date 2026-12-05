"""Command-line interface for dataset generation, training, evaluation, and dispensing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from digital_scent.config import ARTIFACTS_DIR, DOCS_IMAGES_DIR, RAW_DATA_DIR, SYNTHESIS_DATA_DIR
from digital_scent.data import PerfumeSynthesisGenerator, load_uci_dataset
from digital_scent.data.uci_loader import normalize_perfume_name
from digital_scent.evaluation import (
    generate_all_uci_plots,
    plot_sensor_array_evaluation,
    plot_synthesis_dynamics,
)
from digital_scent.hardware import ScentDispenserController
from digital_scent.models import PCAMLPReproducer, SensorArrayFormulationPredictor


def _cmd_generate_data(args: argparse.Namespace) -> int:
    generator = PerfumeSynthesisGenerator(random_seed=args.seed)
    datasets = generator.generate_all(
        n_series=args.n_series,
        n_training_samples=args.n_training,
        n_env_samples=args.n_env,
    )
    written = generator.save_datasets(datasets, output_dir=Path(args.output_dir))
    for path in written:
        key = path.stem.replace("perfume_synthesis_", "")
        print(f"Saved {path} ({len(datasets[key])} rows)")
    return 0


def _cmd_train_uci(args: argparse.Namespace) -> int:
    dataset = load_uci_dataset(
        path=Path(args.dataset) if args.dataset else None,
        download_if_missing=args.download,
    )
    reproducer = PCAMLPReproducer(seed=args.seed)
    result = reproducer.fit(
        dataset.X_raw,
        dataset.y_recipes,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    out_dir = Path(args.artifact_dir)
    reproducer.save(out_dir)

    summary: dict[str, object] = {
        "pca_9_explained_variance": round(sum(result.explained_variance_ratio), 6),
        "train_fit_metrics": {
            "mse": round(result.metrics.mse, 6),
            "rmse": round(result.metrics.rmse, 6),
            "mae": round(result.metrics.mae, 6),
            "r2_overall": round(result.metrics.r2_overall, 6),
            "r2_weighted": round(result.metrics.r2_weighted, 6),
        },
        "artifact_dir": str(out_dir),
    }

    if args.loocv:
        loocv_metrics, _ = PCAMLPReproducer.cross_validate_loocv(
            dataset.X_raw,
            dataset.y_recipes,
            epochs=min(args.epochs, 300),
            batch_size=args.batch_size,
            seed=args.seed,
        )
        summary["loocv_metrics"] = {
            "mse": round(loocv_metrics.mse, 6),
            "rmse": round(loocv_metrics.rmse, 6),
            "mae": round(loocv_metrics.mae, 6),
            "r2_overall": round(loocv_metrics.r2_overall, 6),
            "r2_weighted": round(loocv_metrics.r2_weighted, 6),
        }

    print(json.dumps(summary, indent=2))
    return 0


def _cmd_predict_uci(args: argparse.Namespace) -> int:
    artifact_dir = Path(args.artifact_dir)
    dataset = load_uci_dataset(download_if_missing=args.download)

    if artifact_dir.exists() and (artifact_dir / "metadata.json").exists():
        reproducer = PCAMLPReproducer.load(artifact_dir)
    elif args.auto_train:
        reproducer = PCAMLPReproducer(seed=args.seed)
        reproducer.fit(dataset.X_raw, dataset.y_recipes, epochs=500, batch_size=8)
        reproducer.save(artifact_dir)
    else:
        raise FileNotFoundError(
            f"No trained model at '{artifact_dir}'. Run 'train-uci' first or pass --auto-train."
        )

    if args.readings:
        values = [float(x.strip()) for x in args.readings.split(",") if x.strip()]
    else:
        target_key = normalize_perfume_name(args.perfume)
        lookup = {normalize_perfume_name(n): idx for idx, n in enumerate(dataset.names)}
        if target_key not in lookup:
            raise ValueError(
                f"Perfume '{args.perfume}' not found. Available: {', '.join(dataset.names)}"
            )
        values = dataset.X_raw[lookup[target_key]].tolist()

    prediction = reproducer.predict_one(values, max_dose_ml=args.max_dose_ml)
    non_zero = {k: round(v, 4) for k, v in prediction.items() if v >= 0.05}
    print(json.dumps({"active_cartridges_ml": non_zero}, indent=2))

    if args.dispense:
        controller = ScentDispenserController(port=args.port, dry_run=not args.live)
        report = controller.dispense(list(prediction.values()))
        print(
            json.dumps(
                {
                    "dry_run": report.dry_run,
                    "packet_bytes": report.packet_bytes,
                    "steps_executed": len(report.steps),
                    "total_volume_ml": round(report.total_volume_ml, 4),
                    "acknowledgement": report.acknowledgement,
                },
                indent=2,
            )
        )
    return 0


def _cmd_train_sensor(args: argparse.Namespace) -> int:
    predictor = SensorArrayFormulationPredictor(backend=args.backend, random_state=args.seed)
    result, _ = predictor.train(
        file_path=Path(args.dataset) if args.dataset else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=0,
    )
    out_dir = Path(args.artifact_dir)
    predictor.save(out_dir)
    print(
        json.dumps(
            {
                "backend": result.backend,
                "epochs_ran": result.epochs_ran,
                "train_rmse": round(result.train_rmse, 4),
                "test_rmse": round(result.test_rmse, 4),
                "train_mae": round(result.train_mae, 4),
                "test_mae": round(result.test_mae, 4),
                "test_r2": round(result.test_r2, 4),
                "test_r2_weighted": round(result.test_r2_weighted, 4),
                "artifact_dir": str(out_dir),
            },
            indent=2,
        )
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    plots_dir = Path(args.plots_dir)
    dataset = load_uci_dataset(download_if_missing=args.download)
    reproducer = PCAMLPReproducer(seed=args.seed)
    result = reproducer.fit(dataset.X_raw, dataset.y_recipes, epochs=args.epochs, batch_size=8)
    reproducer.save(Path(args.artifact_dir))

    loocv_metrics = None
    if args.loocv:
        loocv_metrics, _ = PCAMLPReproducer.cross_validate_loocv(
            dataset.X_raw,
            dataset.y_recipes,
            epochs=min(args.epochs, 300),
            batch_size=8,
            seed=args.seed,
        )

    plots = generate_all_uci_plots(
        reproducer=reproducer,
        names=dataset.names,
        X_raw=dataset.X_raw,
        y_true=dataset.y_recipes,
        metrics=result.metrics,
        loocv_metrics=loocv_metrics,
        output_dir=plots_dir,
    )

    sensor_summary = None
    if args.all_tracks:
        sensor_pred = SensorArrayFormulationPredictor(backend="pytorch", random_state=args.seed)
        s_res, (_, y_test, y_pred) = sensor_pred.train(epochs=120, batch_size=32)
        plots.append(
            plot_sensor_array_evaluation(
                history=sensor_pred.history or {},
                y_test=y_test,
                y_pred=y_pred,
                target_names=sensor_pred.target_columns,
                result=s_res,
                output_path=plots_dir / "sensor_array_evaluation.png",
            )
        )
        sensor_summary = {
            "backend": s_res.backend,
            "epochs_ran": s_res.epochs_ran,
            "train_rmse": round(s_res.train_rmse, 4),
            "test_rmse": round(s_res.test_rmse, 4),
            "train_mae": round(s_res.train_mae, 4),
            "test_mae": round(s_res.test_mae, 4),
            "test_r2": round(s_res.test_r2, 4),
            "test_r2_weighted": round(s_res.test_r2_weighted, 4),
        }

        ts_path = SYNTHESIS_DATA_DIR / "perfume_synthesis_sensor_time_series.csv"
        env_path = SYNTHESIS_DATA_DIR / "perfume_synthesis_environmental_data.csv"
        if ts_path.exists() and env_path.exists():
            plots.append(
                plot_synthesis_dynamics(
                    pd.read_csv(ts_path),
                    pd.read_csv(env_path),
                    output_path=plots_dir / "synthesis_time_series.png",
                )
            )

    out: dict[str, object] = {
        "uci_train_fit": {
            "mse": round(result.metrics.mse, 6),
            "rmse": round(result.metrics.rmse, 6),
            "mae": round(result.metrics.mae, 6),
            "r2_overall": round(result.metrics.r2_overall, 6),
            "r2_weighted": round(result.metrics.r2_weighted, 6),
        },
        "generated_plots": [str(p) for p in plots],
    }
    if loocv_metrics is not None:
        out["uci_loocv"] = {
            "mse": round(loocv_metrics.mse, 6),
            "rmse": round(loocv_metrics.rmse, 6),
            "mae": round(loocv_metrics.mae, 6),
            "r2_overall": round(loocv_metrics.r2_overall, 6),
            "r2_weighted": round(loocv_metrics.r2_weighted, 6),
        }
    if sensor_summary is not None:
        out["sensor_array_metrics"] = sensor_summary

    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="digital-scent",
        description="Digital Scent Reproduction System CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-data", help="Generate synthetic fragrance CSV datasets")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--n-series", type=int, default=50)
    p_gen.add_argument("--n-training", type=int, default=200)
    p_gen.add_argument("--n-env", type=int, default=100)
    p_gen.add_argument("--output-dir", default=str(SYNTHESIS_DATA_DIR))
    p_gen.set_defaults(func=_cmd_generate_data)

    p_tuci = sub.add_parser("train-uci", help="Train PyTorch PCA+MLP on UCI Perfume Dataset")
    p_tuci.add_argument("--dataset", default=str(RAW_DATA_DIR / "perfume_data.xlsx"))
    p_tuci.add_argument("--artifact-dir", default=str(ARTIFACTS_DIR / "uci_pca_mlp"))
    p_tuci.add_argument("--epochs", type=int, default=500)
    p_tuci.add_argument("--batch-size", type=int, default=8)
    p_tuci.add_argument("--seed", type=int, default=42)
    p_tuci.add_argument("--loocv", action="store_true")
    p_tuci.add_argument("--download", action="store_true")
    p_tuci.set_defaults(func=_cmd_train_uci)

    p_pred = sub.add_parser("predict-uci", help="Predict 25-cartridge recipe from OMX-GR readings")
    p_pred.add_argument("--artifact-dir", default=str(ARTIFACTS_DIR / "uci_pca_mlp"))
    p_pred.add_argument("--perfume", default="ajayeb")
    p_pred.add_argument("--readings", default=None, help="28 comma-separated readings")
    p_pred.add_argument("--max-dose-ml", type=float, default=2.0)
    p_pred.add_argument("--seed", type=int, default=42)
    p_pred.add_argument("--auto-train", action="store_true")
    p_pred.add_argument("--download", action="store_true")
    p_pred.add_argument("--dispense", action="store_true")
    p_pred.add_argument("--live", action="store_true", help="Send packet over serial instead of dry-run")
    p_pred.add_argument("--port", default=None)
    p_pred.set_defaults(func=_cmd_predict_uci)

    p_tsens = sub.add_parser("train-sensor", help="Train 9-sensor array formulation predictor")
    p_tsens.add_argument("--dataset", default=str(RAW_DATA_DIR / "perfume_dataset_1000_with_sensors.csv"))
    p_tsens.add_argument("--artifact-dir", default=str(ARTIFACTS_DIR / "sensor_array"))
    p_tsens.add_argument("--backend", choices=["pytorch", "keras", "sklearn"], default="pytorch")
    p_tsens.add_argument("--epochs", type=int, default=200)
    p_tsens.add_argument("--batch-size", type=int, default=32)
    p_tsens.add_argument("--seed", type=int, default=42)
    p_tsens.set_defaults(func=_cmd_train_sensor)

    p_eval = sub.add_parser("evaluate", help="Train models and generate diagnostic plots")
    p_eval.add_argument("--artifact-dir", default=str(ARTIFACTS_DIR / "uci_pca_mlp"))
    p_eval.add_argument("--plots-dir", default=str(DOCS_IMAGES_DIR))
    p_eval.add_argument("--epochs", type=int, default=500)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--loocv", action="store_true")
    p_eval.add_argument("--all-tracks", action="store_true")
    p_eval.add_argument("--download", action="store_true")
    p_eval.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
