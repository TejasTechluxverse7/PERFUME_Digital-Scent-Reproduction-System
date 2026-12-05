"""Reproducible synthetic fragrance, time-series, and actuator dataset generator."""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from digital_scent.config import SYNTHESIS_DATA_DIR

BASE_FRAGRANCES: dict[str, dict[str, str | float]] = {
    "rose": {"category": "floral", "intensity": 0.8, "volatility": 0.7},
    "jasmine": {"category": "floral", "intensity": 0.9, "volatility": 0.8},
    "sandalwood": {"category": "woody", "intensity": 0.6, "volatility": 0.4},
    "citrus": {"category": "fresh", "intensity": 0.9, "volatility": 0.9},
    "vanilla": {"category": "sweet", "intensity": 0.5, "volatility": 0.5},
    "musk": {"category": "animalic", "intensity": 0.7, "volatility": 0.6},
    "patchouli": {"category": "earthy", "intensity": 0.8, "volatility": 0.5},
    "lavender": {"category": "herbal", "intensity": 0.7, "volatility": 0.7},
    "amber": {"category": "resinous", "intensity": 0.6, "volatility": 0.4},
    "oud": {"category": "woody", "intensity": 0.9, "volatility": 0.3},
}

BASE_SENSOR_PROFILES: dict[str, dict[str, int]] = {
    "floral": {"mq3": 630, "mq135": 650, "mq138": 450, "mq2": 380, "mq9": 458},
    "woody": {"mq3": 485, "mq135": 600, "mq138": 690, "mq2": 413, "mq9": 500},
    "fresh": {"mq3": 710, "mq135": 650, "mq138": 350, "mq2": 520, "mq9": 610},
    "sweet": {"mq3": 580, "mq135": 490, "mq138": 550, "mq2": 295, "mq9": 380},
    "animalic": {"mq3": 465, "mq135": 680, "mq138": 720, "mq2": 410, "mq9": 530},
    "earthy": {"mq3": 520, "mq135": 740, "mq138": 650, "mq2": 480, "mq9": 570},
    "herbal": {"mq3": 590, "mq135": 530, "mq138": 390, "mq2": 335, "mq9": 425},
    "resinous": {"mq3": 510, "mq135": 570, "mq138": 610, "mq2": 365, "mq9": 455},
}

DEFAULT_PERFUME_RECIPES: dict[str, dict[str, float]] = {
    "floral_elegance": {"rose": 0.4, "jasmine": 0.3, "sandalwood": 0.2, "vanilla": 0.1},
    "citrus_splash": {"rose": 0.1, "jasmine": 0.1, "sandalwood": 0.1, "citrus": 0.5, "vanilla": 0.1, "musk": 0.1},
    "woody_musk": {"sandalwood": 0.4, "vanilla": 0.1, "musk": 0.3, "patchouli": 0.2},
    "oriental_dream": {"rose": 0.2, "jasmine": 0.2, "sandalwood": 0.3, "vanilla": 0.2, "musk": 0.1},
    "fresh_garden": {"rose": 0.3, "jasmine": 0.2, "citrus": 0.3, "lavender": 0.2},
    "deep_forest": {"sandalwood": 0.5, "patchouli": 0.2, "musk": 0.3},
    "summer_breeze": {"citrus": 0.4, "lavender": 0.3, "vanilla": 0.2, "amber": 0.1},
    "nocturnal_mystery": {"musk": 0.4, "oud": 0.3, "vanilla": 0.2, "amber": 0.1},
}

ENVIRONMENTAL_REGIMES: tuple[dict[str, object], ...] = (
    {"temp_range": (22.0, 24.0), "hum_range": (45.0, 50.0), "label": "ideal"},
    {"temp_range": (25.0, 30.0), "hum_range": (60.0, 80.0), "label": "hot_humid"},
    {"temp_range": (18.0, 20.0), "hum_range": (30.0, 40.0), "label": "cool_dry"},
    {"temp_range": (20.0, 22.0), "hum_range": (50.0, 60.0), "label": "normal"},
    {"temp_range": (15.0, 18.0), "hum_range": (25.0, 35.0), "label": "cold_dry"},
)


class PerfumeSynthesisGenerator:
    """Generates isolated, deterministic synthetic datasets for fragrance synthesis experiments."""

    def __init__(self, random_seed: int = 42) -> None:
        self.random_seed = random_seed
        self._rng = np.random.default_rng(random_seed)
        self._py_rng = random.Random(random_seed)
        self.base_fragrances = BASE_FRAGRANCES
        self.perfume_recipes = DEFAULT_PERFUME_RECIPES

    def generate_base_fragrances_dataset(self) -> pd.DataFrame:
        """Generate the 10-row base fragrance sensor signature table."""
        rows: list[dict[str, object]] = []
        for fragrance_id, (fragrance, props) in enumerate(self.base_fragrances.items(), start=1):
            category = str(props["category"])
            intensity = float(props["intensity"])
            base_profile = BASE_SENSOR_PROFILES[category]
            rows.append(
                {
                    "fragrance_id": fragrance_id,
                    "fragrance_name": fragrance,
                    "category": category,
                    "intensity": intensity,
                    "volatility": float(props["volatility"]),
                    "mq3": int(base_profile["mq3"] + self._rng.integers(-20, 20)),
                    "mq135": int(base_profile["mq135"] + self._rng.integers(-25, 25)),
                    "mq138": int(base_profile["mq138"] + self._rng.integers(-20, 20)),
                    "mq2": int(base_profile["mq2"] + self._rng.integers(-15, 15)),
                    "mq9": int(base_profile["mq9"] + self._rng.integers(-20, 20)),
                    "ccs811_voc": int(1000 + intensity * 800 + self._rng.integers(-50, 50)),
                    "ccs811_eco2": int(500 + intensity * 400 + self._rng.integers(-30, 30)),
                    "bme688_voc": int(900 + intensity * 700 + self._rng.integers(-40, 40)),
                    "bme688_temp": round(23.0 + float(self._rng.uniform(-0.5, 0.5)), 4),
                    "bme688_humidity": round(45.0 + float(self._rng.uniform(-2.0, 2.0)), 4),
                }
            )
        return pd.DataFrame(rows)

    def generate_perfume_mixtures_dataset(self, base_df: pd.DataFrame) -> pd.DataFrame:
        """Generate blended sensor responses for the 8 predefined perfume recipes."""
        rows: list[dict[str, object]] = []
        base_names = list(self.base_fragrances.keys())
        base_lookup = {row["fragrance_name"]: row for _, row in base_df.iterrows()}
        sensor_cols = ["mq3", "mq135", "mq138", "mq2", "mq9", "ccs811_voc", "ccs811_eco2"]

        for offset, (perfume_name, recipe) in enumerate(self.perfume_recipes.items()):
            sensor_readings = {sensor: 0.0 for sensor in sensor_cols}
            for fragrance, ratio in recipe.items():
                for sensor in sensor_cols:
                    sensor_readings[sensor] += float(base_lookup[fragrance][sensor]) * ratio

            interaction_factor = 1.0 + 0.1 * len(recipe)
            noise = self._rng.normal(0.0, 15.0, len(sensor_cols))
            final_readings = {
                sensor: max(0, int(sensor_readings[sensor] * interaction_factor + noise[i]))
                for i, sensor in enumerate(sensor_cols)
            }
            rows.append(
                {
                    "perfume_id": 101 + offset,
                    "perfume_name": perfume_name,
                    **{f"{frag}_ratio": recipe.get(frag, 0.0) for frag in base_names},
                    **final_readings,
                }
            )
        return pd.DataFrame(rows)

    def generate_sensor_time_series_dataset(
        self, mixtures_df: pd.DataFrame, n_series: int = 50
    ) -> pd.DataFrame:
        """Generate 60-second evaporation/decay curves at 2-second intervals."""
        rows: list[dict[str, object]] = []
        base_time = datetime(2024, 1, 15, 10, 0, 0)
        perfume_ids = mixtures_df["perfume_id"].tolist()
        baselines = {row["perfume_id"]: row for _, row in mixtures_df.iterrows()}

        for series_idx in range(n_series):
            perfume_id = self._py_rng.choice(perfume_ids)
            baseline = baselines[perfume_id]
            for time_sec in range(0, 61, 2):
                progress = min(time_sec / 10.0, 1.0)
                decay = max(0.0, 1.0 - max(0, time_sec - 10) / 50.0)
                intensity = round(progress if time_sec <= 10 else decay, 4)
                fan_speed = 255 if time_sec <= 5 else 128 if time_sec <= 15 else 0
                noise = float(self._rng.normal(0.0, 10.0))

                rows.append(
                    {
                        "series_id": series_idx + 1,
                        "timestamp": (
                            base_time + timedelta(minutes=series_idx * 2, seconds=time_sec)
                        ).strftime("%Y-%m-%d %H:%M:%S"),
                        "perfume_id": int(perfume_id),
                        "time_sec": time_sec,
                        "mq3": max(0, int(float(baseline["mq3"]) * intensity + noise)),
                        "mq135": max(0, int(float(baseline["mq135"]) * intensity + noise * 1.2)),
                        "mq138": max(0, int(float(baseline["mq138"]) * intensity + noise * 0.8)),
                        "mq2": max(0, int(float(baseline["mq2"]) * intensity + noise)),
                        "mq9": max(0, int(float(baseline["mq9"]) * intensity + noise)),
                        "ccs811_voc": max(0, int(float(baseline["ccs811_voc"]) * intensity + noise * 2.0)),
                        "ccs811_eco2": max(0, int(float(baseline["ccs811_eco2"]) * intensity + noise * 1.5)),
                        "fan_speed": fan_speed,
                        "intensity_factor": intensity,
                    }
                )
        return pd.DataFrame(rows)

    def generate_training_data_dataset(
        self, mixtures_df: pd.DataFrame, n_samples: int = 200
    ) -> pd.DataFrame:
        """Generate PWM actuation and peak sensor training pairs."""
        rows: list[dict[str, object]] = []
        base_names = list(self.base_fragrances.keys())

        for sample_id in range(1, n_samples + 1):
            if float(self._rng.random()) < 0.7:
                perfume_row = mixtures_df.iloc[int(self._rng.integers(0, len(mixtures_df)))]
                perfume_name = str(perfume_row["perfume_name"])
                ratios = {frag: float(perfume_row[f"{frag}_ratio"]) for frag in base_names}
            else:
                perfume_name = f"random_mix_{sample_id}"
                rand_ratios = self._rng.dirichlet(np.ones(len(base_names)) * 0.5)
                ratios = {frag: float(r) for frag, r in zip(base_names, rand_ratios)}

            pwm_values = {f"{frag}_pwm": int(ratio * 255) for frag, ratio in ratios.items()}
            sensor_readings = {
                "mq3_peak": int(300 + sum(ratios[f] * (400 if f in ("citrus", "rose") else 200) for f in base_names)),
                "mq135_peak": int(400 + sum(ratios[f] * (300 if f in ("patchouli", "musk") else 150) for f in base_names)),
                "mq138_peak": int(350 + sum(ratios[f] * (350 if f in ("musk", "sandalwood") else 100) for f in base_names)),
                "mq2_peak": int(280 + sum(ratios[f] * (250 if f in ("citrus", "jasmine") else 120) for f in base_names)),
                "mq9_peak": int(320 + sum(ratios[f] * (250 if f in ("citrus", "musk") else 130) for f in base_names)),
                "ccs811_voc_peak": int(800 + sum(ratios[f] * 600 for f in base_names)),
            }

            complexity = len([r for r in ratios.values() if r > 0.1])
            raw_score = 0.95 - (complexity * 0.02) + float(self._rng.normal(0.0, 0.03))
            success_score = round(float(np.clip(raw_score, 0.8, 0.99)), 3)

            rows.append(
                {
                    "sample_id": sample_id,
                    "target_perfume": perfume_name,
                    **pwm_values,
                    "fan_pwm": 255,
                    "dispense_time": 5000,
                    **sensor_readings,
                    "success_score": success_score,
                    "complexity": complexity,
                }
            )
        return pd.DataFrame(rows)

    def generate_environmental_data_dataset(self, n_samples: int = 100) -> pd.DataFrame:
        """Generate ambient baseline calibration data across 5 environmental regimes."""
        rows: list[dict[str, object]] = []
        base_time = datetime(2024, 1, 15, 9, 0, 0)
        for sample_id in range(1, n_samples + 1):
            cond = self._py_rng.choice(ENVIRONMENTAL_REGIMES)
            temp_range = cond["temp_range"]  # type: ignore[index]
            hum_range = cond["hum_range"]  # type: ignore[index]
            temp = float(self._rng.uniform(*temp_range))  # type: ignore[arg-type]
            humidity = float(self._rng.uniform(*hum_range))  # type: ignore[arg-type]
            pressure = 1013.0 + float(self._rng.uniform(-5.0, 5.0))

            temp_factor = temp / 23.0
            hum_factor = humidity / 50.0
            rows.append(
                {
                    "sample_id": sample_id,
                    "temperature": round(temp, 1),
                    "humidity": round(humidity, 1),
                    "air_pressure": round(pressure, 1),
                    "mq3_baseline": int(305 * (0.9 + 0.2 * temp_factor)),
                    "mq135_baseline": int(420 * (0.9 + 0.2 * hum_factor)),
                    "mq138_baseline": int(380 * (0.95 + 0.1 * temp_factor)),
                    "mq2_baseline": int(280 * (0.9 + 0.2 * hum_factor)),
                    "mq9_baseline": int(320 * (0.95 + 0.1 * temp_factor)),
                    "environment": str(cond["label"]),
                    "recording_time": (base_time + timedelta(hours=sample_id)).strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
        return pd.DataFrame(rows)

    def generate_all(
        self,
        n_series: int = 50,
        n_training_samples: int = 200,
        n_env_samples: int = 100,
    ) -> dict[str, pd.DataFrame]:
        """Generate all six linked synthesis datasets."""
        base_df = self.generate_base_fragrances_dataset()
        mixtures_df = self.generate_perfume_mixtures_dataset(base_df)
        time_series_df = self.generate_sensor_time_series_dataset(mixtures_df, n_series=n_series)
        training_df = self.generate_training_data_dataset(mixtures_df, n_samples=n_training_samples)
        environmental_df = self.generate_environmental_data_dataset(n_samples=n_env_samples)

        ts_agg = (
            time_series_df.groupby("perfume_id", as_index=False)
            .agg(
                mq3_ts_max=("mq3", "max"),
                mq3_ts_mean=("mq3", "mean"),
                mq135_ts_max=("mq135", "max"),
                mq135_ts_mean=("mq135", "mean"),
                mq138_ts_max=("mq138", "max"),
                mq138_ts_mean=("mq138", "mean"),
            )
        )
        merged_recipes = training_df.merge(
            mixtures_df[["perfume_id", "perfume_name"]].merge(ts_agg, on="perfume_id", how="inner"),
            left_on="target_perfume",
            right_on="perfume_name",
            how="inner",
        )
        pwm_cols = [f"{frag}_pwm" for frag in self.base_fragrances]
        combined_cols = [
            "sample_id",
            "perfume_name",
            *pwm_cols,
            "mq3_peak",
            "mq135_peak",
            "mq138_peak",
            "mq2_peak",
            "mq9_peak",
            "ccs811_voc_peak",
            "mq3_ts_max",
            "mq3_ts_mean",
            "mq135_ts_max",
            "mq135_ts_mean",
            "mq138_ts_max",
            "mq138_ts_mean",
            "success_score",
            "complexity",
            "dispense_time",
            "fan_pwm",
        ]
        combined_df = merged_recipes[combined_cols].copy()

        return {
            "base_fragrances": base_df,
            "perfume_mixtures": mixtures_df,
            "sensor_time_series": time_series_df,
            "training_data": training_df,
            "environmental_data": environmental_df,
            "combined_training": combined_df,
        }

    @staticmethod
    def save_datasets(
        datasets: Mapping[str, pd.DataFrame],
        output_dir: Path | None = None,
        file_prefix: str = "perfume_synthesis",
    ) -> list[Path]:
        """Write generated synthesis DataFrames to CSV files and return their paths."""
        target_dir = output_dir or SYNTHESIS_DATA_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for name, df in datasets.items():
            out_path = target_dir / f"{file_prefix}_{name}.csv"
            df.to_csv(out_path, index=False)
            written.append(out_path)
        return written
