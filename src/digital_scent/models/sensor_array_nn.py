"""9-sensor array neural formulation predictor (MQ/VOC/Environmental -> 25 mL volumes)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from digital_scent.config import (
    CARTRIDGE_TARGET_COLUMNS,
    RAW_DATA_DIR,
    SENSOR_ARRAY_COLUMNS,
    SENSOR_ARRAY_DATASET_FILENAME,
)


@dataclass(frozen=True)
class SensorArrayTrainingResult:
    """Evaluation summary from training SensorArrayFormulationPredictor."""

    backend: str
    train_rmse: float
    test_rmse: float
    train_mae: float
    test_mae: float
    test_r2: float
    test_r2_weighted: float
    epochs_ran: int


class SensorArrayMLP(nn.Module):
    """PyTorch MLP matching the 9-to-25 deep formulation architecture."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SensorArrayFormulationPredictor:
    """Predicts 25 fragrance cartridge volumes (mL) from 9 gas/environmental sensor readings."""

    def __init__(
        self,
        backend: Literal["pytorch", "keras", "sklearn"] = "pytorch",
        random_state: int = 42,
    ) -> None:
        if backend not in ("pytorch", "keras", "sklearn"):
            raise ValueError(
                f"Unsupported backend '{backend}'. Choose 'pytorch', 'keras', or 'sklearn'."
            )
        self.backend = backend
        self.random_state = random_state
        self.feature_columns: tuple[str, ...] = SENSOR_ARRAY_COLUMNS
        self.target_columns: tuple[str, ...] = CARTRIDGE_TARGET_COLUMNS
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.model: object | None = None
        self.history: dict[str, list[float]] | None = None

    def load_and_preprocess_data(
        self,
        file_path: Path | str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Load and validate sensor features and 25 ingredient targets from CSV."""
        csv_path = Path(file_path) if file_path else (RAW_DATA_DIR / SENSOR_ARRAY_DATASET_FILENAME)
        if not csv_path.exists():
            raise FileNotFoundError(f"Sensor array dataset not found at '{csv_path}'.")

        df = pd.read_csv(csv_path)
        missing_cols = [
            col for col in (*self.feature_columns, *self.target_columns) if col not in df.columns
        ]
        if missing_cols:
            raise ValueError(f"Dataset '{csv_path}' is missing required columns: {missing_cols}")

        X = df.loc[:, list(self.feature_columns)].to_numpy(dtype=np.float32)
        y = df.loc[:, list(self.target_columns)].to_numpy(dtype=np.float32)
        return X, y, df

    def _build_keras_model(self, input_dim: int) -> object:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers

        tf.keras.utils.set_random_seed(self.random_state)
        model = keras.Sequential(
            [
                keras.Input(shape=(input_dim,)),
                layers.Dense(256, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(512, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.4),
                layers.Dense(256, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(128, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.2),
                layers.Dense(len(self.target_columns), activation="linear"),
            ]
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="mse",
            metrics=["mae", "mse"],
        )
        return model

    def _train_pytorch(
        self,
        X_train_scaled: np.ndarray,
        y_train_scaled: np.ndarray,
        X_test_scaled: np.ndarray,
        y_test_scaled: np.ndarray,
        epochs: int,
        batch_size: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SensorArrayMLP(X_train_scaled.shape[1], y_train_scaled.shape[1]).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-7
        )
        criterion = nn.MSELoss()

        ds = TensorDataset(
            torch.from_numpy(X_train_scaled.astype(np.float32)),
            torch.from_numpy(y_train_scaled.astype(np.float32)),
        )
        generator = torch.Generator().manual_seed(self.random_state)
        # Drop last only if a trailing batch would have size 1 (BatchNorm1d requires >= 2)
        drop_last = len(ds) > batch_size and (len(ds) % batch_size == 1)
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=True, drop_last=drop_last, generator=generator
        )

        x_val_t = torch.from_numpy(X_test_scaled.astype(np.float32)).to(device)
        y_val_t = torch.from_numpy(y_test_scaled.astype(np.float32)).to(device)

        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        train_losses: list[float] = []
        val_losses: list[float] = []

        for _ in range(epochs):
            model.train()
            epoch_loss = 0.0
            total = 0
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * bx.size(0)
                total += bx.size(0)

            model.eval()
            with torch.inference_mode():
                val_loss = float(criterion(model(x_val_t), y_val_t).item())

            train_losses.append(epoch_loss / max(1, total))
            val_losses.append(val_loss)
            scheduler.step(val_loss)

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= 20:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self.model = model
        self.history = {"loss": train_losses, "val_loss": val_losses}

        with torch.inference_mode():
            train_pred = model(
                torch.from_numpy(X_train_scaled.astype(np.float32)).to(device)
            ).cpu().numpy()
            test_pred = model(x_val_t).cpu().numpy()
        return train_pred, test_pred, len(train_losses)

    def train(
        self,
        file_path: Path | str | None = None,
        test_size: float = 0.2,
        epochs: int = 200,
        batch_size: int = 32,
        verbose: int = 0,
    ) -> tuple[SensorArrayTrainingResult, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Train and evaluate the formulation predictor on a reproducible train/test split."""
        X, y, _ = self.load_and_preprocess_data(file_path=file_path)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )

        X_train_scaled = self.scaler_x.fit_transform(X_train)
        X_test_scaled = self.scaler_x.transform(X_test)
        y_train_scaled = self.scaler_y.fit_transform(y_train)
        y_test_scaled = self.scaler_y.transform(y_test)

        if self.backend == "pytorch":
            train_pred_scaled, test_pred_scaled, epochs_ran = self._train_pytorch(
                X_train_scaled, y_train_scaled, X_test_scaled, y_test_scaled, epochs, batch_size
            )
        elif self.backend == "keras":
            from tensorflow import keras

            model = self._build_keras_model(X_train_scaled.shape[1])
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=20, restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=10, min_lr=1e-7
                ),
            ]
            keras_history = model.fit(
                X_train_scaled,
                y_train_scaled,
                validation_data=(X_test_scaled, y_test_scaled),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=verbose,
            )
            self.model = model
            self.history = {
                k: [float(v) for v in vals] for k, vals in keras_history.history.items()
            }
            epochs_ran = len(self.history.get("loss", []))
            train_pred_scaled = model.predict(X_train_scaled, verbose=0)
            test_pred_scaled = model.predict(X_test_scaled, verbose=0)
        else:
            mlp = MLPRegressor(
                hidden_layer_sizes=(128, 64),
                max_iter=epochs,
                random_state=self.random_state,
                early_stopping=True,
                n_iter_no_change=15,
            )
            mlp.fit(X_train_scaled, y_train_scaled)
            self.model = mlp
            self.history = {"loss": [float(v) for v in mlp.loss_curve_]}
            epochs_ran = int(mlp.n_iter_)
            train_pred_scaled = mlp.predict(X_train_scaled)
            test_pred_scaled = mlp.predict(X_test_scaled)

        train_preds = np.clip(self.scaler_y.inverse_transform(train_pred_scaled), 0.0, None)
        test_preds = np.clip(self.scaler_y.inverse_transform(test_pred_scaled), 0.0, None)

        result = SensorArrayTrainingResult(
            backend=self.backend,
            train_rmse=float(np.sqrt(mean_squared_error(y_train, train_preds))),
            test_rmse=float(np.sqrt(mean_squared_error(y_test, test_preds))),
            train_mae=float(mean_absolute_error(y_train, train_preds)),
            test_mae=float(mean_absolute_error(y_test, test_preds)),
            test_r2=float(r2_score(y_test.reshape(-1), test_preds.reshape(-1))),
            test_r2_weighted=float(r2_score(y_test, test_preds, multioutput="variance_weighted")),
            epochs_ran=epochs_ran,
        )
        return result, (X_test, y_test, test_preds)

    def predict_formulation(
        self,
        sensor_data: Sequence[float] | pd.Series | np.ndarray,
        normalize_total_ml: float | None = None,
    ) -> dict[str, float]:
        """Predict non-negative ingredient volumes (mL) for a single 9-sensor vector."""
        if self.model is None:
            raise RuntimeError("Model has not been trained or loaded yet.")

        arr = np.asarray(sensor_data, dtype=np.float32).reshape(1, -1)
        if arr.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"Expected {len(self.feature_columns)} sensor readings, got {arr.shape[1]}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("Sensor input contains NaN or Inf values.")

        scaled_x = self.scaler_x.transform(arr)
        if self.backend == "pytorch":
            assert isinstance(self.model, SensorArrayMLP)
            self.model.eval()
            device = next(self.model.parameters()).device
            with torch.inference_mode():
                pred_scaled = self.model(
                    torch.from_numpy(scaled_x.astype(np.float32)).to(device)
                ).cpu().numpy()
        elif self.backend == "keras":
            pred_scaled = self.model.predict(scaled_x, verbose=0)  # type: ignore[attr-defined]
        else:
            pred_scaled = self.model.predict(scaled_x)  # type: ignore[attr-defined]

        volumes = np.clip(self.scaler_y.inverse_transform(pred_scaled)[0], 0.0, None)
        if normalize_total_ml is not None:
            if normalize_total_ml <= 0:
                raise ValueError("normalize_total_ml must be positive.")
            total = float(volumes.sum())
            if total > 0:
                volumes = volumes * (float(normalize_total_ml) / total)

        return {
            col: float(val)
            for col, val in zip(self.target_columns, volumes)
        }

    def save(self, directory: Path) -> Path:
        """Persist trained predictor artifacts to disk."""
        if self.model is None:
            raise RuntimeError("Cannot save an untrained predictor.")
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler_x, target / "scaler_x.joblib")
        joblib.dump(self.scaler_y, target / "scaler_y.joblib")
        if self.backend == "pytorch":
            assert isinstance(self.model, SensorArrayMLP)
            torch.save(self.model.state_dict(), target / "sensor_array_weights.pth")
        elif self.backend == "keras":
            self.model.save(target / "sensor_array_model.keras")  # type: ignore[attr-defined]
        else:
            joblib.dump(self.model, target / "sensor_array_model.joblib")
        meta = {
            "backend": self.backend,
            "random_state": self.random_state,
            "feature_columns": list(self.feature_columns),
            "target_columns": list(self.target_columns),
        }
        (target / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, directory: Path) -> "SensorArrayFormulationPredictor":
        """Restore a persisted SensorArrayFormulationPredictor from disk."""
        source = Path(directory)
        meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
        instance = cls(
            backend=meta["backend"],
            random_state=int(meta["random_state"]),
        )
        instance.scaler_x = joblib.load(source / "scaler_x.joblib")
        instance.scaler_y = joblib.load(source / "scaler_y.joblib")
        if instance.backend == "pytorch":
            model = SensorArrayMLP(
                len(instance.feature_columns),
                len(instance.target_columns),
            )
            state_dict = torch.load(
                source / "sensor_array_weights.pth",
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state_dict)
            model.eval()
            instance.model = model
        elif instance.backend == "keras":
            from tensorflow import keras

            instance.model = keras.models.load_model(source / "sensor_array_model.keras")
        else:
            instance.model = joblib.load(source / "sensor_array_model.joblib")
        return instance
