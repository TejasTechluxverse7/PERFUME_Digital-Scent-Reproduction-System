"""PyTorch PCA + MLP digital scent reproduction model (28 OMX-GR readings -> 25 cartridges)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from digital_scent.config import (
    CARTRIDGE_DISPLAY_NAMES,
    NUM_CARTRIDGES,
    UCI_NUM_READINGS,
    UCI_PCA_COMPONENTS,
)


@dataclass(frozen=True)
class RegressionMetrics:
    """Evaluation metrics for multi-output cartridge volume regression."""

    mse: float
    rmse: float
    mae: float
    r2_overall: float
    r2_weighted: float


@dataclass(frozen=True)
class TrainingResult:
    """Outputs and diagnostics from training PCAMLPReproducer."""

    metrics: RegressionMetrics
    loss_history: list[float]
    explained_variance_ratio: list[float]


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    """Compute MSE, RMSE, MAE, pooled R^2, and variance-weighted multi-output R^2."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2_pooled = float(r2_score(y_true.reshape(-1), y_pred.reshape(-1)))
    r2_weighted = float(r2_score(y_true, y_pred, multioutput="variance_weighted"))
    return RegressionMetrics(
        mse=mse,
        rmse=rmse,
        mae=mae,
        r2_overall=r2_pooled,
        r2_weighted=r2_weighted,
    )


class PerfumeReproducerNet(nn.Module):
    """Multi-Layer Perceptron mapping 9 PCA features to 25 normalized cartridge volumes."""

    def __init__(
        self,
        in_features: int = UCI_PCA_COMPONENTS,
        out_features: int = NUM_CARTRIDGES,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, out_features),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PCAMLPReproducer:
    """End-to-end MinMaxScaler + PCA + PyTorch MLP pipeline for scent reproduction."""

    def __init__(
        self,
        n_components: int = UCI_PCA_COMPONENTS,
        n_outputs: int = NUM_CARTRIDGES,
        dropout: float = 0.3,
        learning_rate: float = 1e-3,
        whiten: bool = True,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.n_components = n_components
        self.n_outputs = n_outputs
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.whiten = whiten
        self.seed = seed
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._seed_everything()
        self.scaler_x = MinMaxScaler()
        self.pca = PCA(n_components=n_components, whiten=whiten, random_state=seed)
        self.model = PerfumeReproducerNet(
            in_features=n_components,
            out_features=n_outputs,
            dropout=dropout,
        ).to(self.device)
        self.loss_history: list[float] = []
        self._is_fitted = False

    def _seed_everything(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    @staticmethod
    def _validate_inputs(X_raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(X_raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != UCI_NUM_READINGS:
            raise ValueError(
                f"Expected shape (N, {UCI_NUM_READINGS}) for raw sensor readings, got {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("Sensor input array contains NaN or Inf values.")
        return arr

    def fit(
        self,
        X_raw: np.ndarray,
        y_recipes: np.ndarray,
        epochs: int = 500,
        batch_size: int = 8,
    ) -> TrainingResult:
        """Fit MinMaxScaler, PCA projection, and PyTorch MLP weights."""
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        X_arr = self._validate_inputs(X_raw)
        y_arr = np.asarray(y_recipes, dtype=np.float32)
        if y_arr.ndim != 2 or y_arr.shape[0] != X_arr.shape[0] or y_arr.shape[1] != self.n_outputs:
            raise ValueError(
                f"Expected y_recipes shape ({X_arr.shape[0]}, {self.n_outputs}), got {y_arr.shape}."
            )

        self._seed_everything()

        effective_components = min(self.n_components, X_arr.shape[0], X_arr.shape[1])
        self.n_components = effective_components
        self.pca = PCA(
            n_components=effective_components,
            whiten=self.whiten,
            random_state=self.seed,
        )
        self.model = PerfumeReproducerNet(
            in_features=effective_components,
            out_features=self.n_outputs,
            dropout=self.dropout,
        ).to(self.device)

        X_norm = self.scaler_x.fit_transform(X_arr)
        X_pca = self.pca.fit_transform(X_norm).astype(np.float32)

        dataset = TensorDataset(
            torch.from_numpy(X_pca),
            torch.from_numpy(y_arr),
        )
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        self.loss_history = []
        self.model.train()
        for _ in range(epochs):
            epoch_loss = 0.0
            total_items = 0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                pred = self.model(batch_x)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * batch_x.size(0)
                total_items += batch_x.size(0)
            self.loss_history.append(epoch_loss / max(1, total_items))

        self._is_fitted = True
        metrics = self.evaluate(X_arr, y_arr)
        return TrainingResult(
            metrics=metrics,
            loss_history=list(self.loss_history),
            explained_variance_ratio=[float(v) for v in self.pca.explained_variance_ratio_],
        )

    def transform(self, X_raw: np.ndarray) -> np.ndarray:
        """Normalize and project 28-channel sensor data to PCA feature space."""
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted yet. Call fit() or load() first.")
        X_arr = self._validate_inputs(X_raw)
        X_norm = self.scaler_x.transform(X_arr)
        return self.pca.transform(X_norm).astype(np.float32)

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        """Predict normalized [0, 1] cartridge dispense ratios in eval mode."""
        X_pca = self.transform(X_raw)
        self.model.eval()
        with torch.inference_mode():
            tensor_x = torch.from_numpy(X_pca).to(self.device)
            outputs = self.model(tensor_x).cpu().numpy()
        return np.clip(outputs, 0.0, 1.0).astype(np.float32)

    def predict_one(
        self,
        sensor_28_values: Sequence[float] | np.ndarray,
        max_dose_ml: float = 1.0,
    ) -> dict[str, float]:
        """Predict per-cartridge dispense volumes (mL) for a single 28-reading sample."""
        if max_dose_ml <= 0:
            raise ValueError("max_dose_ml must be positive.")
        vec = np.asarray(sensor_28_values, dtype=np.float32).reshape(1, -1)
        ratios = self.predict(vec)[0]
        volumes = ratios * float(max_dose_ml)
        return {
            name: float(vol)
            for name, vol in zip(CARTRIDGE_DISPLAY_NAMES, volumes)
        }

    def evaluate(self, X_raw: np.ndarray, y_recipes: np.ndarray) -> RegressionMetrics:
        """Evaluate predictions against ground-truth target recipes."""
        preds = self.predict(X_raw)
        y_arr = np.asarray(y_recipes, dtype=np.float32)
        return compute_regression_metrics(y_arr, preds)

    @classmethod
    def cross_validate_loocv(
        cls,
        X_raw: np.ndarray,
        y_recipes: np.ndarray,
        epochs: int = 300,
        batch_size: int = 8,
        seed: int = 42,
    ) -> tuple[RegressionMetrics, np.ndarray]:
        """Run Leave-One-Out Cross-Validation to measure true out-of-sample generalization."""
        X_arr = cls._validate_inputs(X_raw)
        y_arr = np.asarray(y_recipes, dtype=np.float32)
        n_samples = X_arr.shape[0]
        oof_preds = np.zeros_like(y_arr)

        for idx in range(n_samples):
            mask = np.ones(n_samples, dtype=bool)
            mask[idx] = False
            fold_model = cls(seed=seed + idx)
            fold_model.fit(X_arr[mask], y_arr[mask], epochs=epochs, batch_size=batch_size)
            oof_preds[idx] = fold_model.predict(X_arr[idx : idx + 1])[0]

        return compute_regression_metrics(y_arr, oof_preds), oof_preds

    def save(self, directory: Path) -> Path:
        """Persist PyTorch weights, sklearn preprocessors, and configuration cleanly."""
        if not self._is_fitted:
            raise RuntimeError("Cannot save an unfitted model.")
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), target / "pca_mlp_weights.pth")
        joblib.dump(self.scaler_x, target / "scaler_x.joblib")
        joblib.dump(self.pca, target / "pca.joblib")
        meta = {
            "n_components": self.n_components,
            "n_outputs": self.n_outputs,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "whiten": self.whiten,
            "seed": self.seed,
            "loss_history": self.loss_history,
        }
        (target / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, directory: Path, device: str | None = None) -> "PCAMLPReproducer":
        """Restore a persisted PCAMLPReproducer pipeline."""
        source = Path(directory)
        meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
        instance = cls(
            n_components=int(meta["n_components"]),
            n_outputs=int(meta["n_outputs"]),
            dropout=float(meta["dropout"]),
            learning_rate=float(meta["learning_rate"]),
            whiten=bool(meta.get("whiten", False)),
            seed=int(meta["seed"]),
            device=device,
        )
        instance.scaler_x = joblib.load(source / "scaler_x.joblib")
        instance.pca = joblib.load(source / "pca.joblib")
        state_dict = torch.load(
            source / "pca_mlp_weights.pth",
            map_location=instance.device,
            weights_only=True,
        )
        instance.model.load_state_dict(state_dict)
        instance.model.eval()
        instance.loss_history = [float(v) for v in meta.get("loss_history", [])]
        instance._is_fitted = True
        return instance
