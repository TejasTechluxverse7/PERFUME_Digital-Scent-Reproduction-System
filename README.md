# Digital Scent Reproduction System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![CI](https://github.com/TejasTechluxverse7/PERFUME_Digital-Scent-Reproduction-System/actions/workflows/ci.yml/badge.svg)](https://github.com/TejasTechluxverse7/PERFUME_Digital-Scent-Reproduction-System/actions/workflows/ci.yml)

An end-to-end **Digital Scent Reproduction ("Tele-Olfaction") System** combining electronic-nose volatile organic compound (VOC) sensing, Principal Component Analysis (PCA), PyTorch deep regression models, synthetic olfactory data generation, and a CRC-16 framed serial controller for a 25-cartridge 3-axis motorized syringe gantry (**"Fragrance Sucker"**).

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quickstart & Usage](#quickstart--usage)
- [Verified Benchmarks & Scientific Notes](#verified-benchmarks--scientific-notes)
- [Visualizations](#visualizations)
- [Hardware & Firmware](#hardware--firmware)
- [Datasets & Attribution](#datasets--attribution)
- [Authors & License](#authors--license)

---

## System Architecture

```mermaid
flowchart LR
    S["OMX-GR Odor Meter (28 x 1 Hz)<br/>or 9-Channel Gas/Env Sensor Array"] --> N["Normalization<br/>(MinMaxScaler / StandardScaler)"]
    N --> P["Whitened PCA Compression<br/>(28 -> 9 Components, 99.97% Var)"]
    P --> M["PyTorch MLP Formulation Net<br/>(9 -> 128 -> 256 -> 128 -> 25)"]
    M --> V["25 Cartridge Volumes<br/>(Normalized [0, 1] -> mL)"]
    V --> Pkt["106-Byte CRC-16 Packet<br/>(0xAA55 + Float32x25 + CRC-16)"]
    Pkt --> MCU["Arduino / ESP32 Firmware<br/>(AccelStepper X / Z / Plunger)"]
    MCU --> Mix["Mixing Beaker + Rinse + Fan"]
```

For full architectural details, data schemas, and modeling trade-offs, see [`docs/architecture.md`](docs/architecture.md) and [`docs/hardware_assembly_plan.md`](docs/hardware_assembly_plan.md).

---

## Key Features

- **UCI OMX-GR Scent-to-Formula Pipeline (`PCAMLPReproducer`)**:
  - Compresses 28 consecutive 1 Hz odor-meter readings from the UCI Perfume Dataset into 9 whitened PCA latent features retaining **99.97%** variance.
  - Predicts 25 normalized cartridge dispense volumes via a PyTorch Multi-Layer Perceptron (`9 → 128 → 256 → 128 → 25` with `ReLU`, `Dropout(0.3)`, and `Sigmoid`), deterministic `eval()` inference, and `joblib` + `state_dict` persistence.
- **9-Sensor Array Multi-Output Predictor (`SensorArrayFormulationPredictor`)**:
  - Predicts 25 base fragrance ingredient volumes (mL) across the 25-note perfumery base (`MQ-3`, `MQ-135`, `MQ-138`, `MQ-2`, `MQ-9`, `CCS811`, `BME688`, `DHT22 Temp`, `DHT22 Humidity`).
  - Supports **PyTorch** (default), **TensorFlow/Keras**, and **scikit-learn** backends with non-negative volume clamping and optional total-volume normalization.
- **Reproducible Synthetic Fragrance Suite (`PerfumeSynthesisGenerator`)**:
  - Deterministically generates six linked CSV tables covering 10 base fragrances, 8 blended recipes, 60-second evaporation time series (`>= 0` clamped), PWM actuation logs, and 5 environmental calibration regimes.
- **Safety-Critical Framed Serial Protocol & Arduino Firmware**:
  - 106-byte binary framing (`0xAA 0x55`, version `0x01`, `25 × float32`, `CRC-16/CCITT-FALSE`), micro-dosing floor (`0.05 mL`), syringe capacity bounds (`5.0 mL`), dry-run trajectory simulator, and complete `AccelStepper` C++ firmware in [`firmware/fragrance_gantry/fragrance_gantry.ino`](firmware/fragrance_gantry/fragrance_gantry.ino).

---

## Project Structure

```text
├── .github/workflows/ci.yml              # GitHub Actions CI (Python 3.10–3.12 + pytest)
├── data/
│   ├── raw/
│   │   ├── perfume_data.xlsx             # UCI Perfume Dataset (20 fragrances x 28 readings)
│   │   └── perfume_dataset_1000_with_sensors.csv
│   └── synthesis/                        # 6 linked synthetic sensor & PWM datasets
├── docs/
│   ├── architecture.md                   # Model design, schemas, and generalization analysis
│   ├── hardware_assembly_plan.md         # BOM, pinout table, wiring, and packet spec
│   ├── images/                           # Reproducibly generated evaluation charts
│   └── reference/                        # Project report PDF, BOM PDF, assembly PDF, PPTX
├── firmware/
│   └── fragrance_gantry/
│       └── fragrance_gantry.ino          # Complete 3-axis AccelStepper gantry firmware
├── notebooks/
│   ├── 01_dataset_generation.ipynb       # Synthetic dataset generation notebook
│   ├── 02_sensor_array_predictor.ipynb   # 9-sensor array regression notebook
│   └── 03_uci_pca_mlp_reproducer.ipynb   # UCI PCA+MLP training & dry-run notebook
├── scripts/
│   ├── activate_local_env.ps1            # PowerShell local cache/temp/pip isolation helper
│   ├── activate_local_env.sh             # Bash local cache/temp/pip isolation helper
│   └── fetch_uci_dataset.py              # UCI dataset downloader with SHA-256 verification
├── .pip/
│   └── pip.ini                           # Project-local pip cache & build directory config
├── src/digital_scent/
│   ├── config.py                         # Paths, 25-note taxonomy, HardwareConfig
│   ├── cli.py                            # CLI entrypoint (`digital-scent`)
│   ├── data/                             # `uci_loader.py`, `synthesis_generator.py`
│   ├── models/                           # `pca_mlp.py`, `sensor_array_nn.py`
│   ├── hardware/                         # `protocol.py`, `controller.py`
│   └── evaluation/                       # `plotting.py`
├── tests/                                # Unit, protocol, and CLI integration tests
├── LICENSE                               # GNU General Public License v3.0
├── pyproject.toml                        # Packaging, pytest, and ruff configuration
└── requirements.txt                      # Runtime dependencies
```

---

## Installation

### Prerequisites
- Python **3.10+** (tested on Python 3.12 / 3.13)
- `pip` (and optionally a virtual environment)

### Setup (Project-Local Storage & Caches)

All caches, temporary files, virtual environments, and pip downloads are configured to stay strictly inside the project directory (`.venv/`, `.cache/`, `.tmp/`):

```powershell
# Windows PowerShell: configure local TMP, PIP_CACHE_DIR, MPLCONFIGDIR, TORCH_HOME, etc.
. .\scripts\activate_local_env.ps1

# Optional: create a project-local venv reusing existing Python packages or installing locally
python -m venv .venv --system-site-packages
. .\scripts\activate_local_env.ps1
pip install --no-deps --no-build-isolation -e .
```

```bash
# Linux / macOS
source scripts/activate_local_env.sh
python -m venv .venv
source scripts/activate_local_env.sh
pip install -e ".[dev]"
```

Optional extras:
- Live Arduino/ESP32 serial communication: `pip install -e ".[hardware]"`
- TensorFlow/Keras backend for `SensorArrayFormulationPredictor`: `pip install -e ".[keras]"`

---

## Quickstart & Usage

### 1. CLI Workflow

```bash
# 1. Train the PyTorch PCA + MLP model on the UCI Perfume Dataset (with LOOCV diagnostics)
digital-scent train-uci --loocv --epochs 500

# 2. Predict a 25-cartridge formulation and run a dry-run gantry motion plan
digital-scent predict-uci --perfume ajayeb --max-dose-ml 2.0 --dispense

# 3. Generate all evaluation plots (including LOOCV and multi-track charts) into docs/images/
digital-scent evaluate --loocv --all-tracks --epochs 500

# 4. Train the 9-sensor array predictor (PyTorch backend by default)
digital-scent train-sensor --backend pytorch --epochs 120

# 5. Regenerate the 6 synthetic fragrance CSV datasets
digital-scent generate-data --seed 42
```

> If you run directly from source without editable install, prefix commands with `PYTHONPATH=src python -m digital_scent.cli ...`.

### 2. Python API Example

```python
from digital_scent.data import load_uci_dataset
from digital_scent.models import PCAMLPReproducer
from digital_scent.hardware import ScentDispenserController

# Load UCI dataset (20 x 28 OMX-GR readings, 20 x 25 cartridge targets)
dataset = load_uci_dataset()

# Train whitened PCA (28 -> 9) + PyTorch MLP (9 -> 25)
reproducer = PCAMLPReproducer(seed=42)
result = reproducer.fit(dataset.X_raw, dataset.y_recipes, epochs=500, batch_size=8)
print(f"In-sample R^2: {result.metrics.r2_overall:.4f}, MAE: {result.metrics.mae:.4f}")

# Predict cartridge volumes (mL) and verify CRC-16 framed dry-run dispatch
volumes = reproducer.predict_one(dataset.X_raw[0], max_dose_ml=2.0)
report = ScentDispenserController(dry_run=True).dispense(list(volumes.values()))
print(report.acknowledgement, f"({report.packet_bytes} bytes, {report.total_volume_ml:.2f} mL)")
```

### 3. Running Tests

```bash
pytest -v
```

---

## Verified Benchmarks & Scientific Notes

All metrics below were directly observed from running the current codebase (`seed=42`):

| Pipeline / Experiment | Split / Method | Observed Metrics | Notes |
| :--- | :--- | :--- | :--- |
| **UCI PCA+MLP (`whiten=True`, 500 epochs)** | In-sample calibration fit (20 perfumes) | **MSE = 0.000968**, **RMSE = 0.0311**, **MAE = 0.0093**, **R² (pooled) = 0.9865**, **R² (weighted) = 0.9845** | 9 whitened PCA components retain **99.97%** (`0.999678`) variance; all 25 notes in `FRAGRANCE_NOTES_25` represented. |
| **UCI PCA+MLP (`whiten=True`, 300 epochs)** | Leave-One-Out CV (20 folds) | **MSE = 0.108625**, **RMSE = 0.3296**, **MAE = 0.1900**, **R² (pooled) = -0.5104**, **R² (weighted) = -0.7349** | Reflects sample sparsity (20 perfumes across 25 target dimensions); held-out note profiles lack dense replicate coverage. |
| **9-Sensor Array MLP (`backend="pytorch"`)** | 80/20 split (1,000 samples, early stop @ 30 epochs) | **Test RMSE = 3.7402 mL**, **Test MAE = 2.7839 mL**, **Test R² (pooled) = 0.0770**, **Test R² (weighted) = 0.0728** | Consistent with Ridge baseline (`MAE = 2.7783 mL`, `R² = 0.0837`); recovering 25 notes from 9 noisy scalar sensors is mathematically underdetermined. |

> **Dataset Transparency:** The upstream UCI Perfume Dataset (Karlik & Al-Bastaki, 2004) provides OMX-GR odor-meter time series and perfume names without chemical formulas. Target vectors in `CANONICAL_UCI_RECIPES` are domain-assigned proxy recipes mapped to the 25-note taxonomy (`FRAGRANCE_NOTES_25`).

---

## Visualizations

| PCA Explained Variance (Log Scale Detail) | PCA Feature Compression (Whitened) |
| :---: | :---: |
| ![PCA Explained Variance](docs/images/pca_explained_variance.png) | ![Sensor vs PCA Distribution](docs/images/sensor_distribution_pca.png) |

| Calibration vs LOOCV Summary | Training Loss Curve |
| :---: | :---: |
| ![Overall Metrics Comparison](docs/images/overall_metrics.png) | ![Training Loss Curve](docs/images/training_loss_curve.png) |

| Evaluation Diagnostics Grid | Ground Truth vs Prediction (20 Perfumes) |
| :---: | :---: |
| ![Prediction Evaluation Grid](docs/images/prediction_evaluation_grid.png) | ![Ground Truth vs Prediction](docs/images/ground_truth_vs_prediction_20.png) |

| Absolute Error Heatmap (20 × 25) | 9-Sensor Array Predictor Evaluation |
| :---: | :---: |
| ![Absolute Error Heatmap](docs/images/absolute_error_heatmap.png) | ![Sensor Array Evaluation](docs/images/sensor_array_evaluation.png) |

### Synthetic Evaporation & Environmental Baselines

![Synthetic Time Series and Environmental Baselines](docs/images/synthesis_time_series.png)

---

## Hardware & Firmware

1. Open [`firmware/fragrance_gantry/fragrance_gantry.ino`](firmware/fragrance_gantry/fragrance_gantry.ino) in Arduino IDE (install `AccelStepper` library via Library Manager).
2. Wire the X/Z/Plunger stepper drivers, limit switches, rinse pump, and mixing fan according to [`docs/hardware_assembly_plan.md`](docs/hardware_assembly_plan.md).
3. Flash to Arduino Mega/Uno or ESP32 at **115200 baud** and verify via Serial Monitor (`PING` → `PONG`, `STATUS` → `OK:READY`).
4. Run live dispensing from Python:
   ```bash
   digital-scent predict-uci --perfume ajayeb --auto-train --dispense --live --port COM3
   ```

---

## Datasets & Attribution

- **UCI Machine Learning Repository — Perfume Data (ID 303):**
  Karlik, B. & Al-Bastaki, Y. (2004). *Perfume Data* [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C5MP4W](https://doi.org/10.24432/C5MP4W). Licensed under **CC BY 4.0**.
  Can be re-fetched and verified at any time using `python scripts/fetch_uci_dataset.py`.
- **Synthetic Sensor & Synthesis Datasets (`data/raw/perfume_dataset_1000_with_sensors.csv`, `data/synthesis/*.csv`):**
  Generated specifically for 25-note and 10-note multi-sensor / actuator prototyping within this project.

---

## Authors & License

Developed at the **Department of Electronics and Communication Engineering, Faculty of Technology, University of Delhi**:
- **Tejas Vilas Kondhalkar**

Supervised by **Dr. Vanita Jain** and co-supervised by **Dr. Sangeeta Yadav**.

Released under the [GNU General Public License v3.0](LICENSE).
