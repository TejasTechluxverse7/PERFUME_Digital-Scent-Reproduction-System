# System Architecture

The **Digital Scent Reproduction System** implements an end-to-end "tele-olfaction" workflow across three integrated subsystems:

1. **Olfactory Acquisition & Data Pipelines (`digital_scent.data`)**
2. **Deep Learning Formulation Models (`digital_scent.models`)**
3. **Electromechanical Synthesis Firmware & Serial Control (`digital_scent.hardware`, `firmware/`)**

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    A["OMX-GR Odor Meter (28 x 1 Hz)<br/>or 9-Channel Sensor Array"] --> B["Feature Scaling<br/>(MinMaxScaler / StandardScaler)"]
    B --> C["Dimensionality Reduction<br/>(PCA: 28 -> 9 Latent Features)"]
    C --> D["PyTorch MLP Formulation Net<br/>(9 -> 128 -> 256 -> 128 -> 25)"]
    D --> E["25 Cartridge Dispense Volumes<br/>(Normalized [0, 1] -> mL)"]
    E --> F["106-Byte Framed Serial Packet<br/>(0xAA55 + Float32x25 + CRC-16)"]
    F --> G["Arduino / ESP32 Gantry Firmware<br/>(X-Gantry, Z-Lift, Syringe Plunger)"]
    G --> H["Mixing Beaker + Rinse + Fan"]
```

---

## 2. Data Tracks & Schemas

### Track A — UCI Perfume Dataset (`data/raw/perfume_data.xlsx`)
- **Source:** UCI Machine Learning Repository (ID 303, Karlik & Al-Bastaki, 2004, CC BY 4.0).
- **Shape:** 20 commercial and artisanal fragrances × 28 consecutive 1 Hz OMX-GR handheld odor-meter intensity readings.
- **Target Representation:** `digital_scent.data.uci_loader` maps each of the 20 normalized perfume keys (including upstream spelling variants such as `burberrry`) to a 25-element normalized `[0.0, 1.0]` recipe vector aligned directly with the 25 notes in `FRAGRANCE_NOTES_25` (with active representation across all 25 cartridge columns). Note that upstream UCI Perfume Data provides only odor-meter curves and perfume labels without chemical formulas, so these targets serve as domain-assigned proxy recipes.

### Track B — 9-Sensor Array Formulation Dataset (`data/raw/perfume_dataset_1000_with_sensors.csv`)
- **Shape:** 1,000 synthetic formulations × 36 columns.
- **Inputs (9 channels):** `MQ-3_ppm`, `MQ-135_ppm`, `MQ-138_ppm`, `MQ-2_ppm`, `MQ-9_ppm`, `CCS811_ppm`, `BME688_IAQ`, `DHT22_Temp_C`, `DHT22_Humidity_RH`.
- **Targets (25 channels):** Liquid volumes in mL across the 25-note taxonomy (`Citrus_Sweet_Orange_ml` through `DPG_ml`), summing to ~100.0 mL per sample.

### Track C — Synthetic Actuator & Time-Series Suite (`data/synthesis/`)
Generated reproducibly via `PerfumeSynthesisGenerator` (`seed=42`):
- `perfume_synthesis_base_fragrances.csv` (10 base notes × sensor profiles)
- `perfume_synthesis_perfume_mixtures.csv` (8 blended recipes × ratio/sensor vectors)
- `perfume_synthesis_sensor_time_series.csv` (50 × 31 = 1,550 temporal 0–60 s evaporation curves clamped at `>= 0`)
- `perfume_synthesis_training_data.csv` (200 PWM actuation + peak sensor samples)
- `perfume_synthesis_environmental_data.csv` (100 ambient calibration baselines across 5 regimes)
- `perfume_synthesis_combined_training.csv` (140 joined training records with time-series aggregates)

---

## 3. Machine Learning Design & Scientific Findings

### 3.1 `PCAMLPReproducer` (`src/digital_scent/models/pca_mlp.py`)
1. **MinMax Normalization (`[0, 1]`):** Normalizes the 28 temporal readings across raw OMX-GR scale (46,000–85,000).
2. **PCA Compression (`28 → 9`, whitened):** Retains **99.97%** (`0.999678`) of total variance across 9 orthogonal components (`PC1` captures overall intensity envelope; higher components capture rise/fall volatility and persistence). Whitening (`whiten=True`) equalizes component variance so higher-order temporal components (`PC2..PC9`) contribute effectively alongside `PC1`.
3. **Neural Architecture (`PerfumeReproducerNet`):**
   - `Linear(9, 128) → ReLU → Dropout(0.3)`
   - `Linear(128, 256) → ReLU → Dropout(0.3)`
   - `Linear(256, 128) → ReLU`
   - `Linear(128, 25) → Sigmoid`
4. **Observed Evaluation (`seed=42`, `epochs=500`, `batch_size=8`):**
   - **In-sample calibration fit:** `MSE = 0.000968`, `RMSE = 0.031118`, `MAE = 0.009346`, `R² (pooled) = 0.986536`, `R² (var-weighted) = 0.984534`.
   - **Leave-One-Out Cross-Validation (LOOCV, `epochs=300`):** `MSE = 0.108625`, `RMSE = 0.329583`, `MAE = 0.189971`, `R² (pooled) = -0.510357`, `R² (var-weighted) = -0.734944`.
5. **Generalization Reality:**
   With only 20 distinct commercial/artisanal samples distributed across a 25-dimensional formulation space, holding out a perfume during LOOCV removes scarce note combinations that are not densely replicated across the remaining 19 curves. The model functions as a compressed-latent formulation mapper over calibrated olfactory signatures (`eval()` mode enforced during inference so Dropout is disabled), while scaling out-of-sample generalization requires larger multi-sample mixture datasets as modeled in Track B.

### 3.2 `SensorArrayFormulationPredictor` (`src/digital_scent/models/sensor_array_nn.py`)
- Supports **PyTorch** (default, `9 → 256 → 512 → 256 → 128 → 25` with `BatchNorm1d`, `ReLU`, `Dropout`, `ReduceLROnPlateau`, early stopping), **TensorFlow/Keras**, and **scikit-learn `MLPRegressor`**.
- **Inverse-Problem Limitation:** Recovering 25 independent ingredient volumes from 9 scalar sensor channels is mathematically underdetermined and affected by ambient sensor noise. Observed test performance on the 80/20 split (`PyTorch`, 120 max epochs, early stopped at 30) is **Test MAE = 2.7839 mL**, **Test RMSE = 3.7402 mL**, **Test R² (pooled) = 0.0770**, **Test R² (var-weighted) = 0.0728** — consistent with the linear Ridge baseline (`MAE = 2.7783 mL`, `R² = 0.0837`). Predictions are clamped to `>= 0.0 mL` and optionally normalized to a target total batch volume.

---

## 4. Safety-Critical Serial Framing & Firmware

Unlike raw unframed float streams, `digital_scent.hardware.protocol` enforces:
- Fixed 106-byte binary framing (`0xAA 0x55`, version `0x01`, count `25`, `<25f`, `<H` CRC-16/CCITT-FALSE).
- Micro-dosing noise floor (`< 0.05 mL → 0.0 mL`) and syringe capacity enforcement (`0.0 <= volume <= 5.0 mL`).
- Full `dry_run=True` simulation mode returning exact `DispenseStep` coordinates (`bottle_x_steps`, `plunger_steps`) without requiring live hardware.
