# Hardware Design, BOM & Assembly Guide

This document summarizes the electromechanical hardware architecture, electronic nose sensor array, wiring scheme, and serial protocol for the **Digital Scent Reproduction System**. Original academic design documents and presentation materials are preserved in [`docs/reference/`](reference/).

---

## 1. Electronic Nose Sensor Array (BOM)

Refer to [`docs/reference/sensor_bom.pdf`](reference/sensor_bom.pdf) for the original bill of materials (total estimated sensor array budget: **₹4,350**):

| Sensor | Target Chemical / Physical Signal | Qty | Approx. Cost (₹) |
| :--- | :--- | :---: | :---: |
| **MQ-3** | Ethanol / alcohol vapor detection | 1 | 300 |
| **MQ-135** | General volatile organic compounds (VOCs) | 1 | 350 |
| **MQ-138** | Aromatics (benzene, toluene, floral esters) | 1 | 400 |
| **MQ-2** | Hydrocarbons / smoke | 1 | 250 |
| **MQ-9** | Carbon monoxide & combustible hydrocarbons | 1 | 350 |
| **CCS811** | Digital TVOC (ppb) & eCO2 (ppm) via I2C | 1 | 1,200 |
| **BME688** | Smart MOX VOC index + temperature / humidity via I2C | 1 | 1,200 |
| **DHT22** | Baseline ambient temperature (°C) & relative humidity (% RH) | 1 | 500 |

Additionally, the primary **UCI Perfume Dataset** track models recordings from a single **OMX-GR handheld odor meter** sampling 28 consecutive 1 Hz readings (28 seconds per sample).

---

## 2. "Fragrance Sucker" 3-Axis Syringe Gantry Architecture

Instead of 25 separate solenoid valves and peristaltic pumps, the dispenser uses a **single motorized syringe carriage** modeled after laboratory autosamplers:

1. **X-Axis Gantry Stepper (`gantryMotor`)**: Moves the syringe carriage across 25 numbered fragrance reservoirs (`BOTTLE_POSITIONS[0..24]`, offset 200 steps, 160-step pitch) and back to `BEAKER_POSITION_STEPS = 0` or `WASH_STATION_X_STEPS = 100`.
2. **Z-Axis Syringe Lift (`syringeZMotor`)**: Lowers the extraction nozzle into the target bottle (`Z_DIP_BOTTLE_STEPS = 800`), raises to travel clearance (`Z_TRAVEL_UP_STEPS = 0`), and dips into the mixing beaker (`Z_DIP_BEAKER_STEPS = 600`).
3. **Plunger Stepper (`plungerMotor`)**: Draws calibrated liquid volume (`round(volume_ml * 200.0)` steps) from each bottle and expels it into the central mixing beaker.
4. **Purge & Mixing Subsystems**:
   - Wash station rinse pump (`WASH_STATION_PUMP_PIN = 11`) flushes residual oil between ingredients to prevent cross-contamination.
   - Mixing chamber PWM fan (`MIXING_FAN_PWM_PIN = 12`) circulates headspace vapor after dispensing.

---

## 3. Microcontroller Pin Mapping (`firmware/fragrance_gantry/fragrance_gantry.ino`)

| Pin | Signal | Peripheral |
| :--- | :--- | :--- |
| `D2` / `D5` | `STEP` / `DIR` | X-Axis Gantry Stepper Driver |
| `D3` / `D6` | `STEP` / `DIR` | Z-Axis Syringe Lift Stepper Driver |
| `D4` / `D7` | `STEP` / `DIR` | Syringe Plunger Stepper Driver |
| `D9` | `INPUT_PULLUP` | X-Axis Home Limit Switch |
| `D10` | `INPUT_PULLUP` | Z-Axis Home Limit Switch |
| `D11` | `OUTPUT` (MOSFET) | Wash Station Rinse Pump |
| `D12` | `PWM` (MOSFET) | Mixing Chamber Fan |
| `I2C (SDA/SCL)` | Digital Bus | CCS811 / BME688 (optional ADS1115 ADC for MQ array) |

> **Power Note:** Drive 12 V stepper drivers and pumps from an external 12 V DC supply with a **common ground** shared with the 5 V regulated MCU rail. Use flyback diodes (e.g., `1N4007`) across inductive pump/fan loads.

---

## 4. Framed Binary Serial Protocol (115200 Baud)

The Python host controller (`digital_scent.hardware.protocol`) communicates with the microcontroller using a **106-byte CRC-16/CCITT-FALSE framed packet**:

| Offset | Length | Field | Description |
| :--- | :---: | :--- | :--- |
| `0..1` | 2 B | Magic Header | `0xAA 0x55` frame synchronization |
| `2` | 1 B | Protocol Version | `0x01` |
| `3` | 1 B | Cartridge Count | `25` (`uint8`) |
| `4..103` | 100 B | Volumes Payload | 25 × IEEE-754 little-endian `float32` (mL) |
| `104..105` | 2 B | Checksum | Little-endian `uint16` CRC-16/CCITT-FALSE (`init=0xFFFF`, `poly=0x1021`) over bytes `[2..103]` |

### Safety Guarantees
- **Micro-dosing filter:** Volumes `< 0.05 mL` are clamped to `0.0 mL` to avoid mechanical backlash noise.
- **Syringe capacity guard:** Any volume `< 0.0 mL`, `> 5.0 mL`, `NaN`, or `Inf` is rejected on **both** Python host and Arduino firmware (`ERR:OUT_OF_RANGE`).
- **Bounded limit-switch homing:** `USE_LIMIT_SWITCHES` (default `false` for switchless bench rigs; set `true` when mechanical endstops on `D9`/`D10` are wired) runs bounded step-seeking (`MAX_HOME_SEEK_STEPS = 5000`) to prevent runaway travel if a switch fails to trigger.
- **ASCII bench commands:** `PING` → `PONG`, `HOME` → `OK:HOMED`, `STATUS` → `OK:READY`.
