"""Central configuration, fragrance note taxonomy, and hardware defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
SYNTHESIS_DATA_DIR: Path = DATA_DIR / "synthesis"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
DOCS_IMAGES_DIR: Path = PROJECT_ROOT / "docs" / "images"
LOCAL_CACHE_DIR: Path = PROJECT_ROOT / ".cache"
LOCAL_TEMP_DIR: Path = PROJECT_ROOT / ".tmp"


def configure_local_runtime_dirs() -> None:
    """Keep all tool caches and temporary files inside the project folder."""
    LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    mpl_dir = LOCAL_CACHE_DIR / "matplotlib"
    torch_dir = LOCAL_CACHE_DIR / "torch"
    inductor_dir = LOCAL_CACHE_DIR / "torchinductor"
    joblib_dir = LOCAL_TEMP_DIR / "joblib"
    for d in (mpl_dir, torch_dir, inductor_dir, joblib_dir):
        d.mkdir(parents=True, exist_ok=True)

    defaults = {
        "TMP": str(LOCAL_TEMP_DIR),
        "TEMP": str(LOCAL_TEMP_DIR),
        "TMPDIR": str(LOCAL_TEMP_DIR),
        "XDG_CACHE_HOME": str(LOCAL_CACHE_DIR),
        "MPLCONFIGDIR": str(mpl_dir),
        "TORCH_HOME": str(torch_dir),
        "TORCHINDUCTOR_CACHE_DIR": str(inductor_dir),
        "JOBLIB_TEMP_FOLDER": str(joblib_dir),
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)

UCI_PERFUME_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00303/perfume_data.xlsx"
)
UCI_PERFUME_SHA256: str = (
    "1215e2e19bd12fda23d1be6a622729922881f6f3f99d7e88534b420d19fea432"
)
UCI_PERFUME_FILENAME: str = "perfume_data.xlsx"
SENSOR_ARRAY_DATASET_FILENAME: str = "perfume_dataset_1000_with_sensors.csv"

UCI_NUM_READINGS: int = 28
UCI_PCA_COMPONENTS: int = 9
NUM_CARTRIDGES: int = 25

# 9-channel sensor array features matching sensor_bom.pdf and perfume_dataset_1000_with_sensors.csv
SENSOR_ARRAY_COLUMNS: tuple[str, ...] = (
    "MQ-3_ppm",
    "MQ-135_ppm",
    "MQ-138_ppm",
    "MQ-2_ppm",
    "MQ-9_ppm",
    "CCS811_ppm",
    "BME688_IAQ",
    "DHT22_Temp_C",
    "DHT22_Humidity_RH",
)


@dataclass(frozen=True)
class FragranceNote:
    """Metadata for a single fragrance cartridge in the 25-note system."""

    index: int
    column_name: str
    display_name: str
    molecule: str
    layer: str


FRAGRANCE_NOTES_25: tuple[FragranceNote, ...] = (
    FragranceNote(0, "Citrus_Sweet_Orange_ml", "Citrus (Sweet Orange)", "Limonene", "top"),
    FragranceNote(1, "Lemon_ml", "Lemon / Citral", "Citral", "top"),
    FragranceNote(2, "Green_Leafy_ml", "Green / Leafy", "Cis-3-hexenol", "top"),
    FragranceNote(3, "Aldehydic_Ozonic_ml", "Aldehydic / Ozonic", "Nonanal / Decanal", "top"),
    FragranceNote(4, "Neroli_Orange_Blossom_ml", "Neroli / Orange Blossom", "Nerol / Nerolidol", "heart"),
    FragranceNote(5, "Jasmine_ml", "Jasmine / Hedione", "Hedione", "heart"),
    FragranceNote(6, "Rose_ml", "Rose", "Geraniol / Citronellol", "heart"),
    FragranceNote(7, "Lavender_ml", "Lavender", "Linalool / Linalyl acetate", "top"),
    FragranceNote(8, "Fruity_Esters_ml", "Fruity Esters", "Isoamyl / Benzyl acetate", "top"),
    FragranceNote(9, "Spicy_Clove_ml", "Spicy / Clove", "Eugenol", "heart"),
    FragranceNote(10, "Gourmand_Vanilla_ml", "Gourmand / Vanilla", "Vanillin", "base"),
    FragranceNote(11, "Tonka_ml", "Tonka / Coumarin", "Coumarin", "base"),
    FragranceNote(12, "Woody_Cedar_ml", "Woody / Cedar", "Cedrol / Cedrene", "base"),
    FragranceNote(13, "Sandalwood_ml", "Sandalwood", "Santalol", "base"),
    FragranceNote(14, "Amber_ml", "Amber / Ambergris", "Ambroxan", "base"),
    FragranceNote(15, "Musk_ml", "Musk", "Galaxolide / Tonalide", "base"),
    FragranceNote(16, "Iso_E_Super_ml", "Iso E Super", "Iso E Super", "base"),
    FragranceNote(17, "Ionone_Violet_ml", "Ionone / Violet", "Beta-ionone", "heart"),
    FragranceNote(18, "Balsamic_Labdanum_ml", "Balsamic / Labdanum", "Labdanum resin", "base"),
    FragranceNote(19, "Pine_Eucalyptus_ml", "Pine / Eucalyptus", "Alpha-pinene / Eucalyptol", "top"),
    FragranceNote(20, "Marine_Aquatic_ml", "Marine / Aquatic", "Calone", "top"),
    FragranceNote(21, "Leather_Animalic_ml", "Leather / Animalic", "Castoreum analogs", "base"),
    FragranceNote(22, "Musk_Fixative_ml", "Musk Fixative", "Macrocyclic musks", "base"),
    FragranceNote(23, "Carrier_Solvent_Ethanol_ml", "Carrier Solvent (Ethanol)", "Ethanol", "carrier"),
    FragranceNote(24, "DPG_ml", "Dipropylene Glycol (DPG)", "DPG", "carrier"),
)

CARTRIDGE_TARGET_COLUMNS: tuple[str, ...] = tuple(
    note.column_name for note in FRAGRANCE_NOTES_25
)
CARTRIDGE_DISPLAY_NAMES: tuple[str, ...] = tuple(
    note.display_name for note in FRAGRANCE_NOTES_25
)


@dataclass(frozen=True)
class HardwareConfig:
    """Electromechanical configuration for the 25-cartridge syringe gantry."""

    num_cartridges: int = NUM_CARTRIDGES
    beaker_position_steps: int = 0
    bottle_pitch_steps: int = 160
    first_bottle_offset_steps: int = 200
    steps_per_ml: float = 200.0
    max_syringe_ml: float = 5.0
    min_dose_ml: float = 0.05
    baud_rate: int = 115200
    bottle_positions_steps: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        if self.num_cartridges <= 0:
            raise ValueError("num_cartridges must be positive.")
        if self.steps_per_ml <= 0:
            raise ValueError("steps_per_ml must be positive.")
        if self.max_syringe_ml <= 0:
            raise ValueError("max_syringe_ml must be positive.")
        positions = tuple(
            self.first_bottle_offset_steps + i * self.bottle_pitch_steps
            for i in range(self.num_cartridges)
        )
        object.__setattr__(self, "bottle_positions_steps", positions)
