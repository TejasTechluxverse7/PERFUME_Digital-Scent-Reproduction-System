"""Loader, verifier, and 25-cartridge target mapper for the UCI Perfume Dataset (ID 303)."""

from __future__ import annotations

import hashlib
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from digital_scent.config import (
    CARTRIDGE_DISPLAY_NAMES,
    NUM_CARTRIDGES,
    RAW_DATA_DIR,
    UCI_NUM_READINGS,
    UCI_PERFUME_FILENAME,
    UCI_PERFUME_SHA256,
    UCI_PERFUME_URL,
)


@dataclass(frozen=True)
class UCIDataset:
    """Structured representation of the 20-perfume OMX-GR dataset and 25-note targets."""

    names: tuple[str, ...]
    X_raw: np.ndarray
    y_recipes: np.ndarray
    cartridge_names: tuple[str, ...] = CARTRIDGE_DISPLAY_NAMES


def normalize_perfume_name(name: str) -> str:
    """Normalize a perfume identifier for canonical dictionary matching."""
    cleaned = re.sub(r"[^a-z0-9]", "", name.strip().lower())
    aliases = {
        "burberry": "burberrry",
        "constructed": "constrected",
        "constructed2": "constrected2",
    }
    return aliases.get(cleaned, cleaned)


def _sparse_recipe(**indices_to_values: float) -> tuple[float, ...]:
    """Build a 25-element normalized cartridge vector from sparse index assignments."""
    vec = [0.0] * NUM_CARTRIDGES
    for key, value in indices_to_values.items():
        idx = int(key.removeprefix("c"))
        if not 0 <= idx < NUM_CARTRIDGES:
            raise ValueError(f"Cartridge index out of bounds: {idx}")
        vec[idx] = float(value)
    return tuple(vec)


# Domain-assigned 25-cartridge formulation targets aligned directly to FRAGRANCE_NOTES_25
# indices (0=Citrus ... 6=Rose ... 8=Fruity Esters ... 13=Sandalwood ... 15=Musk ...
# 19=Pine/Eucalyptus ... 22=Musk Fixative, 23=Ethanol, 24=DPG).
# Note: The upstream UCI Perfume Dataset (Karlik & Al-Bastaki, 2004) provides OMX-GR
# time-series odor readings and perfume labels without chemical formulas; these normalized
# [0, 1] vectors serve as domain-mapped supervised targets for the 25-cartridge dispenser.
CANONICAL_UCI_RECIPES: dict[str, tuple[float, ...]] = {
    "ajayeb": _sparse_recipe(c9=0.8, c10=0.7, c13=0.9, c14=0.8, c15=0.5, c23=0.4),
    "ajmal": _sparse_recipe(c5=0.8, c6=0.9, c13=0.7, c14=0.6, c15=0.7),
    "amreaj": _sparse_recipe(c6=0.8, c9=0.7, c14=0.9, c15=0.6, c18=0.5),
    "aood": _sparse_recipe(c12=1.0, c13=0.8, c18=0.7, c21=0.6),
    "asgarali": _sparse_recipe(c5=0.7, c6=0.9, c13=0.8, c15=0.8),
    "bukhoor": _sparse_recipe(c9=0.7, c12=0.7, c13=0.8, c14=0.7, c18=1.0),
    "burberrry": _sparse_recipe(c0=0.6, c5=0.7, c8=0.8, c10=0.5, c12=0.5, c15=0.6, c17=0.3),
    "dehenalaod": _sparse_recipe(c12=0.9, c13=0.7, c18=0.8, c21=0.9, c22=0.5),
    "junaid": _sparse_recipe(c4=0.5, c6=0.8, c14=0.7, c15=0.9, c24=0.5),
    "kausar": _sparse_recipe(c6=0.8, c7=0.7, c14=0.6, c15=0.8, c24=0.5),
    "rose": _sparse_recipe(c6=1.0, c23=0.4),
    "solidmusk": _sparse_recipe(c15=0.9, c22=0.8),
    "teatreeoil": _sparse_recipe(c2=0.4, c19=1.0),
    "raspberry": _sparse_recipe(c8=1.0, c10=0.3, c23=0.3),
    "rosemusk": _sparse_recipe(c6=0.9, c15=0.9, c18=0.4, c22=0.7),
    "strawberry": _sparse_recipe(c8=0.9, c10=0.5, c23=0.3),
    "constrected2": _sparse_recipe(c0=0.6, c1=0.5, c3=0.4, c5=0.5, c16=0.4, c23=0.5),
    "carolinaherrera": _sparse_recipe(c0=0.4, c4=0.6, c5=0.8, c10=0.6, c11=0.7, c14=0.5),
    "oudhmaalattar": _sparse_recipe(c6=0.6, c12=0.9, c13=0.8, c18=0.8, c21=0.5),
    "constrected": _sparse_recipe(c1=0.5, c7=0.6, c12=0.6, c16=0.5, c20=0.4, c23=0.5),
}


def resolve_recipe(
    name: str,
    custom_recipes: Mapping[str, Sequence[float]] | None = None,
) -> np.ndarray:
    """Resolve a 25-cartridge recipe vector aligned to FRAGRANCE_NOTES_25."""
    normalized = normalize_perfume_name(name)
    if custom_recipes:
        normalized_custom = {
            normalize_perfume_name(k): v for k, v in custom_recipes.items()
        }
        if normalized in normalized_custom:
            vec = np.asarray(normalized_custom[normalized], dtype=np.float32)
            if vec.shape != (NUM_CARTRIDGES,):
                raise ValueError(
                    f"Recipe for '{name}' must have length {NUM_CARTRIDGES}, got {vec.shape}."
                )
            return vec

    if normalized in CANONICAL_UCI_RECIPES:
        return np.asarray(CANONICAL_UCI_RECIPES[normalized], dtype=np.float32)

    # Heuristic fallback only for previously unseen custom fragrance labels
    fallback = np.zeros(NUM_CARTRIDGES, dtype=np.float32)
    if "rose" in normalized:
        fallback[6] = 1.0
    if "musk" in normalized:
        fallback[15] = 0.9
        fallback[22] = 0.6
    if "oud" in normalized or "aood" in normalized:
        fallback[12] = 0.9
        fallback[18] = 0.7
    if "citrus" in normalized or "lemon" in normalized:
        fallback[0] = 0.7
        fallback[1] = 0.6
    if "pine" in normalized or "teatree" in normalized:
        fallback[19] = 1.0
    if "berry" in normalized or "fruit" in normalized:
        fallback[8] = 1.0
    return fallback


def compute_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_uci_perfume_dataset(
    destination: Path | None = None,
    url: str = UCI_PERFUME_URL,
    expected_sha256: str | None = UCI_PERFUME_SHA256,
    timeout_sec: float = 20.0,
) -> Path:
    """Download the UCI Perfume Data Excel workbook and verify its SHA-256 digest."""
    target = destination or (RAW_DATA_DIR / UCI_PERFUME_FILENAME)
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "DigitalScentSystem/1.0"})
    with urllib.request.urlopen(request, timeout=timeout_sec) as response:
        payload = response.read()
    if expected_sha256:
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                f"Downloaded UCI dataset checksum mismatch: expected {expected_sha256}, got {actual}."
            )
    target.write_bytes(payload)
    return target


def _col_letters_to_index(cell_ref: str) -> int:
    """Convert an Excel cell reference like 'AB12' into a zero-based column index."""
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch) - ord("A") + 1)
    return index - 1


def _read_xlsx_without_openpyxl(path: Path) -> list[list[str]]:
    """Minimal stdlib reader for the first worksheet of an .xlsx workbook."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path, "r") as archive:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for si in root.iter(f"{ns}si"):
                shared_strings.append(
                    "".join(t.text or "" for t in si.iter(f"{ns}t"))
                )

        sheet_name = "xl/worksheets/sheet1.xml"
        if sheet_name not in archive.namelist():
            candidates = sorted(
                n for n in archive.namelist() if n.startswith("xl/worksheets/sheet")
            )
            if not candidates:
                raise ValueError(f"No worksheets found in '{path}'.")
            sheet_name = candidates[0]

        worksheet = ET.fromstring(archive.read(sheet_name))
        parsed_rows: list[list[str]] = []
        for row_el in worksheet.iter(f"{ns}row"):
            row_map: dict[int, str] = {}
            max_col = -1
            for cell_el in row_el.iter(f"{ns}c"):
                ref = cell_el.attrib.get("r", "")
                col_idx = _col_letters_to_index(ref) if ref else (max_col + 1)
                max_col = max(max_col, col_idx)
                cell_type = cell_el.attrib.get("t", "")
                v_el = cell_el.find(f"{ns}v")
                inline_el = cell_el.find(f"{ns}is")
                if cell_type == "inlineStr" and inline_el is not None:
                    val = "".join(t.text or "" for t in inline_el.iter(f"{ns}t"))
                elif v_el is not None and v_el.text is not None:
                    val = (
                        shared_strings[int(v_el.text)]
                        if cell_type == "s"
                        else v_el.text
                    )
                else:
                    val = ""
                row_map[col_idx] = val
            if max_col >= 0:
                parsed_rows.append([row_map.get(i, "") for i in range(max_col + 1)])
        return parsed_rows


def load_uci_raw_table(
    path: Path | None = None,
    download_if_missing: bool = False,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Load perfume names and 28-channel OMX-GR sensor readings from perfume_data.xlsx."""
    dataset_path = path or (RAW_DATA_DIR / UCI_PERFUME_FILENAME)
    if not dataset_path.exists():
        if not download_if_missing:
            raise FileNotFoundError(
                f"UCI dataset not found at '{dataset_path}'. "
                "Run 'python scripts/fetch_uci_dataset.py' or pass download_if_missing=True."
            )
        dataset_path = download_uci_perfume_dataset(dataset_path)

    rows: list[list[object]]
    try:
        import pandas as pd

        df = pd.read_excel(dataset_path, header=None, engine="openpyxl")
        rows = df.values.tolist()
    except ImportError:
        rows = _read_xlsx_without_openpyxl(dataset_path)

    if not rows:
        raise ValueError(f"UCI dataset at '{dataset_path}' is empty.")

    names: list[str] = []
    readings: list[list[float]] = []
    for row_idx, row in enumerate(rows):
        if len(row) < 1 + UCI_NUM_READINGS:
            raise ValueError(
                f"Row {row_idx} in '{dataset_path}' has {len(row)} columns; "
                f"expected at least {1 + UCI_NUM_READINGS}."
            )
        name = str(row[0]).strip()
        values = [float(v) for v in row[1 : 1 + UCI_NUM_READINGS]]
        names.append(name)
        readings.append(values)

    X_raw = np.asarray(readings, dtype=np.float32)
    if not np.isfinite(X_raw).all():
        raise ValueError(f"UCI dataset at '{dataset_path}' contains non-finite values.")
    return tuple(names), X_raw


def load_uci_dataset(
    path: Path | None = None,
    download_if_missing: bool = False,
    custom_recipes: Mapping[str, Sequence[float]] | None = None,
) -> UCIDataset:
    """Load the full UCI Perfume Dataset paired with 25-cartridge formulation targets."""
    names, X_raw = load_uci_raw_table(path=path, download_if_missing=download_if_missing)
    y_recipes = np.vstack(
        [resolve_recipe(name, custom_recipes=custom_recipes) for name in names]
    ).astype(np.float32)
    return UCIDataset(names=names, X_raw=X_raw, y_recipes=y_recipes)
