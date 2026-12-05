"""Download and verify the UCI Machine Learning Repository Perfume Data workbook."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from digital_scent.data.uci_loader import (  # noqa: E402
    compute_sha256,
    download_uci_perfume_dataset,
    load_uci_raw_table,
)


def main() -> None:
    out_path = download_uci_perfume_dataset()
    names, readings = load_uci_raw_table(out_path)
    print(f"Downloaded: {out_path}")
    print(f"SHA-256:    {compute_sha256(out_path)}")
    print(f"Shape:      {readings.shape} ({len(names)} perfumes)")


if __name__ == "__main__":
    main()
