"""Binary packet framing, CRC-16 verification, and gantry motion planning."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from digital_scent.config import CARTRIDGE_DISPLAY_NAMES, HardwareConfig

PACKET_MAGIC: bytes = b"\xAA\x55"
PACKET_VERSION: int = 0x01
HEADER_STRUCT = struct.Struct("<2sBB")
CRC_STRUCT = struct.Struct("<H")


@dataclass(frozen=True)
class DispenseStep:
    """Single cartridge extraction and beaker dispense step."""

    cartridge_index: int
    note_name: str
    bottle_x_steps: int
    volume_ml: float
    plunger_steps: int


def crc16_ccitt(data: bytes, initial: int = 0xFFFF) -> int:
    """Compute CRC-16/CCITT-FALSE checksum over a byte sequence."""
    crc = initial
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def validate_and_sanitize_volumes(
    volumes_ml: Sequence[float] | np.ndarray,
    config: HardwareConfig | None = None,
) -> np.ndarray:
    """Validate 25 cartridge volumes (mL), zero out micro-dosing noise, and enforce bounds."""
    cfg = config or HardwareConfig()
    arr = np.asarray(volumes_ml, dtype=np.float32).reshape(-1)
    if arr.shape != (cfg.num_cartridges,):
        raise ValueError(
            f"Expected {cfg.num_cartridges} cartridge volumes, got {arr.shape[0]}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Cartridge volumes contain NaN or Inf.")
    if float(arr.min()) < 0.0:
        raise ValueError("Cartridge volumes cannot be negative.")
    if float(arr.max()) > cfg.max_syringe_ml:
        raise ValueError(
            f"Requested dose {float(arr.max()):.3f} mL exceeds syringe capacity "
            f"({cfg.max_syringe_ml:.3f} mL)."
        )

    sanitized = arr.copy()
    sanitized[sanitized < cfg.min_dose_ml] = 0.0
    return sanitized


def encode_dispense_packet(
    volumes_ml: Sequence[float] | np.ndarray,
    config: HardwareConfig | None = None,
) -> bytes:
    """Encode validated cartridge volumes into a framed CRC-16 binary packet."""
    cfg = config or HardwareConfig()
    sanitized = validate_and_sanitize_volumes(volumes_ml, cfg)
    payload_struct = struct.Struct(f"<{cfg.num_cartridges}f")
    header_body = struct.pack("<BB", PACKET_VERSION, cfg.num_cartridges)
    payload = payload_struct.pack(*[float(v) for v in sanitized])
    body = header_body + payload
    checksum = CRC_STRUCT.pack(crc16_ccitt(body))
    return PACKET_MAGIC + body + checksum


def decode_dispense_packet(
    packet: bytes,
    config: HardwareConfig | None = None,
) -> np.ndarray:
    """Decode and verify a framed CRC-16 dispense packet back into float32 volumes."""
    cfg = config or HardwareConfig()
    payload_struct = struct.Struct(f"<{cfg.num_cartridges}f")
    expected_len = HEADER_STRUCT.size + payload_struct.size + CRC_STRUCT.size
    if len(packet) != expected_len:
        raise ValueError(f"Expected {expected_len}-byte packet, got {len(packet)} bytes.")

    magic, version, count = HEADER_STRUCT.unpack_from(packet, 0)
    if magic != PACKET_MAGIC:
        raise ValueError(f"Invalid packet magic header: {magic!r}.")
    if version != PACKET_VERSION:
        raise ValueError(f"Unsupported protocol version: {version}.")
    if count != cfg.num_cartridges:
        raise ValueError(f"Cartridge count mismatch: expected {cfg.num_cartridges}, got {count}.")

    body = packet[2:-2]
    (received_crc,) = CRC_STRUCT.unpack_from(packet, len(packet) - 2)
    computed_crc = crc16_ccitt(body)
    if received_crc != computed_crc:
        raise ValueError(
            f"CRC-16 mismatch: expected 0x{computed_crc:04X}, received 0x{received_crc:04X}."
        )

    volumes = np.asarray(
        payload_struct.unpack_from(packet, HEADER_STRUCT.size),
        dtype=np.float32,
    )
    return validate_and_sanitize_volumes(volumes, cfg)


def plan_dispense_sequence(
    volumes_ml: Sequence[float] | np.ndarray,
    config: HardwareConfig | None = None,
) -> list[DispenseStep]:
    """Convert cartridge volumes into discrete gantry extraction steps."""
    cfg = config or HardwareConfig()
    sanitized = validate_and_sanitize_volumes(volumes_ml, cfg)
    steps: list[DispenseStep] = []
    for idx, vol in enumerate(sanitized):
        if vol <= 0.0:
            continue
        note_name = (
            CARTRIDGE_DISPLAY_NAMES[idx]
            if idx < len(CARTRIDGE_DISPLAY_NAMES)
            else f"Cartridge_{idx + 1}"
        )
        steps.append(
            DispenseStep(
                cartridge_index=idx,
                note_name=note_name,
                bottle_x_steps=cfg.bottle_positions_steps[idx],
                volume_ml=float(vol),
                plunger_steps=int(round(float(vol) * cfg.steps_per_ml)),
            )
        )
    return steps
