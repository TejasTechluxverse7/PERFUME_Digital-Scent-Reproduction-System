"""Tests for framed serial packet encoding, CRC-16 checks, and gantry dry-run."""

from __future__ import annotations

import numpy as np
import pytest

from digital_scent.config import HardwareConfig
from digital_scent.hardware import (
    ScentDispenserController,
    crc16_ccitt,
    decode_dispense_packet,
    encode_dispense_packet,
    plan_dispense_sequence,
)


def test_crc16_ccitt_standard_vector() -> None:
    assert crc16_ccitt(b"123456789") == 0x29B1


def test_packet_encode_decode_and_micro_dose_threshold() -> None:
    cfg = HardwareConfig()
    volumes = np.zeros(25, dtype=np.float32)
    volumes[0] = 1.5
    volumes[6] = 0.02  # Below min_dose_ml=0.05 -> zeroed
    volumes[22] = 0.8

    packet = encode_dispense_packet(volumes, config=cfg)
    assert len(packet) == 106

    decoded = decode_dispense_packet(packet, config=cfg)
    assert decoded[0] == pytest.approx(1.5)
    assert decoded[6] == pytest.approx(0.0)
    assert decoded[22] == pytest.approx(0.8)


def test_packet_corruption_and_safety_bounds() -> None:
    cfg = HardwareConfig()
    volumes = np.zeros(25, dtype=np.float32)
    volumes[0] = 1.0
    packet = bytearray(encode_dispense_packet(volumes, config=cfg))

    # Flip one payload bit -> CRC mismatch
    corrupted = bytes(packet[:10] + bytes([packet[10] ^ 0xFF]) + packet[11:])
    with pytest.raises(ValueError, match="CRC-16 mismatch"):
        decode_dispense_packet(corrupted, config=cfg)

    # Bad magic
    with pytest.raises(ValueError, match="magic"):
        decode_dispense_packet(b"\x00\x00" + bytes(packet[2:]), config=cfg)

    # Negative or over-capacity volumes rejected
    neg = volumes.copy()
    neg[1] = -0.1
    with pytest.raises(ValueError, match="negative"):
        encode_dispense_packet(neg, config=cfg)

    over = volumes.copy()
    over[1] = cfg.max_syringe_ml + 1.0
    with pytest.raises(ValueError, match="capacity"):
        encode_dispense_packet(over, config=cfg)


def test_motion_planning_and_controller_dry_run() -> None:
    volumes = np.zeros(25, dtype=np.float32)
    volumes[0] = 1.25
    volumes[12] = 0.75

    steps = plan_dispense_sequence(volumes)
    assert len(steps) == 2
    assert steps[0].cartridge_index == 0
    assert steps[0].plunger_steps == 250
    assert steps[1].cartridge_index == 12
    assert steps[1].plunger_steps == 150

    controller = ScentDispenserController(dry_run=True)
    report = controller.dispense(volumes)
    assert report.dry_run is True
    assert report.packet_bytes == 106
    assert report.total_volume_ml == pytest.approx(2.0)
    assert report.acknowledgement == "SIMULATED_OK:2_CARTRIDGES"
