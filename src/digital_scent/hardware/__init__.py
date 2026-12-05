"""Hardware serial framing protocol and gantry dispenser controller."""

from digital_scent.hardware.controller import DispenseReport, ScentDispenserController
from digital_scent.hardware.protocol import (
    PACKET_MAGIC,
    PACKET_VERSION,
    DispenseStep,
    crc16_ccitt,
    decode_dispense_packet,
    encode_dispense_packet,
    plan_dispense_sequence,
    validate_and_sanitize_volumes,
)

__all__ = [
    "DispenseReport",
    "DispenseStep",
    "PACKET_MAGIC",
    "PACKET_VERSION",
    "ScentDispenserController",
    "crc16_ccitt",
    "decode_dispense_packet",
    "encode_dispense_packet",
    "plan_dispense_sequence",
    "validate_and_sanitize_volumes",
]
