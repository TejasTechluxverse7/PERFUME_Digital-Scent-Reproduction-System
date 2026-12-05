"""Serial communication and dry-run simulator for the 3-axis fragrance gantry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from digital_scent.config import HardwareConfig
from digital_scent.hardware.protocol import (
    DispenseStep,
    encode_dispense_packet,
    plan_dispense_sequence,
)


@dataclass(frozen=True)
class DispenseReport:
    """Summary of a simulated or hardware-executed fragrance dispense operation."""

    dry_run: bool
    port: str | None
    packet_bytes: int
    steps: list[DispenseStep]
    total_volume_ml: float
    acknowledgement: str


class ScentDispenserController:
    """Interfaces with the Arduino/ESP32 AccelStepper controller or executes dry-run simulation."""

    def __init__(
        self,
        port: str | None = None,
        config: HardwareConfig | None = None,
        dry_run: bool = True,
        timeout_sec: float = 5.0,
    ) -> None:
        self.config = config or HardwareConfig()
        self.port = port
        self.dry_run = dry_run
        self.timeout_sec = timeout_sec

    def dispense(self, volumes_ml: Sequence[float] | np.ndarray) -> DispenseReport:
        """Validate, frame, and transmit (or simulate) a 25-cartridge dispense recipe."""
        packet = encode_dispense_packet(volumes_ml, config=self.config)
        steps = plan_dispense_sequence(volumes_ml, config=self.config)
        total_ml = float(sum(step.volume_ml for step in steps))

        if self.dry_run:
            return DispenseReport(
                dry_run=True,
                port=self.port,
                packet_bytes=len(packet),
                steps=steps,
                total_volume_ml=total_ml,
                acknowledgement=f"SIMULATED_OK:{len(steps)}_CARTRIDGES",
            )

        if not self.port:
            raise ValueError("Serial port must be specified when dry_run=False.")

        try:
            import serial  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "pyserial is required for live hardware control. Install with 'pip install pyserial'."
            ) from exc

        with serial.Serial(self.port, self.config.baud_rate, timeout=self.timeout_sec) as conn:
            conn.reset_input_buffer()
            conn.write(packet)
            conn.flush()
            ack = conn.readline().decode("utf-8", errors="replace").strip()

        return DispenseReport(
            dry_run=False,
            port=self.port,
            packet_bytes=len(packet),
            steps=steps,
            total_volume_ml=total_ml,
            acknowledgement=ack or "NO_RESPONSE",
        )
