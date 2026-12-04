"""Benchmark result schema (FR-E7).

One row per (configuration, repetition). The harness appends rows; nothing
downstream mutates them. Keeping the schema in one place matters because the
Pareto analysis, the dashboard and the profile generator all read it, and a
silently renamed column would corrupt the study's conclusions rather than
crash it.
"""

from __future__ import annotations

import csv
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

# Axes the study evaluates over (PRD section 10): accuracy, latency at p50 and
# p95, energy per inference, and sustained throughput under thermal load.
OBJECTIVES = (
    "map_50_95",           # detector accuracy, maximise (FR-E5)
    "depth_abs_rel",       # depth error, minimise (FR-E5)
    "miou",                # segmentation accuracy, maximise (FR-E5)
    "glass_to_audio_p95",  # end-to-end latency, minimise (NFR-P1)
    "energy_mj_per_inf",   # energy per inference, minimise (FR-E4)
    "sustained_fps",       # throughput after soak, maximise (FR-E6, NFR-P7)
)

# Direction of improvement for each objective. The Pareto routine is generic
# over this map, so adding an axis does not require touching the algorithm.
MAXIMISE = {
    "map_50_95": True,
    "depth_abs_rel": False,
    "miou": True,
    "glass_to_audio_p95": False,
    "energy_mj_per_inf": False,
    "sustained_fps": True,
}


@dataclass(frozen=True)
class BenchmarkRow:
    """A single measured configuration."""

    config_id: str
    detector_variant: str
    depth_variant: str
    segmenter_variant: str
    detect_every_nth: int
    depth_every_nth: int
    segment_every_nth: int
    input_width: int
    input_height: int
    device: str

    # Accuracy (FR-E5)
    map_50_95: float
    depth_abs_rel: float
    miou: float

    # Latency (FR-E3), milliseconds
    detect_p50: float
    detect_p95: float
    glass_to_audio_p50: float
    glass_to_audio_p95: float

    # Energy (FR-E4)
    energy_mj_per_inf: float
    mean_power_mw: float

    # Sustained throughput (FR-E6)
    initial_fps: float
    sustained_fps: float

    @property
    def throughput_retention(self) -> float:
        """Fraction of initial throughput retained after the soak (NFR-P7 >= 0.80)."""
        return self.sustained_fps / self.initial_fps if self.initial_fps else 0.0

    def meets_hard_constraints(self) -> bool:
        """Whether this configuration is shippable at all.

        A configuration that misses these is not a point on a trade-off curve —
        it is unusable, because a late warning is a wrong warning (PRD principle
        5). Filtering before the Pareto step keeps dominated-but-infeasible
        configurations from appearing to be viable operating points.
        """
        return (
            self.glass_to_audio_p95 <= 250.0      # NFR-P1
            and self.sustained_fps >= 10.0        # NFR-P2
            and self.throughput_retention >= 0.80  # NFR-P7
        )


FIELDNAMES = [f.name for f in dataclasses.fields(BenchmarkRow)]


def write_rows(path: Path, rows: Iterable[BenchmarkRow]) -> None:
    """Appends rows, writing the header only when creating the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(dataclasses.asdict(row))


def read_rows(path: Path) -> Iterator[BenchmarkRow]:
    """Reads rows back, coercing to the declared field types."""
    types = {f.name: f.type for f in dataclasses.fields(BenchmarkRow)}
    with path.open(newline="") as fh:
        for raw in csv.DictReader(fh):
            kwargs = {}
            for name, value in raw.items():
                if name not in types:
                    continue  # tolerate extra columns from future harness versions
                declared = types[name]
                if declared is int or declared == "int":
                    kwargs[name] = int(value)
                elif declared is float or declared == "float":
                    kwargs[name] = float(value)
                else:
                    kwargs[name] = value
            yield BenchmarkRow(**kwargs)
