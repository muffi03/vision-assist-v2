"""Automated benchmark harness (FR-E2 to FR-E7).

Risk R-6 in the PRD is that the benchmark matrix becomes too large to run by
hand near the deadline, and the stated mitigation is that this harness exists
before the models are final. So the matrix generation and the result schema
below are usable now, against stub measurements, and only the device-facing
measurement calls need filling in later.

Run the matrix:
    python -m research.benchmark.harness --device pixel-7a --out runs/matrix.csv
List it without executing:
    python -m research.benchmark.harness --dry-run
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass
from pathlib import Path

from research.benchmark.schema import BenchmarkRow, write_rows


@dataclass(frozen=True)
class MatrixPoint:
    """One configuration to measure."""

    detector_variant: str
    depth_variant: str
    segmenter_variant: str
    detect_every_nth: int
    depth_every_nth: int
    segment_every_nth: int
    input_width: int
    input_height: int

    @property
    def config_id(self) -> str:
        return (
            f"{self.detector_variant}|{self.depth_variant}|{self.segmenter_variant}"
            f"@{self.input_width}x{self.input_height}"
            f"/{self.detect_every_nth}-{self.depth_every_nth}-{self.segment_every_nth}"
        )


def build_matrix() -> list[MatrixPoint]:
    """Generates the configuration matrix.

    Deliberately not a full cross product: quantisation is applied uniformly
    across the three models rather than mixing precisions, because mixed-precision
    combinations multiply the run count without isolating a variable the study
    can draw a conclusion from. PRD target is >= 8 pipeline configurations.
    """
    precisions = ["fp16", "int8-ptq", "int8-qat"]
    schedules = [(1, 3, 5), (1, 2, 4), (1, 4, 8)]
    resolutions = [(640, 480), (416, 416)]

    points = []
    for precision, (d, dp, sg), (w, h) in itertools.product(precisions, schedules, resolutions):
        points.append(MatrixPoint(
            detector_variant=f"yolov8n-{precision}",
            depth_variant=f"midas-small-{precision}",
            segmenter_variant=f"deeplabv3-mnv3-{precision}",
            detect_every_nth=d, depth_every_nth=dp, segment_every_nth=sg,
            input_width=w, input_height=h,
        ))
    return points


def measure(point: MatrixPoint, device: str, soak_minutes: int = 15) -> BenchmarkRow:
    """Measures one configuration on the target device.

    The soak is not optional (FR-E6). Risk R-2 is that thermal throttling
    collapses throughput after a few minutes, which a short run would miss
    entirely — a configuration that hits 15 fps for thirty seconds and 6 fps
    after ten minutes is a failed configuration, and only the soak reveals it.
    """
    raise NotImplementedError(
        "FR-E2: drive the on-device runner over adb, collect the LatencyRecorder "
        "CSV (FR-E3), sample battery stats for energy (FR-E4), and evaluate "
        "accuracy against the held-out set (FR-E5)."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the benchmark matrix (FR-E2).")
    parser.add_argument("--device", default="unknown", help="target device identifier")
    parser.add_argument("--out", type=Path, default=Path("research/benchmark/runs/matrix.csv"))
    parser.add_argument("--soak-minutes", type=int, default=15, help="FR-E6 sustained run length")
    parser.add_argument("--dry-run", action="store_true", help="list the matrix without measuring")
    args = parser.parse_args()

    matrix = build_matrix()
    print(f"{len(matrix)} configurations (PRD target: >= 8)")

    if args.dry_run:
        for p in matrix:
            print(f"  {p.config_id}")
        return 0

    completed = []
    for i, point in enumerate(matrix, 1):
        print(f"[{i}/{len(matrix)}] {point.config_id}")
        try:
            completed.append(measure(point, args.device, args.soak_minutes))
        except NotImplementedError as exc:
            print(f"  not yet implemented: {exc}")
            return 1
        # Write incrementally: a matrix this long will be interrupted at least
        # once, and losing eight hours of soak runs to a crash is unrecoverable
        # near the deadline.
        write_rows(args.out, completed[-1:])

    print(f"\nwrote {len(completed)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
