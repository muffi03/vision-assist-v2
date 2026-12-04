"""Tests for the Pareto frontier computation (FR-E8).

Runnable with no dependencies:  python -m research.analysis.test_pareto
"""

from __future__ import annotations

from research.analysis.pareto import PRESETS, dominates, frontier, select_operating_point
from research.benchmark.schema import BenchmarkRow


def row(config_id: str, **overrides) -> BenchmarkRow:
    """A feasible baseline row; overrides set the axes under test."""
    base = dict(
        config_id=config_id,
        detector_variant="yolov8n-fp16",
        depth_variant="midas-small-fp16",
        segmenter_variant="deeplabv3-mnv3-fp16",
        detect_every_nth=1, depth_every_nth=3, segment_every_nth=5,
        input_width=640, input_height=480, device="pixel-7a",
        map_50_95=0.40, depth_abs_rel=0.15, miou=0.70,
        detect_p50=30.0, detect_p95=45.0,
        glass_to_audio_p50=120.0, glass_to_audio_p95=200.0,
        energy_mj_per_inf=250.0, mean_power_mw=2600.0,
        initial_fps=15.0, sustained_fps=13.0,
    )
    base.update(overrides)
    return BenchmarkRow(**base)


def test_strict_domination():
    better = row("better", map_50_95=0.50, glass_to_audio_p95=180.0)
    worse = row("worse", map_50_95=0.40, glass_to_audio_p95=220.0)
    assert dominates(better, worse, ["map_50_95", "glass_to_audio_p95"])
    assert not dominates(worse, better, ["map_50_95", "glass_to_audio_p95"])


def test_tradeoff_is_not_domination():
    """The case the whole study exists to characterise: neither point wins."""
    accurate = row("accurate", map_50_95=0.50, glass_to_audio_p95=230.0)
    fast = row("fast", map_50_95=0.35, glass_to_audio_p95=150.0)
    objs = ["map_50_95", "glass_to_audio_p95"]
    assert not dominates(accurate, fast, objs)
    assert not dominates(fast, accurate, objs)


def test_identical_rows_do_not_dominate():
    """Reflexivity guard: without it, a duplicated row erases itself and its twin."""
    a, b = row("a"), row("b")
    assert not dominates(a, b, ["map_50_95"])
    assert len(frontier([a, b])) == 2


def test_frontier_drops_dominated():
    best = row("best", map_50_95=0.55, miou=0.80, glass_to_audio_p95=160.0,
               energy_mj_per_inf=200.0, sustained_fps=14.0, depth_abs_rel=0.10)
    mediocre = row("mediocre", map_50_95=0.30, miou=0.60, glass_to_audio_p95=240.0,
                   energy_mj_per_inf=300.0, sustained_fps=10.5, depth_abs_rel=0.20)
    front = frontier([best, mediocre])
    assert [r.config_id for r in front] == ["best"]


def test_infeasible_filtered_by_default():
    """A configuration missing NFR-P1 must never appear as an operating point."""
    too_slow = row("too-slow", map_50_95=0.99, glass_to_audio_p95=400.0)
    ok = row("ok")
    assert [r.config_id for r in frontier([too_slow, ok])] == ["ok"]
    # ...but remains visible when explicitly asked for, for the design-space plot.
    assert len(frontier([too_slow, ok], feasible_only=False)) == 2


def test_throttling_makes_infeasible():
    """NFR-P7: >20% throughput loss after soak disqualifies (risk R-2)."""
    throttled = row("throttled", initial_fps=20.0, sustained_fps=12.0)  # 60% retention
    assert not throttled.meets_hard_constraints()\


def test_presets_select_different_points():
    """Accuracy and power weights must actually diverge, or FR-E9 is vacuous."""
    # initial_fps is set explicitly on both: leaving it at the fixture default
    # would push the accurate configuration below the NFR-P7 retention floor and
    # silently reduce this to a single-candidate test.
    accurate = row("accurate", map_50_95=0.55, miou=0.82, depth_abs_rel=0.09,
                   glass_to_audio_p95=240.0, energy_mj_per_inf=380.0,
                   initial_fps=12.0, sustained_fps=10.2)
    thrifty = row("thrifty", map_50_95=0.33, miou=0.61, depth_abs_rel=0.19,
                  glass_to_audio_p95=140.0, energy_mj_per_inf=150.0,
                  initial_fps=18.0, sustained_fps=16.0)
    rows = [accurate, thrifty]
    assert select_operating_point(rows, PRESETS["accuracy"]).config_id == "accurate"
    assert select_operating_point(rows, PRESETS["power"]).config_id == "thrifty"


def test_empty_input_returns_none():
    assert select_operating_point([], PRESETS["accuracy"]) is None
    assert frontier([]) == []


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {t.__name__}  {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
