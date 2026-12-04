"""Pareto analysis over the measured configuration space (FR-E8, FR-E10).

The sweeps record every (model, variant, backend) the project can run. This
turns those rows into the thing the design-space question actually asks: which
configurations are *not dominated* — no other configuration is both faster and
smaller — and what the whole pipeline costs once the three stages are combined
under the frame schedule.

Two levels:

  stage   one model at a time, minimising p95 latency and file size
  system  a detector, a depth model and a segmenter together, minimising
          amortised per-frame inference and total resident model size

p95 rather than p50 throughout, because NFR-P1 is a bound on the tail and a
median hides exactly the frames that break it.

Run:
    python -m research.analysis.pareto
"""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BENCH = Path("docs/benchmarks")
OUT_MD = BENCH / "pareto.md"

# The live schedule (FR-B4): detection every frame, depth every second,
# segmentation every fourth.
RATES = {"detector": 1, "depth": 2, "segmenter": 4}

# Which segmenter variants can answer FR-B8's door and stairway classes.
# A configuration that is faster because it dropped a capability is not
# cheaper for the same job, and the frontier would otherwise imply it is.
ADE_ONLY = {"ade-fp32"}


def load() -> pd.DataFrame:
    frames = []
    for csv in sorted(BENCH.glob("*sweep.csv")):
        df = pd.read_csv(csv)
        df["source"] = csv.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[pd.to_numeric(df["p95_ms"], errors="coerce").notna()].copy()
    df["p95_ms"] = df["p95_ms"].astype(float)
    df["p50_ms"] = df["p50_ms"].astype(float)
    df["size_mb"] = df["size_mb"].astype(float)
    # The backend that actually ran, not the one asked for: a row that fell
    # back to CPU describes CPU, and labelling it GPU would corrupt the
    # comparison the whole project rests on (FR-E5).
    df["config"] = df["variant"] + " / " + df["actual"]
    return df


def frontier(points: list[tuple], keys=(0, 1)) -> list[tuple]:
    """Non-dominated points, minimising every key."""
    out = []
    for p in points:
        if not any(
            all(q[k] <= p[k] for k in keys) and any(q[k] < p[k] for k in keys)
            for q in points
        ):
            out.append(p)
    return sorted(out, key=lambda p: p[keys[0]])


def stage_tables(df: pd.DataFrame) -> str:
    md = ["## Stage frontiers\n",
          "Minimising p95 latency and model size, per device and stage. "
          "`*` marks a non-dominated configuration.\n"]
    for device, per_device in df.groupby("device"):
        md.append(f"\n### {device}\n")
        for stage in ("detector", "depth", "segmenter"):
            rows = per_device[per_device["model"] == stage]
            if rows.empty:
                continue
            pts = [
                (float(r.p95_ms), float(r.size_mb), r.config)
                for r in rows.itertuples()
            ]
            best = {p[2] for p in frontier(pts)}
            md.append(f"\n**{stage}**\n")
            md.append("| | configuration | p95 ms | size MB |")
            md.append("|---|---|---:|---:|")
            for p95, mb, cfg in sorted(pts):
                mark = "*" if cfg in best else ""
                md.append(f"| {mark} | {cfg} | {p95:.0f} | {mb:.1f} |")
    return "\n".join(md) + "\n"


def system_table(df: pd.DataFrame, device: str) -> tuple[str, list]:
    """Whole-pipeline cost for every combination that can actually run."""
    d = df[df["device"] == device]
    stages = {s: d[d["model"] == s] for s in RATES}
    if any(v.empty for v in stages.values()):
        return "", []

    combos = []
    for det, dep, seg in itertools.product(
        stages["detector"].itertuples(),
        stages["depth"].itertuples(),
        stages["segmenter"].itertuples(),
    ):
        frame_ms = (
            det.p95_ms / RATES["detector"]
            + dep.p95_ms / RATES["depth"]
            + seg.p95_ms / RATES["segmenter"]
        )
        size_mb = det.size_mb + dep.size_mb + seg.size_mb
        combos.append(
            (
                frame_ms,
                size_mb,
                f"{det.config} + {dep.config} + {seg.config}",
                seg.variant in ADE_ONLY,
            )
        )

    best = {c[2] for c in frontier(combos)}
    doors = [c for c in combos if c[3]]
    no_doors = [c for c in combos if not c[3]]
    best_doors = {c[2] for c in frontier(doors)} if doors else set()

    # Total size is near-constant across the space — MiDaS alone is 66 MB of
    # whatever a combination weighs — so a frontier over (latency, size)
    # collapses onto the fastest point and says nothing. The axis that does
    # vary is capability, so the honest comparison is the cheapest
    # configuration that keeps FR-B8's doors against the cheapest that drops
    # them.
    sizes = sorted(c[1] for c in combos)
    cheapest_doors = min(doors, key=lambda c: c[0]) if doors else None
    cheapest_any = min(no_doors, key=lambda c: c[0]) if no_doors else None

    md = [
        f"\n## System frontier — {device}\n",
        "Amortised inference per frame at rates "
        f"({RATES['detector']}, {RATES['depth']}, {RATES['segmenter']}), against "
        "total resident model size. This is inference only: capture, fusion and "
        "the audio path are measured separately and sit on top of it.\n",
        "\n`*` non-dominated overall. `D` non-dominated among configurations "
        "that keep FR-B8's doors and stairways — a frontier point that dropped "
        "the ADE20K segmenter is faster at a different job, not the same one.\n",
        "\n| | | amortised ms | fps | size MB | configuration |",
        "|---|---|---:|---:|---:|---|",
    ]
    for ms, mb, name, is_ade in sorted(combos)[:14]:
        a = "*" if name in best else ""
        b = "D" if name in best_doors else ""
        md.append(f"| {a} | {b} | {ms:.0f} | {1000 / ms:.1f} | {mb:.0f} | {name} |")
    md.append(f"\n{len(combos)} combinations evaluated. Total model size spans "
              f"only {sizes[0]:.0f}–{sizes[-1]:.0f} MB, because MiDaS is 66 MB of "
              "every one of them, so size is effectively a constant and the "
              f"frontier over (latency, size) degenerates to {len(best)} point. "
              "**Size is not a useful second objective on this hardware; "
              "capability is.**\n")

    if cheapest_doors and cheapest_any:
        delta = cheapest_doors[0] - cheapest_any[0]
        pct = 100 * delta / cheapest_any[0]
        md.append(
            "\n### What doors and stairways cost\n\n"
            f"- cheapest configuration overall: **{cheapest_any[0]:.0f} ms/frame** "
            f"({1000 / cheapest_any[0]:.1f} fps) — `{cheapest_any[2]}`\n"
            f"- cheapest that keeps doors and stairways: **{cheapest_doors[0]:.0f} ms/frame** "
            f"({1000 / cheapest_doors[0]:.1f} fps) — `{cheapest_doors[2]}`\n"
            f"- **the ADE20K segmenter costs {delta:.0f} ms per frame, {pct:.0f}%**\n\n"
            "That is the project's central trade-off stated as a number. The "
            "cheaper configuration is not better at the same job: it cannot see "
            "a door, which is one of the two FR-B8 classes a cane finds latest.\n"
        )
        if device == "SM-F766B":
            measured_fps = 4.05
            measured_ms = 1000 / measured_fps
            overhead = measured_ms - cheapest_doors[0]
            md.append(
                "\n### Predicted against measured\n\n"
                f"The door-capable configuration above is the one the live "
                f"profile runs. Its {cheapest_doors[0]:.0f} ms of inference "
                f"predicts {1000 / cheapest_doors[0]:.1f} fps; the app measured "
                f"**{measured_fps:.2f} fps**, a {measured_ms:.0f} ms frame. The "
                f"**{overhead:.0f} ms difference is everything that is not "
                "inference** — capture and colour conversion, the fusion and "
                "tracking pass, cue synthesis, the audio write and the preview "
                "overlay.\n\n"
                "Quoting the inference figure as a frame rate would overstate "
                "the system by about 80%. It is reported here as the ceiling "
                "the models impose, not as a result.\n"
            )
    return "\n".join(md), combos


def plot_stages(df: pd.DataFrame, device: str, path: Path) -> None:
    """p95 latency per configuration, grouped by stage and coloured by backend.

    A scatter against model size was the obvious figure and the wrong one:
    within a stage the variants differ by a few hundred kilobytes against
    tens of megabytes, so size is a constant and the frontier is one point.
    Latency is the axis that varies, and the backend is what moves it.
    """
    d = df[df["device"] == device]
    colours = {"GPU": "#0E7490", "CPU": "#64748B", "NNAPI": "#C2410C"}
    stages = [s for s in ("detector", "depth", "segmenter") if not d[d["model"] == s].empty]
    heights = [len(d[d["model"] == s]) for s in stages]
    fig, axes = plt.subplots(
        len(stages), 1, figsize=(8.4, 0.34 * sum(heights) + 1.9),
        gridspec_kw={"height_ratios": heights},
    )
    if len(stages) == 1:
        axes = [axes]

    for ax, stage in zip(axes, stages):
        rows = d[d["model"] == stage].sort_values("p95_ms", ascending=False)
        labels = [f"{r.variant} · {r.actual}" for r in rows.itertuples()]
        values = [float(r.p95_ms) for r in rows.itertuples()]
        bar_colours = [colours.get(r.actual, "#94A3B8") for r in rows.itertuples()]
        ax.barh(labels, values, color=bar_colours, height=0.68, zorder=3)
        for y, v in enumerate(values):
            ax.text(v + max(values) * 0.012, y, f"{v:.0f}", va="center",
                    fontsize=8, color="#1E293B")
        ax.set_title(stage, fontsize=10, loc="left")
        ax.tick_params(labelsize=8)
        ax.grid(axis="x", alpha=0.25, zorder=0)
        ax.set_xlim(0, max(values) * 1.14)

    axes[-1].set_xlabel("p95 latency (ms), lower is better")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours.values()]
    axes[0].legend(handles, colours.keys(), fontsize=8, loc="lower right",
                   title="backend that ran", title_fontsize=8)
    fig.suptitle(f"Per-stage configuration cost — {device}", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_system(combos: list, device: str, path: Path) -> None:
    front = frontier(combos)
    doors = [c for c in combos if c[3]]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.scatter([c[0] for c in combos], [c[1] for c in combos], s=30,
               color="#CBD5E1", zorder=2, label="all combinations")
    ax.scatter([c[0] for c in doors], [c[1] for c in doors], s=34,
               color="#0E7490", zorder=3, label="keeps doors and stairways")
    ax.plot([c[0] for c in front], [c[1] for c in front], "-o", color="#C2410C",
            markersize=7, linewidth=1.7, zorder=4, label="Pareto frontier")
    # NFR-P2 asks for 10 fps sustained from the detector; as a whole-pipeline
    # reference that is a 100 ms frame.
    ax.axvline(100, color="#334155", linestyle="--", linewidth=1,
               label="100 ms frame (10 fps)")
    ax.set_xlabel("amortised inference per frame (ms, p95)")
    ax.set_ylabel("total resident model size (MB)")
    ax.set_title(f"Pipeline configuration space — {device}", fontsize=12)
    ax.grid(alpha=0.25, zorder=0)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    df = load()
    md = ["# Pareto analysis of the configuration space",
          "",
          "Generated by `research/analysis/pareto.py` from the sweep CSVs in "
          "this directory. Rows whose model failed to run are excluded; rows "
          "are attributed to the backend that *actually* ran, not the one "
          "requested, so a silent CPU fallback cannot appear as acceleration "
          "(FR-E5).",
          ""]
    md.append(stage_tables(df))

    devices = sorted(df["device"].unique())
    for device in devices:
        text, combos = system_table(df, device)
        if not combos:
            continue
        md.append(text)
        slug = device.lower().replace(" ", "-")
        plot_stages(df, device, BENCH / f"pareto-stages-{slug}.png")
        plot_system(combos, device, BENCH / f"pareto-system-{slug}.png")
        md.append(f"![stage frontiers](pareto-stages-{slug}.png)\n")
        md.append(f"![system frontier](pareto-system-{slug}.png)\n")

    OUT_MD.write_text("\n".join(md))
    print(f"wrote {OUT_MD}")
    for p in sorted(BENCH.glob("pareto-*.png")):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
