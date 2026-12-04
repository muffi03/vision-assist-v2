"""Build the compressed-variant matrix (FR-E1) and validate every artefact.

One onnx2tf pass per model emits whatever precisions it can lower, and this
harvests all of them. Not every model survives every precision — int8 lowering
fails on some graphs — and that is recorded rather than hidden, because which
models resist quantization is itself a finding for the design-space study.

Two figures per variant, and they are not equally trustworthy:

  * Size is real and calibration-independent.
  * Output deviation depends on the calibration set. Calibrating out-of-domain
    and deploying on Indian pedestrian scenes is the standard route to a good
    benchmark number and a bad device, so deviation is marked INDICATIVE below
    CALIBRATION_MIN images (Q-3).

Run:  python -m research.compression.build_variants --all
"""

from __future__ import annotations

import argparse
import contextlib
import io
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ONNX_DIR = Path("models/onnx")
TFLITE_DIR = Path("models/tflite")
WORK = Path("models/_variant_work")
CALIB = Path("models/_calibration")
SAMPLES = Path("data/samples")

CALIBRATION_MIN = 100

# name -> (onnx file, input op, NHWC hw)
MODELS = {
    "yolov8n":                 ("yolov8n.onnx",                 "images", (640, 640)),
    "midas_small":             ("midas_small.onnx",             "image",  (256, 256)),
    "segformer_b0_cityscapes": ("segformer_b0_cityscapes.onnx", "image",  (384, 512)),
}

# onnx2tf suffix -> the variantId this project uses everywhere else
PRECISIONS = {
    "_float32": "fp32",
    "_float16": "fp16",
    "_integer_quant": "int8-ptq",
    "_full_integer_quant": "int8-ptq-full",
}


@dataclass
class Variant:
    model: str
    precision: str
    path: Path
    mb: float
    baseline_mb: float
    rel_change: float | None
    note: str = ""

    @property
    def variant_id(self) -> str:
        return f"{self.model}-{self.precision}"

    @property
    def shrink(self) -> float:
        return 100 * (1 - self.mb / self.baseline_mb) if self.baseline_mb else 0.0


def _build_calibration() -> tuple[dict[str, Path], int]:
    """All calibration arrays, built BEFORE any conversion runs.

    onnx2tf leaves process state that breaks later image decoding, so every
    frame is read up front and nothing touches the sample directory afterwards.
    """
    images = sorted(SAMPLES.glob("*.jpg")) + sorted(SAMPLES.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"no calibration images in {SAMPLES}")
    CALIB.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, (_, _, (h, w)) in MODELS.items():
        stack = np.stack([
            np.asarray(Image.open(p).convert("RGB").resize((w, h), Image.BILINEAR),
                       dtype=np.float32) / 255.0
            for p in images
        ])
        out = CALIB / f"{name}_calib.npy"
        np.save(out, stack)
        paths[name] = out
    return paths, len(images)


class HostUnsupported(RuntimeError):
    """A variant that is valid on device but cannot execute on this host."""


def _classify(err: str) -> str:
    """Say why a variant would not run, so a blank cell never looks like a bug."""
    if "input_type == kTfLiteFloat32" in err:
        # fp16 artefacts carry float16 input/output. The CPU reference conv
        # kernel only accepts float32, so these run under the GPU delegate on
        # device and nowhere on a desktop CPU. Expected, not a defect.
        return "GPU delegate only"
    if "delegate TRANSPOSE" in err or "params.scale" in err:
        # onnx2tf wraps the NCHW->NHWC rewrite in TRANSPOSE nodes XNNPACK will
        # not take, and the reference path then trips a quant-scale assertion.
        return "int8 lowering unsupported"
    return err.split("\n")[0][:34]


def _run(path: Path, sample: np.ndarray) -> list[np.ndarray]:
    from ai_edge_litert.interpreter import Interpreter
    try:
        interp = Interpreter(model_path=str(path))
        interp.allocate_tensors()
    except Exception as exc:                            # noqa: BLE001
        raise HostUnsupported(_classify(str(exc))) from exc
    inp = interp.get_input_details()[0]
    data = sample
    if inp["dtype"] != np.float32:
        scale, zero = inp["quantization"]
        data = (sample / scale + zero).astype(inp["dtype"]) if scale \
            else sample.astype(inp["dtype"])
    interp.set_tensor(inp["index"], data)
    try:
        interp.invoke()
    except Exception as exc:                            # noqa: BLE001
        raise HostUnsupported(_classify(str(exc))) from exc
    outs = []
    for d in interp.get_output_details():
        t = interp.get_tensor(d["index"])
        scale, zero = d["quantization"]
        outs.append((t.astype(np.float32) - zero) * scale if scale else t.astype(np.float32))
    return outs


def build(name: str, calib: Path) -> tuple[list[Variant], list[str]]:
    import onnx2tf

    onnx_name, op_name, hw = MODELS[name]
    src = ONNX_DIR / onnx_name
    if not src.exists():
        raise FileNotFoundError(f"{src} — run research.convert.export first")

    work = WORK / name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    buf = io.StringIO()
    missing: list[str] = []
    with contextlib.suppress(Exception), contextlib.redirect_stdout(buf), \
            contextlib.redirect_stderr(buf):
        onnx2tf.convert(
            input_onnx_file_path=str(src),
            output_folder_path=str(work),
            output_integer_quantized_tflite=True,
            custom_input_op_name_np_data_path=[[op_name, str(calib), 0.0, 1.0]],
            copy_onnx_input_output_names_to_tflite=True,
            non_verbose=True,
        )

    TFLITE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sample = rng.random((1, hw[0], hw[1], 3), dtype=np.float32)

    # fp32 is the reference every other precision is compared against
    fp32_src = work / f"{src.stem}_float32.tflite"
    if not fp32_src.exists():
        raise RuntimeError(f"{name}: onnx2tf produced no float32 baseline")
    fp32_dst = TFLITE_DIR / f"{src.stem}_fp32.tflite"
    shutil.copy(fp32_src, fp32_dst)
    ref = _run(fp32_dst, sample)[0]
    baseline_mb = fp32_dst.stat().st_size / 1e6

    variants = [Variant(name, "fp32", fp32_dst, baseline_mb, baseline_mb, 0.0)]

    for suffix, precision in PRECISIONS.items():
        if precision == "fp32":
            continue
        produced = work / f"{src.stem}{suffix}.tflite"
        if not produced.exists():
            missing.append(precision)
            continue
        dst = TFLITE_DIR / f"{src.stem}_{precision}.tflite"
        shutil.copy(produced, dst)
        rel, note = None, ""
        try:
            got = next((o for o in _run(dst, sample) if o.shape == ref.shape), None)
            if got is not None:
                d = np.abs(ref.astype(np.float64) - got.astype(np.float64))
                rel = float(d.max()) / max(float(ref.max() - ref.min()), 1e-9)
            else:
                note = "output shape mismatch"
        except HostUnsupported as exc:
            note = str(exc)
        variants.append(Variant(name, precision, dst, dst.stat().st_size / 1e6,
                                baseline_mb, rel, note))
    return variants, missing


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the compressed-variant matrix (FR-E1).")
    ap.add_argument("model", nargs="?", choices=sorted(MODELS))
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if not args.all and not args.model:
        ap.error("name a model or pass --all")

    calib_paths, n_images = _build_calibration()
    names = sorted(MODELS) if args.all else [args.model]

    print(f"Compressed-variant matrix · FR-E1 · calibrated on {n_images} image(s)\n")
    print(f"  {'variantId':<44}{'MB':>7}{'shrink':>9}   {'output Δ / status':<26}")
    print("  " + "-" * 88)

    total, all_missing = [], {}
    for n in names:
        try:
            variants, missing = build(n, calib_paths[n])
        except Exception as exc:                       # noqa: BLE001
            print(f"  [ERROR] {n}: {type(exc).__name__}: {exc}")
            continue
        if missing:
            all_missing[n] = missing
        for v in variants:
            delta = f"{v.rel_change * 100:.2f}%" if v.rel_change is not None else v.note or "—"
            shrink = "baseline" if v.precision == "fp32" else f"{v.shrink:.0f}%"
            print(f"  {v.variant_id:<44}{v.mb:>7.1f}{shrink:>9}   {delta:<26}")
            total.append(v)
        print()

    by_prec: dict[str, float] = {}
    for v in total:
        by_prec[v.precision] = by_prec.get(v.precision, 0.0) + v.mb
    if by_prec:
        print("  pipeline totals")
        base = by_prec.get("fp32", 0.0)
        for p, mb in sorted(by_prec.items(), key=lambda t: -t[1]):
            note = "" if p == "fp32" else f"   ({100 * (1 - mb / base):.0f}% smaller)"
            print(f"    {p:<16}{mb:>7.1f} MB{note}")

    print(f"\n  {len(total)} variants built")
    if all_missing:
        print("\n  int8 lowering failed for:")
        for n, miss in all_missing.items():
            print(f"    {n:<28} missing {', '.join(miss)}")
        print("    — an onnx2tf graph limitation, not a project decision.")
        print("      Options: ai-edge-torch (PyTorch→TFLite direct), or accept")
        print("      fp16 for these models and record why in the study.")
    if n_images < CALIBRATION_MIN:
        print(f"\n  Output Δ is INDICATIVE — {n_images} calibration image(s), "
              f"not the {CALIBRATION_MIN}+ in-domain frames Q-3 must supply.")
        print("  Sizes above are unaffected by this and are final.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
