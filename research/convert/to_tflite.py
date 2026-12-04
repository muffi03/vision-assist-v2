"""ONNX → TFLite conversion with numeric validation (SI-4, step 2 of the pipeline).

This is the stage that produces the artefact the device actually runs, so it is
the one most worth distrusting. Two things change here that silently break
everything downstream if missed:

  * Layout. onnx2tf rewrites NCHW to NHWC. The Android capture path must feed
    NHWC, and a tensor fed in the wrong layout produces plausible garbage rather
    than an error.
  * Numerics. fp32 TFLite should track ONNX closely; anything else means an
    operator was approximated during conversion.

Both are checked against the ONNX stage, which was itself checked against
PyTorch in export.py. The chain is therefore unbroken from the original weights.

Run:
    python -m research.convert.to_tflite yolo
    python -m research.convert.to_tflite --all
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

ONNX_DIR = Path("models/onnx")
TFLITE_DIR = Path("models/tflite")
WORK = Path("models/_onnx2tf_work")

REL_WARN = 1e-4
REL_FAIL = 1e-2

# name -> (onnx file, NCHW sample shape)
MODELS = {
    "yolo":      ("yolov8n.onnx",                  (1, 3, 640, 640)),
    # Smaller detector input: the detector runs every frame and dominates the
    # frame budget, and FLOPs fall with the square of the edge.
    "yolo416":   ("yolov8n_416.onnx",              (1, 3, 416, 416)),
    "midas":     ("midas_small.onnx",              (1, 3, 256, 256)),
    "segformer": ("segformer_b0_cityscapes.onnx",  (1, 3, 384, 512)),
    "segformer_ade": ("segformer_b0_ade.onnx",     (1, 3, 384, 512)),
    # Smaller segmenter: cost falls with the pixel count, and segmentation is
    # the stage that sets the frame budget.
    "segformer_ade_384": ("segformer_b0_ade_384x288.onnx", (1, 3, 288, 384)),
}


@dataclass
class TFLiteResult:
    name: str
    path: Path
    onnx_mb: float
    tflite_mb: float
    onnx_shape: tuple
    tflite_shape: tuple
    layout_note: str
    rel_diff: float
    max_abs_diff: float
    seconds: float

    @property
    def verdict(self) -> str:
        if self.rel_diff > REL_FAIL:
            return "FAIL"
        if self.rel_diff > REL_WARN:
            return "WARN"
        return "PASS"

    def report(self) -> str:
        delta = self.tflite_mb - self.onnx_mb
        return (
            f"  [{self.verdict}] {self.name}\n"
            f"        tflite     {self.path}  ({self.tflite_mb:.1f} MB, "
            f"{delta:+.1f} MB vs onnx)\n"
            f"        input      onnx {self.onnx_shape} -> tflite {self.tflite_shape}\n"
            f"        layout     {self.layout_note}\n"
            f"        rel error  {self.rel_diff:.3e}   max |Δ| {self.max_abs_diff:.3e}\n"
            f"        convert    {self.seconds:.1f} s"
        )


def _onnx_run(path: Path, sample_nchw: np.ndarray) -> list[np.ndarray]:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: sample_nchw})


def _tflite_run(path: Path, sample_nhwc: np.ndarray) -> tuple[list[np.ndarray], tuple]:
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=str(path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    want = tuple(inp["shape"])
    data = sample_nhwc
    if tuple(data.shape) != want:
        interp.resize_tensor_input(inp["index"], data.shape, strict=False)
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
    interp.set_tensor(inp["index"], data.astype(inp["dtype"]))
    interp.invoke()
    outs = [interp.get_tensor(d["index"]) for d in interp.get_output_details()]
    return outs, want


def _align(ref: np.ndarray, got: np.ndarray) -> np.ndarray | None:
    """Bring a TFLite output back into the ONNX tensor layout, if we can."""
    if ref.shape == got.shape:
        return got
    if ref.ndim == got.ndim == 4 and ref.shape == (got.shape[0], got.shape[3],
                                                   got.shape[1], got.shape[2]):
        return got.transpose(0, 3, 1, 2)          # NHWC -> NCHW
    if ref.ndim == got.ndim == 3 and ref.shape == (got.shape[0], got.shape[2],
                                                   got.shape[1]):
        return got.transpose(0, 2, 1)
    if sorted(ref.shape) == sorted(got.shape):
        with contextlib.suppress(ValueError):
            return got.reshape(ref.shape)
    return None


def convert(name: str) -> TFLiteResult:
    import onnx2tf

    onnx_name, nchw = MODELS[name]
    src = ONNX_DIR / onnx_name
    if not src.exists():
        raise FileNotFoundError(f"{src} — run research.convert.export first")

    TFLITE_DIR.mkdir(parents=True, exist_ok=True)
    work = WORK / name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    start = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        onnx2tf.convert(
            input_onnx_file_path=str(src),
            output_folder_path=str(work),
            copy_onnx_input_output_names_to_tflite=True,
            non_verbose=True,
        )
    seconds = time.time() - start

    produced = sorted(work.glob("*_float32.tflite")) or sorted(work.glob("*.tflite"))
    if not produced:
        raise RuntimeError(f"onnx2tf produced no .tflite for {name}\n{buf.getvalue()[-800:]}")
    target = TFLITE_DIR / f"{src.stem}_fp32.tflite"
    shutil.copy(produced[0], target)

    rng = np.random.default_rng(0)
    sample_nchw = rng.random(nchw, dtype=np.float32)
    sample_nhwc = sample_nchw.transpose(0, 2, 3, 1)

    onnx_out = _onnx_run(src, sample_nchw)
    tfl_out, tfl_in_shape = _tflite_run(target, sample_nhwc)

    ref = onnx_out[0]
    aligned = next((a for a in (_align(ref, o) for o in tfl_out) if a is not None), None)
    if aligned is None:
        shapes = [o.shape for o in tfl_out]
        raise RuntimeError(f"{name}: no TFLite output matches ONNX {ref.shape}; got {shapes}")

    diff = np.abs(ref.astype(np.float64) - aligned.astype(np.float64))
    rng_ref = float(ref.max() - ref.min())
    note = ("NCHW -> NHWC — the device must feed NHWC"
            if tuple(tfl_in_shape) != nchw else "unchanged")

    return TFLiteResult(
        name=name,
        path=target,
        onnx_mb=src.stat().st_size / 1e6,
        tflite_mb=target.stat().st_size / 1e6,
        onnx_shape=nchw,
        tflite_shape=tuple(int(v) for v in tfl_in_shape),
        layout_note=note,
        rel_diff=float(diff.max()) / max(rng_ref, 1e-9),
        max_abs_diff=float(diff.max()),
        seconds=seconds,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert ONNX models to TFLite fp32 (SI-4).")
    ap.add_argument("model", nargs="?", choices=sorted(MODELS))
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if not args.all and not args.model:
        ap.error("name a model or pass --all")

    names = sorted(MODELS) if args.all else [args.model]
    print("ONNX → TFLite fp32 · validated against the ONNX stage\n")

    failures = 0
    for n in names:
        try:
            r = convert(n)
        except Exception as exc:                      # noqa: BLE001
            failures += 1
            print(f"  [ERROR] {n}: {type(exc).__name__}: {exc}\n")
            continue
        print(r.report(), "\n")
        if r.verdict == "FAIL":
            failures += 1

    print(f"{len(names) - failures}/{len(names)} converted within tolerance")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
