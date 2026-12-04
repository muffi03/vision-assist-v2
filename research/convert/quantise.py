"""Post-training quantisation of the TFLite models (FR-B5, SI-4, step 3).

onnx2tf emits a `*_float16.tflite` alongside its fp32 output, and that file is
a trap. Its *input and output tensors* are float16, not just its weights, and
no TFLite CPU kernel accepts a float16 input — `conv.cc` requires float32 or
uint8. Every such model fails at `allocate_tensors` on desktop and device
alike, which reads as "this hardware cannot do fp16" when the truth is that
the export was wrong.

Proper fp16 post-training quantisation keeps float32 I/O and stores weights as
float16, dequantising on the fly. That halves the file, is accepted by the CPU
kernels, and is what the GPU delegate wants anyway.

Run:
    python -m research.convert.quantise            # all models
    python -m research.convert.quantise yolo
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np

ONNX_DIR = Path("models/onnx")
TFLITE_DIR = Path("models/tflite")

# name -> (onnx file, fp32 tflite to compare against, NHWC sample shape)
MODELS = {
    "yolo": ("yolov8n.onnx", "yolov8n_fp32.tflite", (1, 640, 640, 3)),
    # The GPU delegate refuses the fp32 detector graph but takes the fp16 one,
    # so a smaller input is only worth having on the GPU as fp16.
    "yolo416": ("yolov8n_416.onnx", "yolov8n_416_fp32.tflite", (1, 416, 416, 3)),
    "midas": ("midas_small.onnx", "midas_small_fp32.tflite", (1, 256, 256, 3)),
    "segformer": (
        "segformer_b0_cityscapes.onnx",
        "segformer_b0_cityscapes_fp32.tflite",
        (1, 384, 512, 3),
    ),
    "segformer_ade": (
        "segformer_b0_ade.onnx",
        "segformer_b0_ade_fp32.tflite",
        (1, 384, 512, 3),
    ),
}

# Beyond this, fp16 has changed the answer rather than merely the storage.
REL_FAIL = 1e-2


def _saved_model(onnx_path: Path, work: Path) -> Path:
    """onnx2tf writes flatbuffers directly; ask it for a SavedModel as well."""
    import onnx2tf

    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(work),
        flatbuffer_direct_output_saved_model=True,
        copy_onnx_input_output_names_to_tflite=True,
        non_verbose=True,
    )
    if not (work / "saved_model.pb").is_file():
        raise RuntimeError(f"onnx2tf produced no SavedModel in {work}")
    return work


def quantise(name: str) -> dict:
    import tensorflow as tf

    onnx_file, fp32_file, shape = MODELS[name]
    out = TFLITE_DIR / fp32_file.replace("_fp32", "_fp16-ptq")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / name
        _saved_model(ONNX_DIR / onnx_file, work)

        conv = tf.lite.TFLiteConverter.from_saved_model(str(work))
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
        blob = conv.convert()

    out.write_bytes(blob)

    # A model that will not allocate is worse than no model, and this is
    # exactly the failure the onnx2tf variant hides until runtime.
    interp = tf.lite.Interpreter(model_path=str(out))
    inp, outp = interp.get_input_details()[0], interp.get_output_details()[0]
    if inp["dtype"] != np.float32 or outp["dtype"] != np.float32:
        raise RuntimeError(
            f"{name}: expected float32 I/O, got {inp['dtype']} -> {outp['dtype']}"
        )
    interp.allocate_tensors()

    ref = tf.lite.Interpreter(model_path=str(TFLITE_DIR / fp32_file))
    ref.allocate_tensors()
    x = np.random.default_rng(0).random(shape, dtype=np.float32)
    ref.set_tensor(ref.get_input_details()[0]["index"], x)
    ref.invoke()
    a = ref.get_tensor(ref.get_output_details()[0]["index"])
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    b = interp.get_tensor(outp["index"])
    rel = float(np.abs(a - b).max() / (np.abs(a).max() + 1e-9))

    fp32_mb = (TFLITE_DIR / fp32_file).stat().st_size / 1e6
    return {
        "name": name,
        "path": out,
        "mb": len(blob) / 1e6,
        "fp32_mb": fp32_mb,
        "rel": rel,
        "verdict": "FAIL" if rel > REL_FAIL else "PASS",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", choices=list(MODELS))
    args = ap.parse_args()
    names = args.models or list(MODELS)

    failed = 0
    for name in names:
        try:
            r = quantise(name)
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
            failed += 1
            continue
        print(
            f"  [{r['verdict']}] {r['name']}\n"
            f"        {r['path']}  {r['mb']:.1f} MB "
            f"(fp32 {r['fp32_mb']:.1f} MB, {100 * r['mb'] / r['fp32_mb']:.0f}%)\n"
            f"        float32 I/O, allocates, rel error {r['rel']:.3e}"
        )
        failed += r["verdict"] == "FAIL"
    print("\n  all models quantised" if not failed else f"\n  {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
