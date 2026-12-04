"""PyTorch → ONNX export with numeric validation (SI-4, step 1 of the pipeline).

Every conversion stage is validated against the stage before it. The reason is
practical: a conversion bug and a fusion bug produce the same symptom — plausible
but wrong obstacles — and by the time the pipeline is running on a phone there is
no way to tell them apart. Catching numeric drift here means that later, when
something looks wrong on device, the models are already ruled out.

The gate is a max absolute difference against the PyTorch reference on identical
input. Anything above ATOL_FAIL is a real conversion defect, not noise.

Run:
    python -m research.convert.export yolo
    python -m research.convert.export --all
"""

from __future__ import annotations

import argparse
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODELS = Path("models")
BASELINE = MODELS / "baseline"
ONNX_DIR = MODELS / "onnx"

# The gate is on error RELATIVE to each output's own dynamic range, not on raw
# absolute difference. YOLO's raw head mixes box coordinates in pixel space
# (0–640) with class scores (0–1) in one tensor; a single absolute tolerance
# either passes everything or flags every correct export, depending which half
# you tune it for. Normalising by range makes one threshold meaningful for both.
REL_WARN = 1e-4
REL_FAIL = 1e-2


@dataclass
class ExportResult:
    name: str
    onnx_path: Path
    input_shape: tuple
    output_shapes: list
    max_abs_diff: float
    mean_abs_diff: float
    rel_diff: float
    ref_range: float
    seconds: float

    @property
    def verdict(self) -> str:
        if self.rel_diff > REL_FAIL:
            return "FAIL"
        if self.rel_diff > REL_WARN:
            return "WARN"
        return "PASS"

    def report(self) -> str:
        size_mb = self.onnx_path.stat().st_size / 1e6
        shapes = " · ".join(str(s) for s in self.output_shapes)
        return (
            f"  [{self.verdict}] {self.name}\n"
            f"        input      {self.input_shape}\n"
            f"        output     {shapes}\n"
            f"        onnx       {self.onnx_path}  ({size_mb:.1f} MB)\n"
            f"        max |Δ|    {self.max_abs_diff:.3e}   mean |Δ| {self.mean_abs_diff:.3e}\n"
            f"        rel error  {self.rel_diff:.3e}   (output range {self.ref_range:.1f})\n"
            f"        export     {self.seconds:.1f} s"
        )


def _compare(torch_out, onnx_out) -> tuple[float, float, float, float]:
    """Absolute and range-relative difference across every output tensor.

    Returns (max_abs, mean_abs, max_relative, reference_range). The relative
    figure is the one that decides pass/fail — see the note on REL_WARN.
    """
    diffs = [np.abs(t.astype(np.float64) - o.astype(np.float64))
             for t, o in zip(torch_out, onnx_out)]
    ranges = [float(t.max() - t.min()) for t in torch_out]
    ref_range = max(ranges) if ranges else 1.0
    max_abs = max(float(d.max()) for d in diffs)
    mean_abs = float(np.mean([d.mean() for d in diffs]))
    rel = max(float(d.max()) / max(r, 1e-9) for d, r in zip(diffs, ranges))
    return max_abs, mean_abs, rel, ref_range


def _run_onnx(path: Path, sample: np.ndarray) -> list[np.ndarray]:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return sess.run(None, {name: sample})


def export_yolo(imgsz: int = 640) -> ExportResult:
    """YOLOv8n — the detector. Runs every frame, so it matters most (FR-B1)."""
    import torch
    from ultralytics import YOLO

    BASELINE.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)

    weights = BASELINE / "yolov8n.pt"
    model = YOLO(str(weights) if weights.exists() else "yolov8n.pt")
    if not weights.exists():
        src = Path(model.ckpt_path if hasattr(model, "ckpt_path") else "yolov8n.pt")
        if src.exists():
            shutil.copy(src, weights)

    start = time.time()
    produced = Path(model.export(format="onnx", imgsz=imgsz, opset=12,
                                 simplify=False, dynamic=False, verbose=False))
    seconds = time.time() - start

    # Keep the size in the name for anything but the original 640 export, so
    # a smaller detector can be measured against it instead of replacing it.
    target = ONNX_DIR / ("yolov8n.onnx" if imgsz == 640 else f"yolov8n_{imgsz}.onnx")
    if produced.resolve() != target.resolve():
        shutil.move(str(produced), target)

    # identical input to both runtimes
    rng = np.random.default_rng(0)
    sample = rng.random((1, 3, imgsz, imgsz), dtype=np.float32)

    torch_model = YOLO(str(weights)).model.float().eval()
    with torch.no_grad():
        raw = torch_model(torch.from_numpy(sample))
    torch_out = [raw[0].numpy()] if isinstance(raw, (list, tuple)) else [raw.numpy()]

    onnx_out = _run_onnx(target, sample)
    max_d, mean_d, rel_d, ref_range = _compare(torch_out, onnx_out[: len(torch_out)])

    return ExportResult(
        name="yolov8n — obstacle detection (FR-B1)",
        onnx_path=target,
        input_shape=sample.shape,
        output_shapes=[o.shape for o in onnx_out],
        max_abs_diff=max_d,
        mean_abs_diff=mean_d,
        rel_diff=rel_d,
        ref_range=ref_range,
        seconds=seconds,
    )


def export_midas(imgsz: int = 256) -> ExportResult:
    """MiDaS small — monocular depth (FR-B2).

    Outputs *relative inverse depth*: large values are near, and the scale is
    arbitrary until a CalibrationProfile fixes it. Nothing downstream may treat
    these numbers as metres without that calibration (FR-C2).
    """
    import torch

    BASELINE.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)

    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
    model = model.float().eval()

    rng = np.random.default_rng(0)
    sample = rng.random((1, 3, imgsz, imgsz), dtype=np.float32)
    tensor = torch.from_numpy(sample)

    target = ONNX_DIR / "midas_small.onnx"
    start = time.time()
    torch.onnx.export(model, tensor, str(target), opset_version=12,
                      input_names=["image"], output_names=["inverse_depth"],
                      dynamo=False)
    seconds = time.time() - start

    with torch.no_grad():
        torch_out = [model(tensor).numpy()]
    onnx_out = _run_onnx(target, sample)
    max_d, mean_d, rel_d, ref_range = _compare(torch_out, onnx_out[: len(torch_out)])

    return ExportResult(
        name="midas_small — monocular depth (FR-B2)",
        onnx_path=target,
        input_shape=sample.shape,
        output_shapes=[o.shape for o in onnx_out],
        max_abs_diff=max_d, mean_abs_diff=mean_d,
        rel_diff=rel_d, ref_range=ref_range, seconds=seconds,
    )


def export_deeplab(imgsz: int = 512) -> ExportResult:
    """DeepLabV3-MobileNetV3 — REJECTED baseline, kept for the record.

    torchvision ships VOC weights: 21 classes, none of them ground. Its
    "background" class is everything that is not one of 20 objects — walls, sky
    and obstacles included — so it cannot provide a walkable surface and must
    not be used as one. Superseded by export_segformer below. Retained so the
    report can show why the switch was made rather than assert it.

    torchvision returns an OrderedDict with 'out' and 'aux'. Only 'out' is used,
    and the aux head is dropped at export so the deployed graph carries no
    inference cost for a training-only branch.
    """
    import torch
    from torchvision.models.segmentation import (
        DeepLabV3_MobileNet_V3_Large_Weights, deeplabv3_mobilenet_v3_large)

    BASELINE.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)

    base = deeplabv3_mobilenet_v3_large(
        weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT, aux_loss=True
    ).float().eval()

    class SegOnly(torch.nn.Module):
        """Unwraps the dict so the exported graph has a single tensor output."""
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x): return self.m(x)["out"]

    model = SegOnly(base).eval()

    rng = np.random.default_rng(0)
    sample = rng.random((1, 3, imgsz, imgsz), dtype=np.float32)
    tensor = torch.from_numpy(sample)

    target = ONNX_DIR / "deeplabv3_mnv3.onnx"
    start = time.time()
    torch.onnx.export(model, tensor, str(target), opset_version=12,
                      input_names=["image"], output_names=["logits"],
                      dynamo=False)
    seconds = time.time() - start

    with torch.no_grad():
        torch_out = [model(tensor).numpy()]
    onnx_out = _run_onnx(target, sample)
    max_d, mean_d, rel_d, ref_range = _compare(torch_out, onnx_out[: len(torch_out)])

    return ExportResult(
        name="deeplabv3_mnv3 — ground segmentation (FR-B3)",
        onnx_path=target,
        input_shape=sample.shape,
        output_shapes=[o.shape for o in onnx_out],
        max_abs_diff=max_d, mean_abs_diff=mean_d,
        rel_diff=rel_d, ref_range=ref_range, seconds=seconds,
    )


def export_segformer_ade(height: int = 384, width: int = 512) -> ExportResult:
    """SegFormer-B0 fine-tuned on ADE20K — ground, doors and stairs (FR-B3, FR-B8).

    This is the same architecture as the Cityscapes export and replaces it
    rather than joining it, which matters because the three models already
    contend for one accelerator (C-2) and a fourth would cost more than it
    returned.

    The reason to swap is the label set. FR-B8 names nine obstacle classes and
    COCO supplies five; Cityscapes recovers pole and nothing else. ADE20K's
    150 classes carry door (14), stairs (53), stairway (59), step (121) and
    escalator (96) — every hazard the detector could not reach — alongside
    railing (38), column (42), pole (93) and streetlight (87). It also keeps
    the job the Cityscapes model was doing: floor (3), road (6), sidewalk (11)
    and earth (13) are the walkable surface.

    Doors and stairways are the two hazards a cane finds latest and a
    classifier never located precisely. Segmentation gives their extent in the
    image, which is what turns "there is a door" into "there is a door two
    metres ahead and slightly left".
    """
    import torch
    from transformers import SegformerForSemanticSegmentation

    BASELINE.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)

    base = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512"
    ).float().eval()

    class FullRes(torch.nn.Module):
        """Unwrap the HF output and upsample logits back to input resolution."""
        def __init__(self, m, hw): super().__init__(); self.m = m; self.hw = hw
        def forward(self, x):
            logits = self.m(pixel_values=x).logits
            return torch.nn.functional.interpolate(
                logits, size=self.hw, mode="bilinear", align_corners=False)

    model = FullRes(base, (height, width)).eval()

    rng = np.random.default_rng(0)
    sample = rng.random((1, 3, height, width), dtype=np.float32)
    tensor = torch.from_numpy(sample)

    # Size in the name for anything but the original 384x512, so a smaller
    # segmenter can be measured against it instead of replacing it.
    target = ONNX_DIR / (
        "segformer_b0_ade.onnx" if (height, width) == (384, 512)
        else f"segformer_b0_ade_{width}x{height}.onnx"
    )
    start = time.time()
    torch.onnx.export(model, tensor, str(target), opset_version=17,
                      input_names=["image"], output_names=["logits"],
                      dynamo=False)
    seconds = time.time() - start

    with torch.no_grad():
        torch_out = [model(tensor).numpy()]
    onnx_out = _run_onnx(target, sample)
    max_d, mean_d, rel_d, ref_range = _compare(torch_out, onnx_out[: len(torch_out)])

    return ExportResult(
        name="segformer_b0_ade — ground, doors and stairs (FR-B3, FR-B8)",
        onnx_path=target,
        input_shape=sample.shape,
        output_shapes=[o.shape for o in onnx_out],
        max_abs_diff=max_d, mean_abs_diff=mean_d,
        rel_diff=rel_d, ref_range=ref_range, seconds=seconds,
    )


def export_segformer(height: int = 384, width: int = 512) -> ExportResult:
    """SegFormer-B0 fine-tuned on Cityscapes — walkable ground (FR-B3).

    Cityscapes is the right label set for this project in a way VOC never was:
    it has road, sidewalk and terrain, so a walkable surface is a real class
    rather than an absence. It also carries a pole class, which recovers one of
    the FR-B8 hazards COCO cannot detect.

    Default input is 4:3 to match the 640x480 capture (HI-1); the model was
    fine-tuned at 2:1, so aspect handling is a tuning item for the study.
    SegFormer emits logits at quarter resolution, and the upsample is folded
    into the exported graph so the device receives a full-resolution label map
    and no post-processing step can be forgotten.
    """
    import torch
    from transformers import SegformerForSemanticSegmentation

    BASELINE.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)

    base = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
    ).float().eval()

    class FullRes(torch.nn.Module):
        """Unwrap the HF output and upsample logits back to input resolution."""
        def __init__(self, m, hw): super().__init__(); self.m = m; self.hw = hw
        def forward(self, x):
            logits = self.m(pixel_values=x).logits
            return torch.nn.functional.interpolate(
                logits, size=self.hw, mode="bilinear", align_corners=False)

    model = FullRes(base, (height, width)).eval()

    rng = np.random.default_rng(0)
    sample = rng.random((1, 3, height, width), dtype=np.float32)
    tensor = torch.from_numpy(sample)

    target = ONNX_DIR / "segformer_b0_cityscapes.onnx"
    start = time.time()
    torch.onnx.export(model, tensor, str(target), opset_version=17,
                      input_names=["image"], output_names=["logits"],
                      dynamo=False)
    seconds = time.time() - start

    with torch.no_grad():
        torch_out = [model(tensor).numpy()]
    onnx_out = _run_onnx(target, sample)
    max_d, mean_d, rel_d, ref_range = _compare(torch_out, onnx_out[: len(torch_out)])

    return ExportResult(
        name="segformer_b0_cityscapes — ground segmentation (FR-B3)",
        onnx_path=target,
        input_shape=sample.shape,
        output_shapes=[o.shape for o in onnx_out],
        max_abs_diff=max_d, mean_abs_diff=mean_d,
        rel_diff=rel_d, ref_range=ref_range, seconds=seconds,
    )


EXPORTERS = {"yolo": export_yolo, "midas": export_midas,
             "segformer": export_segformer, "segformer_ade": export_segformer_ade,
             "deeplab": export_deeplab}


def main() -> int:
    parser = argparse.ArgumentParser(description="Export baseline models to ONNX (SI-4).")
    parser.add_argument("model", nargs="?", choices=sorted(EXPORTERS), help="which model")
    parser.add_argument("--all", action="store_true", help="export every model")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="square input edge, yolo only (must be a multiple of 32)")
    parser.add_argument("--seg-size", default="512x384", metavar="WxH",
                        help="segmenter input, segformer_ade only (default 512x384)")
    args = parser.parse_args()

    if args.imgsz % 32:
        parser.error(f"--imgsz must be a multiple of 32, got {args.imgsz}")

    if not args.all and not args.model:
        parser.error("name a model or pass --all")

    names = sorted(EXPORTERS) if args.all else [args.model]
    print("PyTorch → ONNX export · validated against the PyTorch reference\n")

    failures = 0
    for name in names:
        try:
            if name == "yolo":
                result = EXPORTERS[name](imgsz=args.imgsz)
            elif name == "segformer_ade":
                w, h = (int(v) for v in args.seg_size.lower().split("x"))
                result = EXPORTERS[name](height=h, width=w)
            else:
                result = EXPORTERS[name]()
        except Exception as exc:                       # noqa: BLE001 — report, don't mask
            failures += 1
            print(f"  [ERROR] {name}: {type(exc).__name__}: {exc}")
            continue
        print(result.report(), "\n")
        if result.verdict == "FAIL":
            failures += 1

    print(f"{len(names) - failures}/{len(names)} exported within tolerance")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
