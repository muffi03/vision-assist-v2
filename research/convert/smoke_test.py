"""Run the converted ONNX models on a real image and inspect what they produce.

Export validation (export.py) only proves the conversion is faithful. It says
nothing about whether the models see anything *useful* for this project. That is
what this checks, and it is where the pretrained weights get held against FR-B8
and FR-B3 rather than taken on trust.

Run:
    python -m research.convert.smoke_test data/samples/street.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ONNX_DIR = Path("models/onnx")

COCO80 = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light "
    "fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow "
    "elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee "
    "skis snowboard sports_ball kite baseball_bat baseball_glove skateboard "
    "surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana "
    "apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch "
    "potted_plant bed dining_table toilet tv laptop mouse remote keyboard "
    "cell_phone microwave oven toaster sink refrigerator book clock vase "
    "scissors teddy_bear hair_drier toothbrush"
).split()

# Cityscapes trainIds — the label set SegFormer-B0 was fine-tuned on.
CITYSCAPES19 = (
    "road sidewalk building wall fence pole traffic_light traffic_sign vegetation "
    "terrain sky person rider car truck bus train motorcycle bicycle"
).split()

# What counts as walkable surface (FR-B3). Deliberately excludes terrain-adjacent
# classes like vegetation: a verge is not a footway.
WALKABLE = {"road", "sidewalk", "terrain"}

# What SRS FR-B8 says the detector must recognise.
REQUIRED = ["person", "vehicle", "bicycle", "pole", "stairs", "door",
            "chair", "table", "static obstacle"]

# How far COCO can actually take us.
COCO_COVERS = {
    "person": ["person"],
    "vehicle": ["car", "bus", "truck", "motorcycle", "train"],
    "bicycle": ["bicycle"],
    "chair": ["chair", "couch", "bench"],
    "table": ["dining_table"],
}


def _letterbox(img: Image.Image, size: int) -> np.ndarray:
    im = img.convert("RGB").resize((size, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1)[None]


def _run(name: str, sample: np.ndarray) -> list[np.ndarray]:
    sess = ort.InferenceSession(str(ONNX_DIR / name), providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: sample})


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        b = ((boxes[order[1:], 2] - boxes[order[1:], 0]) *
             (boxes[order[1:], 3] - boxes[order[1:], 1]))
        order = order[1:][inter / (a + b - inter + 1e-9) <= iou_thr]
    return keep


def detect(img: Image.Image, conf: float = 0.25) -> list[tuple[str, float, tuple]]:
    out = _run("yolov8n.onnx", _letterbox(img, 640))[0][0]      # (84, 8400)
    pred = out.T                                                 # (8400, 84)
    scores = pred[:, 4:].max(axis=1)
    classes = pred[:, 4:].argmax(axis=1)
    m = scores > conf
    if not m.any():
        return []
    cx, cy, w, h = pred[m, 0], pred[m, 1], pred[m, 2], pred[m, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    s, c = scores[m], classes[m]
    return [(COCO80[c[i]], float(s[i]), tuple(boxes[i] / 640.0)) for i in _nms(boxes, s)]


def depth(img: Image.Image) -> np.ndarray:
    return _run("midas_small.onnx", _letterbox(img, 256))[0][0]  # (256, 256)


def segment(img: Image.Image) -> np.ndarray:
    """SegFormer-B0 Cityscapes → a per-pixel trainId map at input resolution."""
    a = np.asarray(img.convert("RGB").resize((512, 384), Image.BILINEAR),
                   dtype=np.float32) / 255.0
    sample = a.transpose(2, 0, 1)[None]
    logits = _run("segformer_b0_cityscapes.onnx", sample)[0][0]   # (19, 384, 512)
    return logits.argmax(axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    args = ap.parse_args()
    img = Image.open(args.image)

    print(f"Smoke test on {args.image}  ({img.size[0]}×{img.size[1]})\n")

    # ---------- detection ----------
    dets = detect(img)
    print(f"[FR-B1] YOLOv8n — {len(dets)} detections above 0.25")
    for label, score, box in dets[:8]:
        print(f"        {label:<14} {score:.2f}   box x[{box[0]:.2f},{box[2]:.2f}] "
              f"y[{box[1]:.2f},{box[3]:.2f}]")

    found = {d[0] for d in dets}
    print("\n[FR-B8] required classes vs what COCO weights can provide")
    for need in REQUIRED:
        covers = COCO_COVERS.get(need)
        if covers is None:
            print(f"        {need:<18} NOT IN COCO — cannot be detected by these weights")
        else:
            hit = sorted(found & set(covers))
            seen = f"seen: {', '.join(hit)}" if hit else "not in this image"
            print(f"        {need:<18} via {', '.join(covers[:3])}  ({seen})")

    # ---------- depth ----------
    d = depth(img)
    lower = float(d[int(d.shape[0] * 0.75):].mean())
    upper = float(d[: int(d.shape[0] * 0.25)].mean())
    print(f"\n[FR-B2] MiDaS — inverse depth {d.shape}")
    print(f"        range {d.min():.1f} … {d.max():.1f}")
    print(f"        lower quarter mean {lower:.1f}  ·  upper quarter mean {upper:.1f}")
    print(f"        near-field ordering {'OK — ground reads nearer' if lower > upper else 'INVERTED'}")

    # ---------- segmentation ----------
    seg = segment(img)
    ids, counts = np.unique(seg, return_counts=True)
    total = seg.size
    print(f"\n[FR-B3] SegFormer-B0 Cityscapes — label map {seg.shape}, "
          f"{len(ids)} classes present")
    for i, c in sorted(zip(ids, counts), key=lambda t: -t[1])[:6]:
        mark = "  <- walkable" if CITYSCAPES19[i] in WALKABLE else ""
        print(f"        {CITYSCAPES19[i]:<14} {100 * c / total:5.1f}%{mark}")

    walk_ids = [i for i, n in enumerate(CITYSCAPES19) if n in WALKABLE]
    mask = np.isin(seg, walk_ids)
    frac = 100 * mask.mean()
    # a real footway should sit under the horizon, not float above it
    lower = 100 * mask[int(mask.shape[0] * 0.6):].mean()
    upper = 100 * mask[: int(mask.shape[0] * 0.4)].mean()
    print(f"\n        walkable surface  {frac:.1f}% of frame")
    print(f"        lower 40%         {lower:.1f}%   upper 40%  {upper:.1f}%")
    print(f"        placement         {'OK — ground sits below the horizon' if lower > upper else 'SUSPECT'}")

    if "pole" in [CITYSCAPES19[i] for i in ids]:
        pole_pct = 100 * (seg == CITYSCAPES19.index("pole")).mean()
        print(f"\n        pole present      {pole_pct:.1f}% — recovers one FR-B8 hazard")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
