"""Model compression techniques (FR-E1).

Four techniques, applied to each of the three models, producing the variant
matrix the study evaluates. Each function is a stub: the signatures and the
variant-naming convention are fixed here because the benchmark harness, the
Kotlin `ModelSelection` config and the Pareto output all key off variant IDs,
and a naming drift between them silently breaks traceability.

Requires torch and ultralytics; not runnable until those are installed.
See docs/ for the environment setup (NFR-M4).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Technique(str, Enum):
    """The four axes of FR-E1."""

    NONE = "fp32"
    FP16 = "fp16"
    PTQ = "int8-ptq"          # post-training quantization
    QAT = "int8-qat"          # quantization-aware training
    PRUNE = "pruned"          # structured pruning
    DISTILL = "distilled"     # knowledge distillation


@dataclass(frozen=True)
class Variant:
    """Identity of one compressed model.

    `variant_id` is the join key across the whole project — it appears in
    benchmark CSV rows, in config/profiles/*.yaml, and in the Kotlin
    `PerceptionModel.variantId`. Change the format here and those break.
    """

    base_model: str      # "yolov8n" | "midas-small" | "deeplabv3-mnv3"
    technique: Technique
    # Sparsity for PRUNE, teacher for DISTILL, calibration size for PTQ.
    parameter: str | None = None

    @property
    def variant_id(self) -> str:
        suffix = f"-{self.parameter}" if self.parameter else ""
        return f"{self.base_model}-{self.technique.value}{suffix}"


def apply_ptq(model_path: Path, calibration_images: Path, out: Path) -> Variant:
    """Post-training INT8 quantization.

    Cheapest technique and the baseline every other result is compared against.
    Calibration set must come from the target domain — calibrating on COCO and
    deploying on Indian pedestrian scenes is the standard way to get a good
    benchmark number and a bad device (see PRD Q-3).
    """
    raise NotImplementedError("FR-E1: implement PTQ via TFLite converter with representative dataset")


def apply_qat(model_path: Path, train_data: Path, epochs: int, out: Path) -> Variant:
    """Quantization-aware training.

    Expected to recover most of the accuracy PTQ loses, at the cost of a full
    fine-tuning run per model. NFR-A5 caps acceptable degradation at 5%.
    """
    raise NotImplementedError("FR-E1: implement QAT fine-tuning loop")


def apply_structured_pruning(model_path: Path, sparsity: float, out: Path) -> Variant:
    """Structured (channel) pruning.

    Structured rather than unstructured deliberately: unstructured sparsity
    yields little real speedup on the NNAPI/NPU path, so it would improve the
    parameter count without improving the metric the study actually cares
    about, which is latency (NFR-P1).
    """
    raise NotImplementedError("FR-E1: implement channel pruning + fine-tune")


def apply_distillation(teacher: Path, student_arch: str, train_data: Path, out: Path) -> Variant:
    """Knowledge distillation from the accurate teacher into a smaller student."""
    raise NotImplementedError("FR-E1: implement distillation training loop")


def enumerate_variants() -> list[Variant]:
    """The full per-model variant set.

    PRD success metric: at least 12 variants across the three models. This
    enumeration produces 18, giving headroom for variants that fail to convert
    or fail the accuracy floor.
    """
    models = ["yolov8n", "midas-small", "deeplabv3-mnv3"]
    techniques = [
        (Technique.NONE, None),
        (Technique.FP16, None),
        (Technique.PTQ, None),
        (Technique.QAT, None),
        (Technique.PRUNE, "s50"),
        (Technique.DISTILL, None),
    ]
    return [Variant(m, t, p) for m in models for t, p in techniques]


if __name__ == "__main__":
    variants = enumerate_variants()
    print(f"{len(variants)} variants (PRD target: >= 12)\n")
    for v in variants:
        print(f"  {v.variant_id}")
