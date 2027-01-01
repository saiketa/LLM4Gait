"""
Canonical IMU physical scaling constants and the 8 downstream benchmark task definitions
for LLM4Gait (7 clinical/biomechanical classification tasks + FoG-STAR temporal localization).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Unified inertial window specification (100 Hz, 2.56 s = 256 samples, 6 axes)
SAMPLE_RATE_HZ: int = 100
WINDOW_SAMPLES: int = 256
PATCH_SAMPLES: int = 16           # 0.16 s per patch -> 16 non-overlapping temporal patches
STEM_STRIDE: int = 2
MAX_SENSOR_TOKENS: int = 96       # 16 temporal patches x 6 inertial axes
INERTIAL_AXES: int = 6            # [ax, ay, az, gx, gy, gz]

# Fixed physical-unit scaling constants
GRAVITY_MPS2: float = 9.80665
GYRO_NORM_RADPS: float = 3.0
AXIS_SCALE_FACTORS: Tuple[float, ...] = (
    GRAVITY_MPS2, GRAVITY_MPS2, GRAVITY_MPS2,
    GYRO_NORM_RADPS, GYRO_NORM_RADPS, GYRO_NORM_RADPS,
)
CLIP_BOUND: float = 20.0

# Vocabulary layout (GPT-2 BPE + modality delimiter, padded to multiple of 64)
EOS_TOKEN_ID: int = 50256
MODALITY_SEP_ID: int = 50257
BASE_TEXT_VOCAB: int = 50304
DEFAULT_CODEBOOK_SIZE: int = 1024


@dataclass(frozen=True)
class TaskDefinition:
    """Declarative metadata for one downstream gait instruction task."""
    slug: str
    target_field: str
    task_type: str                     # "binary" | "multiclass" | "localization"
    instruction: str
    categories: Tuple[str, ...] = ()
    eval_metrics: Tuple[str, ...] = ()
    dir_aliases: Tuple[str, ...] = ()


BENCHMARK_TASKS: Tuple[TaskDefinition, ...] = (
    TaskDefinition(
        slug="ltmm_daily",
        target_field="y_walking",
        task_type="binary",
        instruction="Is the person walking in this 2.56-second IMU segment?",
        categories=("No", "Yes"),
        eval_metrics=("pr_auc", "roc_auc", "accuracy", "balanced_accuracy"),
        dir_aliases=("ltmm",),
    ),
    TaskDefinition(
        slug="gstride",
        target_field="y_frailty",
        task_type="multiclass",
        instruction="What is the frailty status indicated by this gait IMU segment?",
        categories=("robust", "prefrail", "frail"),
        eval_metrics=("accuracy", "balanced_accuracy", "cohen_kappa", "f1_weighted"),
    ),
    TaskDefinition(
        slug="clinical_gait",
        target_field="y_diagnosis",
        task_type="multiclass",
        instruction="Which clinical gait diagnosis category does this IMU segment belong to?",
        categories=(
            "anterior cruciate ligament injury",
            "cerebrovascular accident",
            "healthy subject",
            "hip osteoarthritis",
            "knee osteoarthritis",
            "parkinson disease",
            "radiation-induced leukoencephalopathy",
            "toxic peripheral neuropathy",
        ),
        eval_metrics=("accuracy", "balanced_accuracy", "cohen_kappa", "f1_weighted"),
        dir_aliases=("clinical_gait_28806086",),
    ),
    TaskDefinition(
        slug="duo_gait",
        target_field="y_fatigue",
        task_type="binary",
        instruction="Does this gait IMU segment indicate physical fatigue?",
        categories=("No", "Yes"),
        eval_metrics=("pr_auc", "roc_auc", "accuracy", "balanced_accuracy"),
    ),
    TaskDefinition(
        slug="sisfall",
        target_field="y_fall",
        task_type="binary",
        instruction="Does an acute fall event occur in this IMU segment?",
        categories=("No", "Yes"),
        eval_metrics=("pr_auc", "roc_auc", "accuracy", "balanced_accuracy"),
    ),
    TaskDefinition(
        slug="mjff_levodopa",
        target_field="y_any_symptom",
        task_type="binary",
        instruction="Is any motor symptom present in this IMU segment?",
        categories=("No", "Yes"),
        eval_metrics=("pr_auc", "roc_auc", "accuracy", "balanced_accuracy"),
        dir_aliases=("mjff",),
    ),
    TaskDefinition(
        slug="camargo",
        target_field="y_locomotion_mode",
        task_type="multiclass",
        instruction="Which locomotion mode does this IMU segment belong to?",
        categories=("level ground", "treadmill", "stairs", "ramp"),
        eval_metrics=("accuracy", "balanced_accuracy", "cohen_kappa", "f1_weighted"),
        dir_aliases=("camargo_biomechanics",),
    ),
    TaskDefinition(
        slug="fog_star",
        target_field="y_fog_loc",
        task_type="localization",
        instruction=(
            "Locate any freezing of gait (FoG) episode in this 2.56-second IMU segment "
            "by giving its start and end time in seconds, or answer None if absent."
        ),
        eval_metrics=(
            "all_mean_tiou",
            "pos_mean_tiou",
            "tiou_0.5",
            "tiou_0.7",
            "boundary_mae_s",
            "balanced_accuracy",
            "f1_macro",
            "accuracy",
        ),
    ),
)

TASK_BY_SLUG: Dict[str, TaskDefinition] = {t.slug: t for t in BENCHMARK_TASKS}


def select_benchmark_tasks(requested: Optional[List[str]] = None) -> List[TaskDefinition]:
    """Return all 8 benchmark tasks by default, or filter by explicit slugs/aliases."""
    if not requested:
        return list(BENCHMARK_TASKS)
    lookup: Dict[str, TaskDefinition] = {}
    for spec in BENCHMARK_TASKS:
        lookup[spec.slug] = spec
        for alias in spec.dir_aliases:
            lookup[alias] = spec
    selected: List[TaskDefinition] = []
    for raw in requested:
        key = raw.strip()
        if key not in lookup:
            raise ValueError(f"Unknown task '{key}'. Available: {[t.slug for t in BENCHMARK_TASKS]}")
        selected.append(lookup[key])
    return selected
