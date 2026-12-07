from pathlib import Path


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# LEGACY AUTHOR-PC PATHS (Original local machine where models were trained)
# ============================================================

# Note: These absolute paths point to the author's local machine and are kept
# only for backwards compatibility with legacy training/analysis scripts.
MRICORE_CHECKPOINT_PATH = (
    r"D:\BAAA project\mri_foundation.pth"
)


# ============================================================
# RSNA DATASET ROOT (Legacy author-PC local path)
# ============================================================

# Note: Original local RSNA dataset directory used during initial training.
DATASET_ROOT = (
    r"D:\BAAA project\rsna-2024-lumbar-spine-degenerative-classification"
)

TRAIN_IMAGES_DIR = (
    Path(DATASET_ROOT) / "train_images"
)


# ============================================================
# CSV FILES
# ============================================================

TRAIN_CSV = (
    PROJECT_ROOT / "data" / "train.csv"
)

VAL_CSV = (
    PROJECT_ROOT / "data" / "val.csv"
)

TEST_CSV = (
    PROJECT_ROOT / "data" / "test.csv"
)

# ============================================================
# STRATEGY 1 CSV FILES
# ============================================================

STRATEGY1_TRAIN_CSV = (

    PROJECT_ROOT

    / "data"

    / "balanced"

    / "strategy1"

    / "train.csv"

)

STRATEGY1_VAL_CSV = (

    PROJECT_ROOT

    / "data"

    / "balanced"

    / "strategy1"

    / "val.csv"

)

STRATEGY1_TEST_CSV = (

    PROJECT_ROOT

    / "data"

    / "balanced"

    / "strategy1"

    / "test.csv"

)


# ============================================================
# CHECKPOINTS
# ============================================================

CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BEST_MODEL_PATH = (
    CHECKPOINT_DIR / "best_model.pth"
)

# ============================================================
# STRATEGY 1 CHECKPOINTS
# ============================================================

STRATEGY1_CHECKPOINT_DIR = (

    CHECKPOINT_DIR

    / "coordinate_guided_strategy1"

)

STRATEGY1_CHECKPOINT_DIR.mkdir(

    parents=True,

    exist_ok=True,

)

BEST_STRATEGY1_MODEL_PATH = (

    STRATEGY1_CHECKPOINT_DIR

    / "best_model.pth"

)

LATEST_STRATEGY1_CHECKPOINT_PATH = (

    STRATEGY1_CHECKPOINT_DIR

    / "latest_checkpoint.pth"

)

STRATEGY1_TRAINING_LOG_PATH = (

    STRATEGY1_CHECKPOINT_DIR

    / "training_log.csv"

)

# ============================================================
# STRATEGY 1 EXPERIMENT 2 CHECKPOINTS
# ============================================================

STRATEGY1_EXP2_CHECKPOINT_DIR = (

    CHECKPOINT_DIR

    / "coordinate_guided_strategy1_exp2"

)

STRATEGY1_EXP2_CHECKPOINT_DIR.mkdir(

    parents=True,

    exist_ok=True,

)

BEST_STRATEGY1_EXP2_MODEL_PATH = (

    STRATEGY1_EXP2_CHECKPOINT_DIR

    / "best_model.pth"

)

LATEST_STRATEGY1_EXP2_CHECKPOINT_PATH = (

    STRATEGY1_EXP2_CHECKPOINT_DIR

    / "latest_checkpoint.pth"

)

STRATEGY1_EXP2_TRAINING_LOG_PATH = (

    STRATEGY1_EXP2_CHECKPOINT_DIR

    / "training_log.csv"

)


# ============================================================
# OUTPUTS
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# TRAINING
# ============================================================

NUM_CLASSES = 3

NUM_DISC_LEVELS = 5

FEATURE_DIM = 256


# ============================================================
# PORTABLE DATASET & INFERENCE PATHS (RELATIVE TO PROJECT_ROOT)
# ============================================================

PRETRAINED_MRICORE_PATH = (
    PROJECT_ROOT / "pretrained_weights" / "mri_foundation.pth"
)

PORTABLE_TRAIN_IMAGES_DIR = (
    PROJECT_ROOT / "train_images"
)

PORTABLE_VAL_IMAGES_DIR = (
    PROJECT_ROOT / "val_images"
)

TEST_IMAGES_DIR = (
    PROJECT_ROOT / "test_images"
)

INFERENCE_OUTPUT_DIR = (
    OUTPUT_DIR / "inference"
)


def get_mricore_checkpoint_path() -> Path:
    """Resolve MRI-CORE pretrained weights path (portable repo path first, local fallback second)."""
    if PRETRAINED_MRICORE_PATH.exists():
        return PRETRAINED_MRICORE_PATH
    local_path = Path(MRICORE_CHECKPOINT_PATH)
    if local_path.exists():
        return local_path
    raise FileNotFoundError(
        "MRI-CORE pretrained weights not found. Expected at:\n"
        f"  {PRETRAINED_MRICORE_PATH}\n"
        "Please place mri_foundation.pth inside pretrained_weights/ in the repository root."
    )


def get_inference_dirs(model_name: str) -> dict[str, Path]:
    """Return output subdirectories for a given model name under outputs/inference/."""
    model_root = INFERENCE_OUTPUT_DIR / model_name
    return {
        "root": model_root,
        "evaluation": model_root / "evaluation",
        "plots": model_root / "plots",
        "single_inference": model_root / "single_inference",
    }