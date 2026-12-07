"""
Portable Continued Training Script
Model: Strategy 1 - Experiment 2 (coordinate_guided_strategy1_exp2)

Resumes from checkpoints/coordinate_guided_strategy1_exp2/latest_checkpoint.pth using:
- train_images/ and val_images/ in the repository root
- pretrained_weights/mri_foundation.pth
- Manual class weights ([0.5128, 2.5, 2.5])
- MAX_EPOCHS = 100, PATIENCE = 25, with explicit LR override support
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.class_weights_strategy1_exp2 import CLASS_WEIGHTS
from configs.paths import (
    BEST_STRATEGY1_EXP2_MODEL_PATH,
    LATEST_STRATEGY1_EXP2_CHECKPOINT_PATH,
    STRATEGY1_EXP2_TRAINING_LOG_PATH,
)
from training.continue_training_pipeline import (
    parse_continue_training_cli,
    run_continued_training,
)

MODEL_NAME = "coordinate_guided_strategy1_exp2"

# Default Training Parameters (edit here or override via CLI flags)
BATCH_SIZE = 2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 100
PATIENCE = 25


if __name__ == "__main__":
    cli_args = parse_continue_training_cli(
        model_name=MODEL_NAME,
        default_batch_size=BATCH_SIZE,
        default_lr=LEARNING_RATE,
        default_weight_decay=WEIGHT_DECAY,
        default_max_epochs=MAX_EPOCHS,
        default_patience=PATIENCE,
    )
    run_continued_training(
        model_name=MODEL_NAME,
        class_weights=CLASS_WEIGHTS,
        best_model_path=BEST_STRATEGY1_EXP2_MODEL_PATH,
        latest_checkpoint_path=LATEST_STRATEGY1_EXP2_CHECKPOINT_PATH,
        training_log_path=STRATEGY1_EXP2_TRAINING_LOG_PATH,
        batch_size=cli_args.batch_size,
        learning_rate=cli_args.lr,
        weight_decay=cli_args.weight_decay,
        max_epochs=cli_args.max_epochs,
        patience=cli_args.patience,
        resume_training=not cli_args.no_resume,
        reset_patience=cli_args.reset_patience,
        dry_run=cli_args.dry_run,
    )
