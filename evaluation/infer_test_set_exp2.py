"""
Portable Whole Test-Set Inference Script
Model: Strategy 1 - Experiment 2 (coordinate_guided_strategy1_exp2)

Runs inference across data/balanced/strategy1/test.csv using test_images/,
and saves predictions.csv, evaluation_report.txt, and 4 plots under:
    outputs/inference/coordinate_guided_strategy1_exp2/{evaluation,plots}/
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import BEST_STRATEGY1_EXP2_MODEL_PATH
from evaluation.inference_pipeline import run_full_test_inference

MODEL_NAME = "coordinate_guided_strategy1_exp2"


if __name__ == "__main__":
    run_full_test_inference(
        model_name=MODEL_NAME,
        checkpoint_path=BEST_STRATEGY1_EXP2_MODEL_PATH,
    )
