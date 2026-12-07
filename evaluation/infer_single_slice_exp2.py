"""
Portable Single-Slice Inference Script
Model: Strategy 1 - Experiment 2 (coordinate_guided_strategy1_exp2)

Runs inference on one slice from data/balanced/strategy1/test.csv (default row index 0)
using test_images/, prints predictions & ground truth, and saves a showcase PNG under:
    outputs/inference/coordinate_guided_strategy1_exp2/single_inference/
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import BEST_STRATEGY1_EXP2_MODEL_PATH
from evaluation.inference_pipeline import parse_single_slice_cli, run_single_slice_inference

MODEL_NAME = "coordinate_guided_strategy1_exp2"


if __name__ == "__main__":
    cli_args = parse_single_slice_cli(MODEL_NAME)
    run_single_slice_inference(
        model_name=MODEL_NAME,
        checkpoint_path=BEST_STRATEGY1_EXP2_MODEL_PATH,
        slice_index=cli_args.index,
        study_id=cli_args.study_id,
        series_id=cli_args.series_id,
        instance_number=cli_args.instance_number,
    )
