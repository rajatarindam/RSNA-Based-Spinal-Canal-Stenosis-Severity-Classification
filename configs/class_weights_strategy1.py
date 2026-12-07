"""
Class weights for Strategy 1 training.
"""

from pathlib import Path
import json

import torch


# ============================================================
# Summary File
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SUMMARY_PATH = (

    PROJECT_ROOT

    / "outputs"

    / "balancing_analysis"

    / "strategy1"

    / "summary.json"

)


# ============================================================
# Load Class Weights (with portable fallback when outputs/ is absent)
# ============================================================

DEFAULT_STRATEGY1_WEIGHTS = {
    "Normal/Mild": 0.5128,
    "Moderate": 1.851,
    "Severe": 1.9618,
}

if SUMMARY_PATH.exists():
    with open(SUMMARY_PATH, "r", encoding="utf-8") as file:
        summary = json.load(file)
    weights = summary["recommended_class_weights"]["raw_weights"]
else:
    weights = DEFAULT_STRATEGY1_WEIGHTS


CLASS_WEIGHTS = torch.tensor(
    [
        weights["Normal/Mild"],
        weights["Moderate"],
        weights["Severe"],
    ],
    dtype=torch.float32,
)