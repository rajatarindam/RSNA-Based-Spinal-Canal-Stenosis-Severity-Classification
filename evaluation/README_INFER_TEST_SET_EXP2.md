# Whole Test-Set Inference — Strategy 1 Experiment 2 (`coordinate_guided_strategy1_exp2`)

Runs full evaluation on all **239 test slices (1,195 disc predictions)** from `data/balanced/strategy1/test.csv` using **Experiment 2's best model**, generating `predictions.csv`, `evaluation_report.txt`, and 4 plots.

---

## 1. Required Setup from Google Drive (`SCS_Strategy1_Exp1&Exp2/`)

Place the downloaded files inside your cloned repository root (`<repo_root>/`, e.g., `mri_core/`):

| Google Drive Source | Local Destination |
|---|---|
| `SCS_Strategy1_Exp1&Exp2/pretrained_weights/mri_foundation.pth` | `<repo_root>/pretrained_weights/mri_foundation.pth` |
| `SCS_Strategy1_Exp1&Exp2/Exp2_models/best_model.pth` | `<repo_root>/checkpoints/coordinate_guided_strategy1_exp2/best_model.pth` |
| `SCS_Strategy1_Exp1&Exp2/Dataset/test_images/` | `<repo_root>/test_images/` |
| `SCS_Strategy1_Exp1&Exp2/Dataset/test.csv` | `<repo_root>/data/balanced/strategy1/test.csv` |

---

## 2. Run Inference

```bash
python evaluation/infer_test_set_exp2.py
```

---

## 3. Output Location

The terminal prints the overall metrics and exact paths where results are saved:
- `outputs/inference/coordinate_guided_strategy1_exp2/evaluation/predictions.csv`
- `outputs/inference/coordinate_guided_strategy1_exp2/evaluation/evaluation_report.txt`
- `outputs/inference/coordinate_guided_strategy1_exp2/plots/overall_metrics.png`
- `outputs/inference/coordinate_guided_strategy1_exp2/plots/confusion_matrix.png`
- `outputs/inference/coordinate_guided_strategy1_exp2/plots/per_class_f1.png`
- `outputs/inference/coordinate_guided_strategy1_exp2/plots/disc_macro_f1.png`
