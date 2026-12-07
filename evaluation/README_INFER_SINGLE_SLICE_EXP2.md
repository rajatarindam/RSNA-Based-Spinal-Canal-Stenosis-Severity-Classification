# Single-Slice Inference — Strategy 1 Experiment 2 (`coordinate_guided_strategy1_exp2`)

Runs inference on a single slice from `data/balanced/strategy1/test.csv` using **Experiment 2's best model**, prints disc-level ground truth, predictions, and probabilities in the terminal, and saves a showcase visualization PNG.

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

## 2. Run Single-Slice Inference

Run with the default test slice (row index `0`: Study `41477684`, Series `2595734107`, Instance `7`):
```bash
python evaluation/infer_single_slice_exp2.py
```

Or select any slice from `test.csv` by row index or IDs:
```bash
python evaluation/infer_single_slice_exp2.py --index 10
python evaluation/infer_single_slice_exp2.py --study-id 41477684 --series-id 2595734107 --instance-number 7
```

---

## 3. Output Location

The PNG image (MRI slice + disc coordinates + GT/Pred/probabilities) is saved under:
- `outputs/inference/coordinate_guided_strategy1_exp2/single_inference/showcase_<study_id>_<series_id>_<instance_number>.png`
