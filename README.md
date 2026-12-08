# Coordinate-Guided Lumbar Spinal Canal Stenosis (SCS) Classification

Automated 3-class **Spinal Canal Stenosis (SCS)** severity grading (`Normal/Mild`, `Moderate`, `Severe`) across all five lumbar disc levels (`L1-L2`, `L2-L3`, `L3-L4`, `L4-L5`, `L5-S1`) directly from whole sagittal T2-weighted lumbar MRI slices using a frozen **MRI-CORE** (`ViT-Base`) foundation model backbone and a coordinate-guided MLP classifier head—without vertebral segmentation or ROI cropping.

---

## 1. Naming Convention (Important — Read First)

Both trained models in this repository belong to **Dataset Strategy 1**. **`exp2` does NOT mean Strategy 2**—it is **Experiment 2 on Strategy 1**:

| Label | Model / Folder Name | Dataset Used | Class Weights (`Normal/Mild`, `Moderate`, `Severe`) | Training Mode (Original Run) |
|---|---|---|---|---|
| **Experiment 1 (Exp 1)** | `coordinate_guided_strategy1` | **Strategy 1** (2,360 slices) | Formula-computed inverse-frequency weights: `[0.5128, 1.8510, 1.9618]` | `RESUME_TRAINING = True` |
| **Experiment 2 (Exp 2)** | `coordinate_guided_strategy1_exp2` | **Strategy 1** (2,360 slices) | Manual minority-boosted weights: `[0.5128, 2.5000, 2.5000]` | `RESUME_TRAINING = False` |

> **Note:** **Strategy 2** (1,590 slices) was evaluated only during dataset balancing analysis and was **rejected** before model training. No model was trained on Strategy 2.

---

## 2. Project & Architecture Overview

1. **Input**: Whole sagittal T2-weighted DICOM slice (min-max normalized, resized to `1024 × 1024`, converted to 3 channels) + `(x, y)` coordinates of the 5 lumbar discs (`L1-L2` to `L5-S1`).
2. **Frozen Backbone (`MRI-CORE` ViT-Base)**: Extracts a `256 × 64 × 64` spatial feature map (`model.image_encoder`) with all backbone parameters frozen (`requires_grad = False`).
3. **Coordinate-Guided Feature Sampling**: Maps each disc coordinate `(x, y)` from original image resolution `(W, H)` onto the `64 × 64` feature grid and extracts a `256`-D feature vector per disc level.
4. **Shared Classifier Head**: A 4-layer MLP (`256 → 128 → 64 → 32 → 3` with `ReLU` and `Dropout(0.3)`) shared across all 5 disc levels outputs 3-class severity logits per disc.

---

## 3. Dataset Construction & Balancing Strategies

Starting from the **RSNA 2024 Lumbar Spine Degenerative Classification** dataset (`1,799` complete sagittal T2/STIR studies expanded via `-2, -1, 0, +1, +2` slice offsets → **`8,995` coordinate-guided slices**):

### Strategy 1 (Selected for Training & Evaluation)
- **Total Slices**: **2,360 slices** across **615 unique studies** (`11,800` disc-level labels).
- **Construction**:
  1. Collected all **1,590** slices containing at least one `Severe` label (of which `820` slices also contained at least one `Moderate` label, and `1,580` contained at least one `Normal/Mild` label; `10` slices had only `Moderate` and `Severe`).
  2. Added **770** slices containing `Normal/Mild` + `Moderate` (without `Severe`) from the remaining pool so that `Severe` and `Moderate` slice counts match (`1,590` each; `Normal/Mild` slices = `2,350`).
- **Disc-Level Label Counts**: `Normal/Mild = 7,670 (65.00%)`, `Moderate = 2,125 (18.01%)`, `Severe = 2,005 (16.99%)`.

### Strategy 2 (Analyzed & Rejected)
- **Total Slices**: **1,590 slices** across **318 unique studies** (`7,950` disc-level labels) — Severe-containing slices only, with no additional Moderate-balancing slices.
- **Disc-Level Label Counts**: `Normal/Mild = 4,835 (60.82%)`, `Moderate = 1,110 (13.96%)`, `Severe = 2,005 (25.22%)`.
- Rejected due to smaller sample count and stronger Moderate class under-representation (`13.96%`).

### Train / Validation / Test Split (Strategy 1)
Performed as an `80 : 10 : 10` **unique study-level split** (`0` overlapping `study_id`s across splits):
- **Train**: `491` studies (`1,884` slices)
- **Validation**: `62` studies (`237` slices)
- **Test**: `62` studies (`239` slices, `1,195` disc predictions)

*(Note: Splitting was performed uniquely by `study_id` rather than patient ID.)*

---

## 4. Experiments & Test Results

Both experiments used the exact same Strategy 1 split, frozen MRI-CORE backbone, shared MLP head, `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), `BATCH_SIZE = 2`, `MAX_EPOCHS = 50`, `PATIENCE = 15`, and weighted `CrossEntropyLoss`—varying only the class weights:

| Metric (Test Set: 239 Slices / 1,195 Discs) | Exp 1 (`coordinate_guided_strategy1`) | Exp 2 (`coordinate_guided_strategy1_exp2`) |
|---|---|---|
| **Class Weights** | `[0.5128, 1.8510, 1.9618]` (Computed) | `[0.5128, 2.5000, 2.5000]` (Manual) |
| **Best Validation Epoch** | Epoch `37` (`Val Macro F1 = 0.5819`) | Epoch `39` (`Val Macro F1 = 0.5816`) |
| **Test Accuracy** | **0.6987** | 0.6669 |
| **Test Macro Precision** | **0.5826** | 0.5565 |
| **Test Macro Recall** | 0.5872 | **0.5896** |
| **Test Macro F1** | **0.5797** | 0.5614 |
| **Normal/Mild F1 (Recall)** | **0.8380** (`0.8597`) | 0.8070 (`0.7834`) |
| **Moderate F1 (Recall)** | **0.3153** (`0.2656`) | 0.2913 (`0.2490`) |
| **Severe F1 (Recall)** | 0.5858 (`0.6364`) | **0.5859** (**`0.7364`**) |

Increasing the manual minority weights in **Exp 2** boosted `Severe` recall from `63.64%` (`140/220`) to `73.64%` (`162/220`), while slightly lowering precision and overall accuracy due to increased false positives on `Normal/Mild` and `Moderate`.

---

## 5. Setup After Cloning

### Step 1: Clone & Install Dependencies
```bash
git clone https://github.com/rajatarindam/RSNA-Based-Spinal-Canal-Stenosis-Severity-Classification.git
cd RSNA-Based-Spinal-Canal-Stenosis-Severity-Classification
pip install -r requirements.txt
```
*(Python 3.10–3.12 with CUDA PyTorch recommended; CPU also works for inference.)*

### Step 2: Download Weights, Checkpoints, CSVs & Slices from Google Drive
Download the required items from the shared Google Drive folder **`SCS_Strategy1_Exp1&Exp2/`** and place them inside the cloned repository root (`<repo_root>/`):

| Google Drive Source (`SCS_Strategy1_Exp1&Exp2/`) | Local Path Inside `<repo_root>/` | Required For |
|---|---|---|
| `pretrained_weights/mri_foundation.pth` | `pretrained_weights/mri_foundation.pth` | Inference & Continued Training |
| `Exp1_models/best_model.pth` | `checkpoints/coordinate_guided_strategy1/best_model.pth` | Exp 1 Inference |
| `Exp1_models/latest_checkpoint.pth` | `checkpoints/coordinate_guided_strategy1/latest_checkpoint.pth` | Exp 1 Continued Training |
| `Exp2_models/best_model.pth` | `checkpoints/coordinate_guided_strategy1_exp2/best_model.pth` | Exp 2 Inference |
| `Exp2_models/latest_checkpoint.pth` | `checkpoints/coordinate_guided_strategy1_exp2/latest_checkpoint.pth` | Exp 2 Continued Training |
| `Dataset/test.csv` | `data/balanced/strategy1/test.csv` | Inference & Continued Training |
| `Dataset/train.csv` & `Dataset/val.csv` | `data/balanced/strategy1/train.csv` & `val.csv` | Continued Training |
| `Dataset/test_images/` | `test_images/` | Inference & Continued Training |
| `Dataset/train_images/` & `Dataset/val_images/` | `train_images/` & `val_images/` | Continued Training |

---

## 6. How to Run Inference

All inference scripts are OS-independent (Windows, Linux, and headless SSH servers) and resolve paths relative to the repository root.

### Whole Test-Set Inference (239 Slices, Report & 4 Plots)
- **Exp 1**:
  ```bash
  python evaluation/infer_test_set_exp1.py
  ```
  - Guide: [evaluation/README_INFER_TEST_SET_EXP1.md](evaluation/README_INFER_TEST_SET_EXP1.md)
  - Saves to `outputs/inference/coordinate_guided_strategy1/{evaluation,plots}/`

- **Exp 2**:
  ```bash
  python evaluation/infer_test_set_exp2.py
  ```
  - Guide: [evaluation/README_INFER_TEST_SET_EXP2.md](evaluation/README_INFER_TEST_SET_EXP2.md)
  - Saves to `outputs/inference/coordinate_guided_strategy1_exp2/{evaluation,plots}/`

Each run generates `predictions.csv`, `evaluation_report.txt`, and 4 plots (`overall_metrics.png`, `confusion_matrix.png`, `per_class_f1.png`, `disc_macro_f1.png`) and prints the exact output paths in the terminal.

### Single-Slice Inference (Default Slice or Custom Slice)
- **Exp 1**:
  ```bash
  python evaluation/infer_single_slice_exp1.py
  # Optional custom slice selection:
  python evaluation/infer_single_slice_exp1.py --index 10
  python evaluation/infer_single_slice_exp1.py --study-id 41477684 --series-id 2595734107 --instance-number 7
  ```
  - Guide: [evaluation/README_INFER_SINGLE_SLICE_EXP1.md](evaluation/README_INFER_SINGLE_SLICE_EXP1.md)
  - Saves PNG to `outputs/inference/coordinate_guided_strategy1/single_inference/`

- **Exp 2**:
  ```bash
  python evaluation/infer_single_slice_exp2.py
  # Optional custom slice selection:
  python evaluation/infer_single_slice_exp2.py --index 10
  python evaluation/infer_single_slice_exp2.py --study-id 41477684 --series-id 2595734107 --instance-number 7
  ```
  - Guide: [evaluation/README_INFER_SINGLE_SLICE_EXP2.md](evaluation/README_INFER_SINGLE_SLICE_EXP2.md)
  - Saves PNG to `outputs/inference/coordinate_guided_strategy1_exp2/single_inference/`

---

## 7. How to Continue Training

Both experiments can resume from Epoch 50 (`latest_checkpoint.pth`) up to `MAX_EPOCHS = 100` with `PATIENCE = 25` and full learning-rate override support:

- **Exp 1**:
  ```bash
  python training/continue_train_exp1.py
  # Optional overrides (LR overrides checkpoint LR, max epochs, patience reset, dry-run check):
  python training/continue_train_exp1.py --lr 0.0001 --max-epochs 100 --patience 25
  python training/continue_train_exp1.py --dry-run
  ```
  - Guide: [training/README_CONTINUE_TRAIN_EXP1.md](training/README_CONTINUE_TRAIN_EXP1.md)

- **Exp 2**:
  ```bash
  python training/continue_train_exp2.py
  # Optional overrides:
  python training/continue_train_exp2.py --lr 0.0001 --max-epochs 100 --patience 25 --reset-patience
  python training/continue_train_exp2.py --dry-run
  ```
  - Guide: [training/README_CONTINUE_TRAIN_EXP2.md](training/README_CONTINUE_TRAIN_EXP2.md)

---

## 8. Credits & Acknowledgements

This project builds upon the **MRI-CORE** self-supervised MRI foundation model and SAM-adapted ViT backbone developed by:

> **Haoyu Dong, Yuwen Chen, Hanxue Gu, Nicholas Konz, Yaqian Chen, Qihang Li, and Maciej A. Mazurowski**  
> *[MRI-CORE: A Foundation Model for Magnetic Resonance Imaging](https://arxiv.org/abs/2404.09957)* (2024)

```bibtex
@article{dong2024mricore,
  title={MRI-CORE: A Foundation Model for Magnetic Resonance Imaging},
  author={Dong, Haoyu and Chen, Yuwen and Gu, Hanxue and Konz, Nicholas and Chen, Yaqian and Li, Qihang and Mazurowski, Maciej A},
  journal={arXiv preprint arXiv:2404.09957},
  year={2024}
}
```

### License
The underlying MRI-CORE foundation model code is released under the Apache 2.0 License.
