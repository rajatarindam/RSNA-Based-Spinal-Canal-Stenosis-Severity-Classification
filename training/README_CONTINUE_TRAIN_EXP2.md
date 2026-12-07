# Continued Training Guide — Strategy 1 Experiment 2 (`coordinate_guided_strategy1_exp2`)

This guide explains how to resume training for **Experiment 2** (manual class weights: `Normal/Mild=0.5128`, `Moderate=2.5`, `Severe=2.5`) from Epoch 51 up to Epoch 100 on any local machine or SSH server.

---

## 1. Required Downloads from Google Drive

Download the following from the shared Google Drive folder **`SCS_Strategy1_Exp1&Exp2/`** and place them inside the cloned repository root (e.g., `mri_core/` or `mri_foundation-master/`):

| Google Drive Source | Local Destination (inside cloned repo root) | Purpose |
|---|---|---|
| `SCS_Strategy1_Exp1&Exp2/pretrained_weights/mri_foundation.pth` | `pretrained_weights/mri_foundation.pth` | Frozen MRI-CORE ViT-B backbone |
| `SCS_Strategy1_Exp1&Exp2/Exp2_models/best_model.pth` | `checkpoints/coordinate_guided_strategy1_exp2/best_model.pth` | Best model weights so far (Epoch 39) |
| `SCS_Strategy1_Exp1&Exp2/Exp2_models/latest_checkpoint.pth` | `checkpoints/coordinate_guided_strategy1_exp2/latest_checkpoint.pth` | Full resume state (Epoch 50, optimizer, best score) |
| `SCS_Strategy1_Exp1&Exp2/Dataset/train_images/` | `train_images/` | 1,884 training DICOM slices |
| `SCS_Strategy1_Exp1&Exp2/Dataset/val_images/` | `val_images/` | 237 validation DICOM slices |
| `SCS_Strategy1_Exp1&Exp2/Dataset/test_images/` | `test_images/` | 239 test DICOM slices |
| `SCS_Strategy1_Exp1&Exp2/Dataset/train.csv` | `data/balanced/strategy1/train.csv` | Strategy 1 training split CSV |
| `SCS_Strategy1_Exp1&Exp2/Dataset/val.csv` | `data/balanced/strategy1/val.csv` | Strategy 1 validation split CSV |
| `SCS_Strategy1_Exp1&Exp2/Dataset/test.csv` | `data/balanced/strategy1/test.csv` | Strategy 1 test split CSV |

*(Create `data/balanced/strategy1/` inside the cloned repository root if it does not exist yet.)*

---

## 2. How to Run Continued Training

From the cloned repository root:

```bash
python training/continue_train_exp2.py
```

### Optional Parameters (No Code Editing Needed)
- Change learning rate (overrides the `0.001` LR saved inside `latest_checkpoint.pth`):
  ```bash
  python training/continue_train_exp2.py --lr 0.0001
  ```
- Change max epochs or early-stopping patience (defaults: `--max-epochs 100`, `--patience 25`):
  ```bash
  python training/continue_train_exp2.py --max-epochs 120 --patience 30
  ```
- Reset early-stopping counter (`11/25` at Epoch 50) back to `0` before resuming:
  ```bash
  python training/continue_train_exp2.py --reset-patience
  ```
- Verify resume setup without modifying checkpoints or running an epoch:
  ```bash
  python training/continue_train_exp2.py --dry-run
  ```

---

## 3. Outputs Updated
- `checkpoints/coordinate_guided_strategy1_exp2/best_model.pth`
- `checkpoints/coordinate_guided_strategy1_exp2/latest_checkpoint.pth`
- `checkpoints/coordinate_guided_strategy1_exp2/training_log.csv`
