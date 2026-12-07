"""
Portable Continued-Training Pipeline for Coordinate-Guided MRI-CORE SCS Classifier.

Supports resuming from checkpoints/<model>/latest_checkpoint.pth with:
- Default MAX_EPOCHS = 100 and PATIENCE = 25
- Explicit learning-rate override after loading optimizer state_dict
- Portable PROJECT_ROOT-relative train_images/, val_images/, test_images/, and pretrained_weights/
- Optional --dry-run flag to verify resume state without modifying checkpoints or logs
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW

from configs.paths import (
    PORTABLE_TRAIN_IMAGES_DIR,
    PORTABLE_VAL_IMAGES_DIR,
    STRATEGY1_TEST_CSV,
    STRATEGY1_TRAIN_CSV,
    STRATEGY1_VAL_CSV,
    TEST_IMAGES_DIR,
)
from datasets.build_dataloaders import build_dataloaders
from scs_models.coordinate_guided_classifier import CoordinateGuidedClassifier
from training.early_stopping_strategy1 import EarlyStoppingStrategy1
from training.validate import validate


def _validate_training_directories(
    train_images_dir: Path,
    val_images_dir: Path,
    test_images_dir: Path,
) -> None:
    """Verify portable train/val/test image directories exist before training."""
    missing = []
    for label, path in [
        ("train_images", train_images_dir),
        ("val_images", val_images_dir),
        ("test_images", test_images_dir),
    ]:
        if not Path(path).exists():
            missing.append(f"  - {label}: {path}")
    if missing:
        raise FileNotFoundError(
            "Required dataset folder(s) not found:\n"
            + "\n".join(missing)
            + "\nPlease download them from Google Drive and place them in the repository root."
        )


def _load_checkpoint_safely(checkpoint_path: Path, device: torch.device) -> dict:
    """Load training checkpoint dictionary across PyTorch versions."""
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def parse_continue_training_cli(
    model_name: str,
    default_batch_size: int = 2,
    default_lr: float = 1e-3,
    default_weight_decay: float = 1e-4,
    default_max_epochs: int = 100,
    default_patience: int = 25,
) -> argparse.Namespace:
    """Parse CLI arguments for continued training scripts."""
    parser = argparse.ArgumentParser(
        description=f"Continue training {model_name} on Strategy 1 portable dataset."
    )
    parser.add_argument("--batch-size", type=int, default=default_batch_size)
    parser.add_argument(
        "--lr",
        type=float,
        default=default_lr,
        help="Target learning rate (overrides LR saved in latest_checkpoint.pth when resuming).",
    )
    parser.add_argument("--weight-decay", type=float, default=default_weight_decay)
    parser.add_argument("--max-epochs", type=int, default=default_max_epochs)
    parser.add_argument("--patience", type=int, default=default_patience)
    parser.add_argument(
        "--reset-patience",
        action="store_true",
        help="Reset early stopping counter to 0 when resuming.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming from latest_checkpoint.pth.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify checkpoint resume, LR override, and 1-batch forward pass without modifying checkpoints/logs.",
    )
    return parser.parse_args()


def run_continued_training(
    *,
    model_name: str,
    class_weights: torch.Tensor,
    best_model_path: Path,
    latest_checkpoint_path: Path,
    training_log_path: Path,
    batch_size: int = 2,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 100,
    patience: int = 25,
    resume_training: bool = True,
    reset_patience: bool = False,
    dry_run: bool = False,
    train_csv: Path = STRATEGY1_TRAIN_CSV,
    val_csv: Path = STRATEGY1_VAL_CSV,
    test_csv: Path = STRATEGY1_TEST_CSV,
    train_images_dir: Path = PORTABLE_TRAIN_IMAGES_DIR,
    val_images_dir: Path = PORTABLE_VAL_IMAGES_DIR,
    test_images_dir: Path = TEST_IMAGES_DIR,
) -> None:
    """Resume (or start) training using portable repo-relative dataset & checkpoint paths."""
    _validate_training_directories(train_images_dir, val_images_dir, test_images_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print()
    print("=" * 70)
    print(f"Continued Training Pipeline : {model_name}")
    print("=" * 70)
    print(f"Using Device       : {device}")
    print(f"Train Images Dir   : {train_images_dir}")
    print(f"Val Images Dir     : {val_images_dir}")
    print(f"Best Model Path    : {best_model_path}")
    print(f"Latest Checkpoint  : {latest_checkpoint_path}")
    print(f"Training Log       : {training_log_path}")
    print(f"Max Epochs         : {max_epochs}")
    print(f"Patience           : {patience}")
    print(f"Target LR          : {learning_rate}")
    print(f"Class Weights      : {class_weights.tolist()}")

    train_loader, val_loader, _ = build_dataloaders(
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
        batch_size=batch_size,
        train_images_dir=train_images_dir,
        val_images_dir=val_images_dir,
        test_images_dir=test_images_dir,
    )

    print(f"Train Samples      : {len(train_loader.dataset)}")
    print(f"Validation Samples : {len(val_loader.dataset)}")
    print(f"Batch Size         : {batch_size}")
    print(f"Train Batches      : {len(train_loader)}")
    print(f"Validation Batches : {len(val_loader)}")

    model = CoordinateGuidedClassifier().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_model_path.parent.mkdir(parents=True, exist_ok=True)
    latest_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    training_log_path.parent.mkdir(parents=True, exist_ok=True)

    early_stopping = EarlyStoppingStrategy1(
        patience=patience,
        checkpoint_path=latest_checkpoint_path,
        best_model_path=best_model_path,
    )

    start_epoch = 0

    if resume_training and latest_checkpoint_path.exists():
        print()
        print("=" * 60)
        print("RESUMING TRAINING FROM CHECKPOINT")
        print("=" * 60)

        checkpoint = _load_checkpoint_safely(latest_checkpoint_path, device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        previous_lr = checkpoint.get("learning_rate", optimizer.param_groups[0]["lr"])
        # Explicitly apply the configured LR so user/CLI changes override checkpoint LR.
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate

        early_stopping.best_score = checkpoint["best_score"]
        early_stopping.best_epoch = checkpoint["best_epoch"]
        early_stopping.counter = 0 if reset_patience else checkpoint["early_stop_counter"]
        start_epoch = checkpoint["epoch"] + 1

        print(f"Resuming from Epoch    : {start_epoch + 1} (of {max_epochs})")
        print(f"Best Epoch             : {early_stopping.best_epoch + 1}")
        print(f"Best Macro F1          : {early_stopping.best_score:.4f}")
        print(f"Early Stop Counter     : {early_stopping.counter}/{patience}")
        print(f"Checkpoint Saved LR    : {previous_lr}")
        print(f"Active Learning Rate   : {optimizer.param_groups[0]['lr']}")
    elif resume_training:
        raise FileNotFoundError(
            f"Resume requested, but checkpoint not found:\n  {latest_checkpoint_path}\n"
            "Download latest_checkpoint.pth from Google Drive or pass --no-resume to train fresh."
        )
    else:
        print()
        print("=" * 60)
        print("STARTING FRESH TRAINING (--no-resume)")
        print("=" * 60)

    if start_epoch >= max_epochs:
        print(
            f"\nNothing to train: start_epoch ({start_epoch + 1}) > max_epochs ({max_epochs}). "
            "Increase --max-epochs."
        )
        return

    if dry_run:
        model.eval()
        batch = next(iter(train_loader))
        images = batch["image"].to(device)
        coords = batch["coords"].to(device)
        heights = batch["height"].to(device)
        widths = batch["width"].to(device)
        labels = batch["labels"].to(device)
        with torch.no_grad():
            outputs = model(images, coords, heights, widths)
            loss = sum(criterion(outputs[:, d, :], labels[:, d]) for d in range(5)) / 5
        print()
        print("-" * 60)
        print("DRY RUN PASSED (No epoch completed; checkpoints/logs untouched)")
        print(f"Sample Batch Output Shape : {tuple(outputs.shape)}")
        print(f"Sample Batch Loss         : {loss.item():.4f}")
        print(f"Verified Active LR        : {optimizer.param_groups[0]['lr']}")
        print("-" * 60)
        return

    for epoch in range(start_epoch, max_epochs):
        model.train()
        running_loss = 0.0
        epoch_start_time = time.time()

        for batch in train_loader:
            images = batch["image"].to(device)
            coords = batch["coords"].to(device)
            heights = batch["height"].to(device)
            widths = batch["width"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images, coords, heights, widths)

            loss = 0
            for disc in range(5):
                loss += criterion(outputs[:, disc, :], labels[:, disc])
            loss /= 5

            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        epoch_time = time.time() - epoch_start_time

        val_metrics = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        print()
        print(f"Epoch [{epoch + 1}/{max_epochs}] completed in {epoch_time:.2f}s")
        print(f"Train Loss   : {train_loss:.4f}")
        print(f"Val Loss     : {val_metrics['loss']:.4f}")
        print(f"Val Accuracy : {val_metrics['accuracy']:.4f}")
        print(f"Val Macro F1 : {val_metrics['macro_f1']:.4f}")

        if not training_log_path.exists():
            with open(training_log_path, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [
                        "Epoch",
                        "Train Loss",
                        "Validation Loss",
                        "Validation Accuracy",
                        "Validation Macro F1",
                        "Learning Rate",
                        "Epoch Time (Seconds)",
                    ]
                )

        with open(training_log_path, "a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    epoch + 1,
                    train_loss,
                    val_metrics["loss"],
                    val_metrics["accuracy"],
                    val_metrics["macro_f1"],
                    optimizer.param_groups[0]["lr"],
                    epoch_time,
                ]
            )

        early_stopping(
            epoch=epoch,
            score=val_metrics["macro_f1"],
            model=model,
            optimizer=optimizer,
        )

        if early_stopping.should_stop:
            print("\nEarly stopping triggered.")
            break

    print()
    print("=" * 60)
    print("CONTINUED TRAINING FINISHED")
    print("=" * 60)
    print(f"Best Model Path   : {best_model_path}")
    print(f"Latest Checkpoint : {latest_checkpoint_path}")
    print(f"Training Log      : {training_log_path}")
    print()
