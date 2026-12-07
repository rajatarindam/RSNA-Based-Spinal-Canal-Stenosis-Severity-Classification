"""
Portable inference, evaluation, and plotting pipeline for
Coordinate-Guided MRI-CORE Spinal Canal Stenosis Classification.

Supports:
1. Whole test-set inference, evaluation report, and 4 publication plots.
2. Single-slice inference with terminal summary and showcase-style PNG output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from configs.paths import (
    STRATEGY1_TEST_CSV,
    TEST_IMAGES_DIR,
    get_inference_dirs,
)
from datasets.scs_dataset import SCSDataset
from scs_models.coordinate_guided_classifier import CoordinateGuidedClassifier

DISC_NAMES = ["L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1"]
DISC_DISPLAY_NAMES = ["L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1"]
DISC_COORD_COLS = [
    ("l1_l2_x", "l1_l2_y", "l1_l2"),
    ("l2_l3_x", "l2_l3_y", "l2_l3"),
    ("l3_l4_x", "l3_l4_y", "l3_l4"),
    ("l4_l5_x", "l4_l5_y", "l4_l5"),
    ("l5_s1_x", "l5_s1_y", "l5_s1"),
]
CLASS_NAMES = ["Normal/Mild", "Moderate", "Severe"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "axes.labelsize": 15,
        "axes.labelweight": "bold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 20,
    }
)


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trained_model(checkpoint_path: Path, device: torch.device) -> CoordinateGuidedClassifier:
    """Instantiate CoordinateGuidedClassifier and load trained weights."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at:\n  {checkpoint_path}\n"
            "Please download the model checkpoint and place it at the path above."
        )

    model = CoordinateGuidedClassifier()
    try:
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def _validate_test_inputs(test_csv: Path, images_dir: Path) -> None:
    """Validate that test CSV and test DICOM directory exist."""
    if not Path(test_csv).exists():
        raise FileNotFoundError(f"Test CSV not found at: {test_csv}")
    if not Path(images_dir).exists():
        raise FileNotFoundError(
            f"Test images directory not found at:\n  {images_dir}\n"
            "Please place the downloaded test_images folder in the repository root."
        )


def _save_evaluation_report(predictions_df: pd.DataFrame, report_path: Path, model_name: str) -> dict:
    """Compute metrics from predictions_df and write evaluation_report.txt."""
    accuracy = accuracy_score(predictions_df["ground_truth"], predictions_df["prediction"])
    macro_precision = precision_score(
        predictions_df["ground_truth"], predictions_df["prediction"], average="macro", zero_division=0
    )
    macro_recall = recall_score(
        predictions_df["ground_truth"], predictions_df["prediction"], average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        predictions_df["ground_truth"], predictions_df["prediction"], average="macro", zero_division=0
    )

    total_preds = len(predictions_df)
    correct_preds = int((predictions_df["ground_truth"] == predictions_df["prediction"]).sum())
    wrong_preds = total_preds - correct_preds
    total_studies = int(predictions_df["study_id"].nunique())

    slice_correct_counts = (
        predictions_df.assign(correct=predictions_df["ground_truth"] == predictions_df["prediction"])
        .groupby(["study_id", "series_id", "instance_number"])["correct"]
        .sum()
    )
    total_slices = len(slice_correct_counts)

    gt_counts = predictions_df["ground_truth"].value_counts()
    pred_counts = predictions_df["prediction"].value_counts()
    class_report = classification_report(
        predictions_df["ground_truth"],
        predictions_df["prediction"],
        labels=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    conf_matrix = confusion_matrix(
        predictions_df["ground_truth"],
        predictions_df["prediction"],
        labels=CLASS_NAMES,
    )

    prob_cols = {
        "Normal/Mild": "normal_probability",
        "Moderate": "moderate_probability",
        "Severe": "severe_probability",
    }
    pred_with_conf = predictions_df.copy()
    pred_with_conf["confidence"] = pred_with_conf.apply(
        lambda row: row[prob_cols[row["prediction"]]], axis=1
    )
    avg_conf = pred_with_conf["confidence"].mean()
    avg_correct_conf = pred_with_conf[
        pred_with_conf["ground_truth"] == pred_with_conf["prediction"]
    ]["confidence"].mean()
    avg_wrong_conf = pred_with_conf[
        pred_with_conf["ground_truth"] != pred_with_conf["prediction"]
    ]["confidence"].mean()

    disc_stats = []
    for disc in DISC_NAMES:
        disc_df = predictions_df[predictions_df["disc_level"] == disc]
        disc_acc = accuracy_score(disc_df["ground_truth"], disc_df["prediction"])
        disc_f1 = f1_score(
            disc_df["ground_truth"], disc_df["prediction"], average="macro", zero_division=0
        )
        disc_stats.append((disc, disc_acc, disc_f1))

    misclassifications = []
    for i, gt_cls in enumerate(CLASS_NAMES):
        for j, pred_cls in enumerate(CLASS_NAMES):
            if i != j:
                misclassifications.append((int(conf_matrix[i, j]), gt_cls, pred_cls))
    misclassifications.sort(reverse=True)

    lines = [
        f"Model: {model_name}",
        "=" * 70,
        "SECTION 1 : DATASET SUMMARY",
        "=" * 70,
        f"Total Test Slices       : {total_slices}",
        f"Total Disc Predictions  : {total_preds}",
        f"Total Studies           : {total_studies}",
        "",
        "=" * 70,
        "SECTION 2 : OVERALL METRICS",
        "=" * 70,
        f"Accuracy        : {accuracy:.4f}",
        f"Macro Precision : {macro_precision:.4f}",
        f"Macro Recall    : {macro_recall:.4f}",
        f"Macro F1        : {macro_f1:.4f}",
        "",
        "=" * 70,
        "SECTION 3 : PREDICTION STATISTICS",
        "=" * 70,
        f"Correct Predictions : {correct_preds} ({correct_preds / total_preds * 100:.2f}%)",
        f"Wrong Predictions   : {wrong_preds} ({wrong_preds / total_preds * 100:.2f}%)",
        "",
        "=" * 70,
        "SECTION 4 : GROUND TRUTH & PREDICTION DISTRIBUTIONS",
        "=" * 70,
    ]
    for cls in CLASS_NAMES:
        gt_n = int(gt_counts.get(cls, 0))
        pr_n = int(pred_counts.get(cls, 0))
        lines.append(
            f"{cls:<15} GT: {gt_n:>4} ({gt_n / total_preds * 100:5.2f}%) | "
            f"Pred: {pr_n:>4} ({pr_n / total_preds * 100:5.2f}%)"
        )

    lines.extend(
        [
            "",
            "=" * 70,
            "SECTION 5 : PER-CLASS METRICS",
            "=" * 70,
            f"{'Class':<15} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}",
            "-" * 70,
        ]
    )
    for cls in CLASS_NAMES:
        m = class_report[cls]
        lines.append(
            f"{cls:<15} {m['precision']:>10.4f} {m['recall']:>10.4f} "
            f"{m['f1-score']:>10.4f} {int(m['support']):>10}"
        )

    lines.extend(
        [
            "",
            "=" * 70,
            "SECTION 6 : CONFUSION MATRIX (Rows=Ground Truth, Cols=Predicted)",
            "=" * 70,
            f"{'':<15} {'Normal/Mild':>12} {'Moderate':>10} {'Severe':>10}",
        ]
    )
    for idx, cls in enumerate(CLASS_NAMES):
        lines.append(
            f"{cls:<15} {conf_matrix[idx, 0]:>12} {conf_matrix[idx, 1]:>10} {conf_matrix[idx, 2]:>10}"
        )

    lines.extend(
        [
            "",
            "=" * 70,
            "SECTION 7 : SLICE-LEVEL CORRECTNESS",
            "=" * 70,
        ]
    )
    for k in range(5, -1, -1):
        lines.append(f"{k}/5 Correct : {int((slice_correct_counts == k).sum())}")

    lines.extend(
        [
            "",
            "=" * 70,
            "SECTION 8 : DISC-WISE PERFORMANCE",
            "=" * 70,
            f"{'Disc':<10} {'Accuracy':>12} {'Macro F1':>12}",
            "-" * 70,
        ]
    )
    for disc, disc_acc, disc_f1 in disc_stats:
        lines.append(f"{disc:<10} {disc_acc:>12.4f} {disc_f1:>12.4f}")

    lines.extend(
        [
            "",
            "=" * 70,
            "SECTION 9 : CONFIDENCE & TOP MISCLASSIFICATIONS",
            "=" * 70,
            f"Average Confidence         : {avg_conf:.4f}",
            f"Average Correct Confidence : {avg_correct_conf:.4f}",
            f"Average Wrong Confidence   : {avg_wrong_conf:.4f}",
            "",
            "Top Misclassifications:",
        ]
    )
    for count, gt_cls, pred_cls in misclassifications:
        lines.append(f"  {gt_cls:<12} -> {pred_cls:<12} : {count}")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "total_slices": total_slices,
        "total_predictions": total_preds,
    }


def _save_bar_plot(labels: list[str], values: list[float], ylabel: str, title: str, output_path: Path, xlabel: str | None = None, figsize: tuple[int, int] = (8, 6)) -> None:
    """Render and save a clean bar chart matching the project plot style."""
    plt.figure(figsize=figsize)
    bars = plt.bar(labels, values)
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.3f}",
            ha="center",
            fontsize=13,
            fontweight="bold",
        )
    plt.ylim(0, 1)
    plt.ylabel(ylabel)
    if xlabel:
        plt.xlabel(xlabel)
    plt.title(title)
    plt.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.6)
    plt.box(False)
    plt.tight_layout(pad=2.0)
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def _generate_four_plots(predictions_df: pd.DataFrame, plots_dir: Path) -> list[Path]:
    """Generate the 4 standard evaluation plots into plots_dir."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    accuracy = accuracy_score(predictions_df["ground_truth"], predictions_df["prediction"])
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        predictions_df["ground_truth"],
        predictions_df["prediction"],
        average="macro",
        zero_division=0,
    )

    overall_path = plots_dir / "overall_metrics.png"
    _save_bar_plot(
        labels=["Accuracy", "Precision", "Recall", "Macro F1"],
        values=[accuracy, macro_precision, macro_recall, macro_f1],
        ylabel="Score",
        title="Overall Performance Metrics",
        output_path=overall_path,
    )

    cm = confusion_matrix(
        predictions_df["ground_truth"],
        predictions_df["prediction"],
        labels=CLASS_NAMES,
    )
    cm_path = plots_dir / "confusion_matrix.png"
    plt.figure(figsize=(8, 7))
    image = plt.imshow(cm, interpolation="nearest")
    colorbar = plt.colorbar(image, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(labelsize=11)
    ticks = np.arange(len(CLASS_NAMES))
    plt.xticks(ticks, CLASS_NAMES)
    plt.yticks(ticks, CLASS_NAMES)
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            plt.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
            )
    plt.xlabel("Predicted Class")
    plt.ylabel("Ground Truth")
    plt.title("Confusion Matrix")
    plt.tight_layout(pad=2.0)
    plt.savefig(cm_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    _, _, per_class_f1, _ = precision_recall_fscore_support(
        predictions_df["ground_truth"],
        predictions_df["prediction"],
        labels=CLASS_NAMES,
        average=None,
        zero_division=0,
    )
    per_class_path = plots_dir / "per_class_f1.png"
    _save_bar_plot(
        labels=CLASS_NAMES,
        values=list(per_class_f1),
        ylabel="F1 Score",
        title="Class-wise F1 Score",
        output_path=per_class_path,
    )

    disc_macro_f1 = []
    for disc in DISC_NAMES:
        disc_df = predictions_df[predictions_df["disc_level"] == disc]
        _, _, d_f1, _ = precision_recall_fscore_support(
            disc_df["ground_truth"],
            disc_df["prediction"],
            average="macro",
            zero_division=0,
        )
        disc_macro_f1.append(d_f1)
    disc_path = plots_dir / "disc_macro_f1.png"
    _save_bar_plot(
        labels=DISC_NAMES,
        values=disc_macro_f1,
        ylabel="Macro F1",
        xlabel="Lumbar Disc Level",
        title="Macro F1 Across Lumbar Disc Levels",
        output_path=disc_path,
        figsize=(9, 6),
    )

    return [overall_path, cm_path, per_class_path, disc_path]


def run_full_test_inference(
    model_name: str,
    checkpoint_path: Path,
    test_csv: Path = STRATEGY1_TEST_CSV,
    images_dir: Path = TEST_IMAGES_DIR,
    batch_size: int = 2,
) -> None:
    """Run whole test-set inference, save evaluation files, and generate 4 plots."""
    _validate_test_inputs(test_csv, images_dir)
    device = get_device()

    print()
    print("=" * 70)
    print(f"Running Whole Test-Set Inference : {model_name}")
    print("=" * 70)
    print(f"Device       : {device}")
    print(f"Checkpoint   : {checkpoint_path}")
    print(f"Test CSV     : {test_csv}")
    print(f"Test Images  : {images_dir}")

    test_dataset = SCSDataset(test_csv, images_dir=images_dir)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = load_trained_model(checkpoint_path, device)

    prediction_rows = []
    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            coords = batch["coords"].to(device)
            heights = batch["height"].to(device)
            widths = batch["width"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(images, coords, heights, widths)
            probabilities = F.softmax(outputs, dim=2)
            predictions = torch.argmax(probabilities, dim=2)

            current_batch_size = labels.shape[0]
            for sample_idx in range(current_batch_size):
                for disc_idx in range(5):
                    prediction_rows.append(
                        {
                            "study_id": batch["study_id"][sample_idx],
                            "series_id": batch["series_id"][sample_idx],
                            "instance_number": int(batch["instance_number"][sample_idx]),
                            "disc_level": DISC_NAMES[disc_idx],
                            "ground_truth": CLASS_NAMES[labels[sample_idx][disc_idx].item()],
                            "prediction": CLASS_NAMES[predictions[sample_idx][disc_idx].item()],
                            "normal_probability": float(probabilities[sample_idx][disc_idx][0]),
                            "moderate_probability": float(probabilities[sample_idx][disc_idx][1]),
                            "severe_probability": float(probabilities[sample_idx][disc_idx][2]),
                        }
                    )

    output_dirs = get_inference_dirs(model_name)
    eval_dir = output_dirs["evaluation"]
    plots_dir = output_dirs["plots"]
    eval_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    predictions_df = pd.DataFrame(prediction_rows)
    predictions_path = eval_dir / "predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    report_path = eval_dir / "evaluation_report.txt"
    metrics = _save_evaluation_report(predictions_df, report_path, model_name=model_name)
    plot_paths = _generate_four_plots(predictions_df, plots_dir)

    print()
    print("-" * 70)
    print(f"Total Test Slices      : {metrics['total_slices']}")
    print(f"Total Disc Predictions : {metrics['total_predictions']}")
    print(f"Accuracy               : {metrics['accuracy']:.4f}")
    print(f"Macro Precision        : {metrics['macro_precision']:.4f}")
    print(f"Macro Recall           : {metrics['macro_recall']:.4f}")
    print(f"Macro F1               : {metrics['macro_f1']:.4f}")
    print("-" * 70)
    print("Results Saved:")
    print(f"  Evaluation Folder : {eval_dir}")
    print(f"  Predictions CSV   : {predictions_path}")
    print(f"  Evaluation Report : {report_path}")
    print(f"  Plots Folder      : {plots_dir}")
    for path in plot_paths:
        print(f"    - {path.name}")
    print("=" * 70)


def _select_test_row_index(
    df: pd.DataFrame,
    slice_index: int = 0,
    study_id: int | None = None,
    series_id: int | None = None,
    instance_number: int | None = None,
) -> int:
    """Locate the matching row index in test.csv by explicit IDs or row index."""
    if study_id is not None or series_id is not None or instance_number is not None:
        mask = pd.Series(True, index=df.index)
        if study_id is not None:
            mask &= df["study_id"] == study_id
        if series_id is not None:
            mask &= df["series_id"] == series_id
        if instance_number is not None:
            mask &= df["instance_number"] == instance_number
        matches = df.index[mask].tolist()
        if not matches:
            raise ValueError(
                f"No matching slice found in test.csv for "
                f"study_id={study_id}, series_id={series_id}, instance_number={instance_number}"
            )
        return int(matches[0])

    if not (0 <= slice_index < len(df)):
        raise IndexError(f"slice_index must be between 0 and {len(df) - 1}, got {slice_index}")
    return slice_index


def run_single_slice_inference(
    model_name: str,
    checkpoint_path: Path,
    test_csv: Path = STRATEGY1_TEST_CSV,
    images_dir: Path = TEST_IMAGES_DIR,
    slice_index: int = 0,
    study_id: int | None = None,
    series_id: int | None = None,
    instance_number: int | None = None,
) -> None:
    """Run inference on one test slice, print details, and save showcase-style PNG."""
    _validate_test_inputs(test_csv, images_dir)
    device = get_device()

    dataset = SCSDataset(test_csv, images_dir=images_dir)
    row_idx = _select_test_row_index(
        dataset.df,
        slice_index=slice_index,
        study_id=study_id,
        series_id=series_id,
        instance_number=instance_number,
    )
    row = dataset.df.iloc[row_idx]
    sample = dataset[row_idx]

    model = load_trained_model(checkpoint_path, device)

    image_tensor = sample["image"].unsqueeze(0).to(device)
    coords_tensor = sample["coords"].unsqueeze(0).to(device)
    heights = torch.tensor([sample["height"]], device=device)
    widths = torch.tensor([sample["width"]], device=device)

    with torch.no_grad():
        outputs = model(image_tensor, coords_tensor, heights, widths)
        probs = F.softmax(outputs, dim=2).squeeze(0).cpu().numpy()
        preds = torch.argmax(outputs, dim=2).squeeze(0).cpu().numpy()

    gt_labels = sample["labels"].numpy()
    s_study = sample["study_id"]
    s_series = sample["series_id"]
    s_instance = int(sample["instance_number"])
    orig_h = int(sample["height"])
    orig_w = int(sample["width"])

    # Load original DICOM slice for visual display (matching showcase_visualization.py)
    import pydicom

    dicom_path = Path(images_dir) / s_study / s_series / f"{s_instance}.dcm"
    dcm = pydicom.dcmread(dicom_path)
    raw_image = dcm.pixel_array.astype(np.float32)
    img_min, img_max = raw_image.min(), raw_image.max()
    if img_max > img_min:
        raw_image = (raw_image - img_min) / (img_max - img_min)
    else:
        raw_image = np.zeros_like(raw_image)

    fig = plt.figure(figsize=(18, 9))
    fig.suptitle(
        f"Model: {model_name} | Study: {s_study} | Series: {s_series} | Instance: {s_instance}",
        fontsize=14,
    )

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(raw_image, cmap="gray")
    x_coords = [float(row[col_x]) for col_x, _, _ in DISC_COORD_COLS]
    y_coords = [float(row[col_y]) for _, col_y, _ in DISC_COORD_COLS]
    ax1.scatter(x_coords, y_coords, s=80)
    for i in range(5):
        ax1.annotate(DISC_DISPLAY_NAMES[i], (x_coords[i], y_coords[i]))

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axis("off")

    text_blocks = []
    for i in range(5):
        gt_name = CLASS_NAMES[int(gt_labels[i])]
        pred_name = CLASS_NAMES[int(preds[i])]
        p = probs[i]
        text_blocks.append(
            f"{DISC_DISPLAY_NAMES[i]}\n"
            f"GT   : {gt_name}\n"
            f"Pred : {pred_name}\n"
            f"N={p[0]:.3f} M={p[1]:.3f} S={p[2]:.3f}\n"
        )

    ax2.text(0, 1, "\n".join(text_blocks), fontsize=11, verticalalignment="top")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    output_dirs = get_inference_dirs(model_name)
    single_dir = output_dirs["single_inference"]
    single_dir.mkdir(parents=True, exist_ok=True)
    out_image_path = single_dir / f"showcase_{s_study}_{s_series}_{s_instance}.png"
    plt.savefig(out_image_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print()
    print("=" * 70)
    print(f"Single-Slice Inference : {model_name}")
    print("=" * 70)
    print(f"Device          : {device}")
    print(f"Test Row Index  : {row_idx}")
    print(f"Study ID        : {s_study}")
    print(f"Series ID       : {s_series}")
    print(f"Instance Number : {s_instance}")
    print(f"Original Shape  : {orig_h} x {orig_w}")
    print(f"DICOM Path      : {dicom_path}")
    print("-" * 70)
    print(f"{'Disc':<8} {'Coord (x, y)':<16} {'Ground Truth':<14} {'Predicted':<14} {'N / M / S Probabilities'}")
    print("-" * 70)
    correct_count = 0
    for i in range(5):
        gt_name = CLASS_NAMES[int(gt_labels[i])]
        pred_name = CLASS_NAMES[int(preds[i])]
        if gt_name == pred_name:
            correct_count += 1
        p = probs[i]
        coord_str = f"({x_coords[i]:.1f}, {y_coords[i]:.1f})"
        prob_str = f"{p[0]:.3f} / {p[1]:.3f} / {p[2]:.3f}"
        print(f"{DISC_NAMES[i]:<8} {coord_str:<16} {gt_name:<14} {pred_name:<14} {prob_str}")
    print("-" * 70)
    print(f"Slice Score     : {correct_count}/5 Correct")
    print(f"Result Saved At : {out_image_path}")
    print("=" * 70)


def parse_single_slice_cli(model_name: str) -> argparse.Namespace:
    """Parse CLI options for single-slice test inference."""
    parser = argparse.ArgumentParser(
        description=f"Run single-slice test inference for {model_name}."
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="0-based row index inside data/balanced/strategy1/test.csv (default: 0).",
    )
    parser.add_argument("--study-id", type=int, default=None, help="Optional Study ID from test.csv.")
    parser.add_argument("--series-id", type=int, default=None, help="Optional Series ID from test.csv.")
    parser.add_argument(
        "--instance-number", type=int, default=None, help="Optional Instance Number from test.csv."
    )
    return parser.parse_args()
