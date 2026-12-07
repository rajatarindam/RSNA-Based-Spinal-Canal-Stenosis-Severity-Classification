import torch

from training.metrics import (
    compute_metrics
)


def validate(
    model,
    dataloader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0

    all_predictions = []

    all_labels = []

    with torch.no_grad():

        for batch in dataloader:

            images = batch["image"].to(device)

            coords = batch["coords"].to(device)

            heights = batch["height"].to(device)

            widths = batch["width"].to(device)

            labels = batch["labels"].to(device)

            outputs = model(
                images,
                coords,
                heights,
                widths
            )

            loss = 0

            for disc in range(5):

                loss += criterion(
                    outputs[:, disc, :],
                    labels[:, disc]
                )

            loss /= 5

            total_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=2
            )

            all_predictions.extend(
                predictions.cpu().numpy().flatten()
            )

            all_labels.extend(
                labels.cpu().numpy().flatten()
            )

    avg_loss = (
        total_loss /
        len(dataloader)
    )

    metrics = compute_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = avg_loss

    return metrics