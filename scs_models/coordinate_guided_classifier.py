import torch
import torch.nn as nn

from cfg import parse_args
from models.sam import sam_model_registry

from configs.paths import (
    get_mricore_checkpoint_path
)


class CoordinateGuidedClassifier(nn.Module):

    def __init__(self, backbone_checkpoint=None):

        super().__init__()

        args = parse_args([])

        checkpoint_path = str(
            backbone_checkpoint
            if backbone_checkpoint is not None
            else get_mricore_checkpoint_path()
        )

        model = sam_model_registry["vit_b"](
            args=args,
            checkpoint=checkpoint_path
        )

        self.image_encoder = model.image_encoder

        for param in self.image_encoder.parameters():
            param.requires_grad = False

        self.mlp = nn.Sequential(

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(32, 3)
        )

    def forward(
        self,
        images,
        coords,
        heights,
        widths
    ):

        with torch.no_grad():

            feature_map = self.image_encoder(
                images
            )

        assert feature_map.shape[1] == 256, (
            f"Expected MRI-CORE feature dimension 256, "
            f"got {feature_map.shape[1]}"
        )

        batch_size = feature_map.shape[0]

        disc_features = []

        for disc_idx in range(5):

            x = coords[:, disc_idx, 0]
            y = coords[:, disc_idx, 1]

            feature_x = torch.round(
                x * (64.0 / widths.float())
            ).long()

            feature_y = torch.round(
                y * (64.0 / heights.float())
            ).long()

            feature_x = torch.clamp(
                feature_x,
                min=0,
                max=63
            )

            feature_y = torch.clamp(
                feature_y,
                min=0,
                max=63
            )

            batch_indices = torch.arange(
                batch_size,
                device=images.device
            )

            disc_feature = feature_map[
                batch_indices,
                :,
                feature_y,
                feature_x
            ]

            disc_features.append(
                disc_feature
            )

        disc_features = torch.stack(
            disc_features,
            dim=1
        )

        assert disc_features.shape[1] == 5, (
            f"Expected 5 disc levels, "
            f"got {disc_features.shape[1]}"
        )

        assert disc_features.shape[2] == 256, (
            f"Expected disc feature dimension 256, "
            f"got {disc_features.shape[2]}"
        )

        output = self.mlp(
            disc_features
        )

        assert output.shape[1] == 5, (
            f"Expected 5 disc predictions, "
            f"got {output.shape[1]}"
        )

        assert output.shape[2] == 3, (
            f"Expected 3 output classes, "
            f"got {output.shape[2]}"
        )

        return output