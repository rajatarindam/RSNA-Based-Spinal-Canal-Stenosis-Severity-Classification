from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
import torch

from torch.utils.data import Dataset

from configs.paths import TRAIN_IMAGES_DIR


LABEL_MAP = {
    "Normal/Mild": 0,
    "Moderate": 1,
    "Severe": 2
}


class SCSDataset(Dataset):

    def __init__(self, csv_path, images_dir=TRAIN_IMAGES_DIR):

        self.df = pd.read_csv(csv_path)
        self.images_dir = Path(images_dir)

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        study_id = str(row["study_id"])
        series_id = str(row["series_id"])
        instance_number = int(row["instance_number"])

        dicom_path = (
            self.images_dir
            / study_id
            / series_id
            / f"{instance_number}.dcm"
        )
        if not dicom_path.exists():
            raise FileNotFoundError(
                f"DICOM slice not found at: {dicom_path}\n"
                f"Ensure the test dataset folder is placed at: {self.images_dir}"
            )

        dcm = pydicom.dcmread(dicom_path)

        image = dcm.pixel_array.astype(np.float32)

        original_height, original_width = image.shape

        image_min = image.min()
        image_max = image.max()

        if image_max > image_min:
            image = (image - image_min) / (
                image_max - image_min
            )
        else:
            image = np.zeros_like(image)

        image = cv2.resize(
            image,
            (1024, 1024),
            interpolation=cv2.INTER_LINEAR
        )

        image = np.stack(
            [image, image, image],
            axis=-1
        )

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        image = image.permute(
            2,
            0,
            1
        )

        coords = torch.tensor(
            [
                [row["l1_l2_x"], row["l1_l2_y"]],
                [row["l2_l3_x"], row["l2_l3_y"]],
                [row["l3_l4_x"], row["l3_l4_y"]],
                [row["l4_l5_x"], row["l4_l5_y"]],
                [row["l5_s1_x"], row["l5_s1_y"]],
            ],
            dtype=torch.float32
        )

        labels = torch.tensor(
            [
                LABEL_MAP[row["l1_l2"]],
                LABEL_MAP[row["l2_l3"]],
                LABEL_MAP[row["l3_l4"]],
                LABEL_MAP[row["l4_l5"]],
                LABEL_MAP[row["l5_s1"]],
            ],
            dtype=torch.long
        )

        sample = {

            "image": image,

            "coords": coords,

            "labels": labels,

            "height": original_height,

            "width": original_width,

            "study_id": study_id,

            "series_id": series_id,

            "instance_number": instance_number
        }

        return sample