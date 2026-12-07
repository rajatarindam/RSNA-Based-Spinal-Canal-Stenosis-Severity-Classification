from torch.utils.data import DataLoader

from configs.paths import TRAIN_IMAGES_DIR
from datasets.scs_dataset import SCSDataset


def build_dataloaders(
    train_csv,
    val_csv,
    test_csv,
    batch_size,
    num_workers=0,
    images_dir=TRAIN_IMAGES_DIR,
    train_images_dir=None,
    val_images_dir=None,
    test_images_dir=None,
):

    train_dataset = SCSDataset(
        train_csv,
        images_dir=train_images_dir if train_images_dir is not None else images_dir,
    )

    val_dataset = SCSDataset(
        val_csv,
        images_dir=val_images_dir if val_images_dir is not None else images_dir,
    )

    test_dataset = SCSDataset(
        test_csv,
        images_dir=test_images_dir if test_images_dir is not None else images_dir,
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )