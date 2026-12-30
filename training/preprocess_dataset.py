
from pathlib import Path
import argparse
import csv
import json

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

CATEGORIES = [
    "battery",
    "cardboard",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic",
    "textile",
    "trash",
]

IMAGE_SIZE = 224

# ImageNet statistics for pretrained CNNs
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SPLIT_FILES = {
    "train": ROOT / "data" / "splits" / "train.csv",
    "validation": ROOT / "data" / "splits" / "validation.csv",
    "test": ROOT / "data" / "splits" / "test.csv",
}

OUTPUT_DIR = ROOT / "results" / "preprocessing"


# --------------------------------------------------
# IMAGE TRANSFORMS
# --------------------------------------------------

def get_transforms():
    """
    Training receives augmentation.
    Validation and test receive deterministic preprocessing.
    """

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),
    ])

    return train_transform, evaluation_transform


# --------------------------------------------------
# DATASET CLASS
# --------------------------------------------------

class NexoraWasteDataset(Dataset):

    def __init__(self, csv_path, transform=None):

        self.csv_path = Path(csv_path)
        self.transform = transform
        self.samples = []

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Dataset manifest not found: {self.csv_path}"
            )

        with self.csv_path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            required_columns = {
                "image_path",
                "category",
                "label"
            }

            if not required_columns.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"Invalid CSV columns in {self.csv_path}"
                )

            for row in reader:

                image_path = (ROOT / row["image_path"]).resolve()
                category = row["category"].strip()
                label = int(row["label"])

                if category not in CATEGORIES:
                    raise ValueError(
                        f"Unknown category: {category}"
                    )

                expected_label = CATEGORIES.index(category)

                if label != expected_label:
                    raise ValueError(
                        f"Label mismatch: {category}, "
                        f"expected {expected_label}, got {label}"
                    )

                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Image not found: {image_path}"
                    )

                self.samples.append({
                    "image_path": image_path,
                    "category": category,
                    "label": label,
                })

        if not self.samples:
            raise ValueError(
                f"No images found in {self.csv_path}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        try:
            with Image.open(sample["image_path"]) as image:
                image = image.convert("RGB")

                if self.transform:
                    image = self.transform(image)

        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(
                f"Could not load image: {sample['image_path']}"
            ) from error

        label = torch.tensor(
            sample["label"],
            dtype=torch.long
        )

        return image, label


# --------------------------------------------------
# PREPROCESSING VERIFICATION
# --------------------------------------------------

def verify_dataset(split_name, dataset, transform):

    print(f"\n{split_name.upper()} DATASET")
    print("-" * 55)

    print(f"Images: {len(dataset):,}")

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    images, labels = next(iter(loader))

    print(f"Batch image shape: {tuple(images.shape)}")
    print(f"Batch label shape: {tuple(labels.shape)}")
    print(f"Image tensor dtype: {images.dtype}")
    print(f"Label tensor dtype: {labels.dtype}")

    if images.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError("Unexpected image tensor dimensions")

    if labels.dtype != torch.long:
        raise RuntimeError("Labels must use torch.long")

    if not torch.isfinite(images).all():
        raise RuntimeError("Non-finite values detected in images")

    if labels.min().item() < 0 or labels.max().item() >= len(CATEGORIES):
        raise RuntimeError("Invalid class labels detected")

    print("Preprocessing verification: PASSED")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Nexora image preprocessing verification"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")

    print("\nNEXORA - IMAGE PREPROCESSING")
    print("=" * 60)

    print(f"Image size: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Categories: {len(CATEGORIES)}")
    print(f"Batch size: {args.batch_size}")

    train_transform, evaluation_transform = get_transforms()

    datasets = {
        "train": NexoraWasteDataset(
            SPLIT_FILES["train"],
            transform=train_transform
        ),

        "validation": NexoraWasteDataset(
            SPLIT_FILES["validation"],
            transform=evaluation_transform
        ),

        "test": NexoraWasteDataset(
            SPLIT_FILES["test"],
            transform=evaluation_transform
        ),
    }

    total = sum(len(dataset) for dataset in datasets.values())

    print(f"\nTotal images loaded: {total:,}")

    if total != 32673:
        raise RuntimeError(
            f"Unexpected image total: {total}"
        )

    for name, dataset in datasets.items():
        transform = (
            train_transform if name == "train"
            else evaluation_transform
        )

        verify_dataset(name, dataset, transform)

    # Save preprocessing configuration
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    configuration = {
        "image_size": IMAGE_SIZE,
        "image_channels": 3,
        "categories": CATEGORIES,
        "normalization": {
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD
        },
        "training_augmentation": [
            "RandomHorizontalFlip(p=0.5)",
            "RandomRotation(degrees=10)"
        ],
        "validation_augmentation": None,
        "test_augmentation": None,
        "total_images": total,
        "batch_size": args.batch_size
    }

    config_path = OUTPUT_DIR / "preprocessing_config.json"

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(configuration, file, indent=4)

    print("\n" + "=" * 60)
    print("PREPROCESSING PIPELINE VERIFICATION: PASSED")
    print(f"Configuration saved: {config_path}")


if __name__ == "__main__":
    main()
