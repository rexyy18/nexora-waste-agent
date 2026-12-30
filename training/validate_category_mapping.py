
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from collections import Counter
import json


ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = (
    ROOT / "data" / "raw" / "mwcd"
    / "Waste_classification_dataset.zip"
)

MANIFEST_DIR = ROOT / "data" / "manifests"

# Fixed class order. Do not change after dataset splitting/training.
CLASS_MAPPING = [
    {"index": 0, "folder": "battery", "label": "Battery"},
    {"index": 1, "folder": "cardboard", "label": "Cardboard"},
    {"index": 2, "folder": "glass", "label": "Glass"},
    {"index": 3, "folder": "metal", "label": "Metal"},
    {"index": 4, "folder": "organic", "label": "Organic"},
    {"index": 5, "folder": "paper", "label": "Paper"},
    {"index": 6, "folder": "plastic", "label": "Plastic"},
    {"index": 7, "folder": "textile", "label": "Textile"},
    {"index": 8, "folder": "trash", "label": "Trash"},
]

DATASET_ROOT = "final_merged_dataset"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def main():

    if not ARCHIVE.exists():
        raise FileNotFoundError(
            f"Dataset archive not found: {ARCHIVE}"
        )

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    expected_folders = {
        item["folder"] for item in CLASS_MAPPING
    }

    class_counts = Counter()
    unknown_categories = Counter()
    images_outside_categories = []
    total_images = 0

    with ZipFile(ARCHIVE, "r") as archive:

        for item in archive.infolist():

            if item.is_dir():
                continue

            path = PurePosixPath(item.filename)

            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            parts = path.parts

            if len(parts) < 3 or parts[0] != DATASET_ROOT:
                images_outside_categories.append(item.filename)
                continue

            category = parts[1]

            if category not in expected_folders:
                unknown_categories[category] += 1
                continue

            class_counts[category] += 1
            total_images += 1

    missing_categories = sorted(
        category
        for category in expected_folders
        if class_counts[category] == 0
    )

    mapping_valid = (
        not missing_categories
        and not unknown_categories
        and not images_outside_categories
        and len(CLASS_MAPPING) == len(expected_folders)
    )

    report = {
        "dataset": "MWCD",
        "dataset_root": DATASET_ROOT,
        "total_images": total_images,
        "number_of_classes": len(CLASS_MAPPING),
        "mapping_valid": mapping_valid,
        "class_mapping": CLASS_MAPPING,
        "class_distribution": {
            item["folder"]: class_counts[item["folder"]]
            for item in CLASS_MAPPING
        },
        "missing_categories": missing_categories,
        "unknown_categories": dict(unknown_categories),
        "images_outside_categories": images_outside_categories
    }

    output_path = (
        MANIFEST_DIR / "category_label_validation.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nNEXORA - CATEGORY MAPPING VALIDATION")
    print("=" * 60)

    print(f"Total images: {total_images:,}")
    print(f"Number of classes: {len(CLASS_MAPPING)}")

    print("\nClass mapping and image counts:")

    for item in CLASS_MAPPING:
        folder = item["folder"]
        print(
            f"{item['index']}: "
            f"{item['label']:<12} "
            f"{class_counts[folder]:,} images"
        )

    print("\nValidation checks:")
    print(f"Missing categories: {len(missing_categories)}")
    print(f"Unknown categories: {len(unknown_categories)}")
    print(
        "Images outside expected categories: "
        f"{len(images_outside_categories)}"
    )

    print(
        "\nMapping status: "
        + ("PASSED" if mapping_valid else "FAILED")
    )

    print(f"Report: {output_path}")

    if not mapping_valid:
        raise SystemExit(
            "Category mapping validation failed. "
            "Inspect the report before proceeding."
        )


if __name__ == "__main__":
    main()
