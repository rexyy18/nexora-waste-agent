
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "mwcd"
    / "Waste_classification_dataset.zip"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "class_distribution.json"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def audit_classes():
    class_counts = Counter()
    extension_counts = Counter()
    total_images = 0

    with ZipFile(ARCHIVE, "r") as archive:
        for item in archive.infolist():

            if item.is_dir():
                continue

            path = Path(item.filename)

            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            parts = path.parts

            # Expected structure:
            # final_merged_dataset/category/image.jpg
            if len(parts) < 3:
                print(f"Unexpected path: {item.filename}")
                continue

            category = parts[1]

            class_counts[category] += 1
            extension_counts[path.suffix.lower()] += 1
            total_images += 1

    print("\nNEXORA - MWCD CLASS DISTRIBUTION")
    print("=" * 55)

    for category, count in sorted(class_counts.items()):
        percentage = count / total_images * 100

        print(
            f"{category:<15} "
            f"{count:>7,} images "
            f"({percentage:>6.2f}%)"
        )

    print("-" * 55)
    print(f"{'TOTAL':<15} {total_images:>7,} images")

    report = {
        "total_images": total_images,
        "number_of_classes": len(class_counts),
        "class_counts": dict(sorted(class_counts.items())),
        "class_percentages": {
            category: round(count / total_images * 100, 2)
            for category, count in class_counts.items()
        },
        "image_formats": dict(extension_counts),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    audit_classes()
