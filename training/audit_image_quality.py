
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from PIL import Image
from io import BytesIO
import json
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "mwcd"
    / "Waste_classification_dataset.zip"
)

MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def audit_image_quality():
    total = 0
    valid = 0
    invalid = []
    modes = Counter()
    formats = Counter()
    dimensions = Counter()
    class_counts = Counter()
    dimension_ranges = {
        "min_width": None,
        "max_width": None,
        "min_height": None,
        "max_height": None,
    }

    details_path = MANIFEST_DIR / "image_quality_details.csv"
    report_path = MANIFEST_DIR / "image_quality_audit.json"

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    with ZipFile(ARCHIVE, "r") as archive:
        image_items = [
            item for item in archive.infolist()
            if not item.is_dir()
            and Path(item.filename).suffix.lower()
            in IMAGE_EXTENSIONS
        ]

        print("\nNEXORA - IMAGE QUALITY AUDIT")
        print("=" * 60)
        print(f"Images to inspect: {len(image_items):,}")

        with details_path.open(
            "w", newline="", encoding="utf-8"
        ) as csv_file:

            writer = csv.writer(csv_file)
            writer.writerow([
                "image_path",
                "category",
                "width",
                "height",
                "format",
                "mode",
                "status"
            ])

            for index, item in enumerate(image_items, start=1):
                total += 1
                parts = Path(item.filename).parts
                category = parts[1] if len(parts) >= 3 else "unknown"

                try:
                    image_bytes = archive.read(item)

                    with Image.open(BytesIO(image_bytes)) as image:
                        image.verify()

                    # Reopen because verify() invalidates the image object.
                    with Image.open(BytesIO(image_bytes)) as image:
                        width, height = image.size
                        image_format = image.format
                        mode = image.mode

                        image.load()

                    valid += 1
                    class_counts[category] += 1
                    modes[mode] += 1
                    formats[image_format] += 1
                    dimensions[f"{width}x{height}"] += 1

                    values = {
                        "min_width": width,
                        "max_width": width,
                        "min_height": height,
                        "max_height": height,
                    }

                    for key, value in values.items():
                        current = dimension_ranges[key]

                        if current is None:
                            dimension_ranges[key] = value
                        elif key.startswith("min"):
                            dimension_ranges[key] = min(current, value)
                        else:
                            dimension_ranges[key] = max(current, value)

                    writer.writerow([
                        item.filename,
                        category,
                        width,
                        height,
                        image_format,
                        mode,
                        "valid"
                    ])

                except Exception as error:
                    invalid.append({
                        "path": item.filename,
                        "error": str(error)
                    })

                    writer.writerow([
                        item.filename,
                        category,
                        "", "", "", "",
                        "invalid"
                    ])

                if index % 1000 == 0:
                    print(
                        f"Inspected {index:,}/{len(image_items):,} images"
                    )

    report = {
        "total_images_inspected": total,
        "valid_images": valid,
        "invalid_images": len(invalid),
        "valid_percentage": round(
            valid / total * 100, 2
        ) if total else 0,
        "image_formats": dict(formats),
        "colour_modes": dict(modes),
        "unique_dimensions": len(dimensions),
        "dimension_frequency": dict(dimensions),
        "dimension_ranges": dimension_ranges,
        "valid_images_per_class": dict(class_counts),
        "invalid_files": invalid,
    }

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("IMAGE QUALITY AUDIT SUMMARY")
    print("=" * 60)
    print(f"Total inspected: {total:,}")
    print(f"Valid images: {valid:,}")
    print(f"Invalid images: {len(invalid):,}")
    print(f"Unique dimensions: {len(dimensions):,}")

    print("\nImage formats:")
    for name, count in formats.items():
        print(f"  {name}: {count:,}")

    print("\nColour modes:")
    for name, count in modes.items():
        print(f"  {name}: {count:,}")

    print("\nDimension ranges:")
    for name, value in dimension_ranges.items():
        print(f"  {name}: {value}")

    print(f"\nCSV details: {details_path}")
    print(f"JSON report: {report_path}")


if __name__ == "__main__":
    audit_image_quality()
