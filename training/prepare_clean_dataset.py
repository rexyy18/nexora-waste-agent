
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from collections import defaultdict, Counter
from io import BytesIO
import hashlib
import csv
import json

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = (
    ROOT / "data" / "raw" / "mwcd"
    / "Waste_classification_dataset.zip"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "mwcd_clean"
MANIFEST_DIR = ROOT / "data" / "manifests"

DATASET_ROOT = "final_merged_dataset"

CATEGORIES = [
    "battery",
    "cardboard",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic",
    "textile",
    "trash"
]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def main():

    if not ARCHIVE.exists():
        raise FileNotFoundError(ARCHIVE)

    # Prevent accidental overwriting or mixing with an earlier preparation.
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT_DIR}\n"
            "Inspect or rename it before running this script again."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    # Group images by their exact SHA-256 content.
    hash_groups = defaultdict(list)
    invalid_images = []
    ignored_images = []

    print("\nNEXORA - DATASET CLEANING AND PREPARATION")
    print("=" * 65)

    with ZipFile(ARCHIVE, "r") as archive:

        image_items = [
            item for item in archive.infolist()
            if not item.is_dir()
            and PurePosixPath(item.filename).suffix.lower()
            in IMAGE_EXTENSIONS
        ]

        print(f"Images found: {len(image_items):,}")

        # ----------------------------------------------------
        # PASS 1: Validate images and identify exact duplicates
        # ----------------------------------------------------

        for index, item in enumerate(image_items, start=1):

            path = PurePosixPath(item.filename)
            parts = path.parts

            if (
                len(parts) < 3
                or parts[0] != DATASET_ROOT
                or parts[1] not in CATEGORIES
            ):
                ignored_images.append(item.filename)
                continue

            try:
                image_bytes = archive.read(item)

                # Verify actual image readability.
                with Image.open(BytesIO(image_bytes)) as image:
                    image.verify()

                image_hash = hashlib.sha256(
                    image_bytes
                ).hexdigest()

                hash_groups[image_hash].append({
                    "path": item.filename,
                    "category": parts[1],
                    "hash": image_hash
                })

            except Exception as error:

                invalid_images.append({
                    "path": item.filename,
                    "error": str(error)
                })

            if index % 5000 == 0:
                print(
                    f"Inspected {index:,}/"
                    f"{len(image_items):,} images"
                )

        # ----------------------------------------------------
        # PASS 2: Decide which images to retain
        # ----------------------------------------------------

        retained = []
        manifest = []

        same_category_duplicates = 0
        cross_category_conflict_groups = 0
        cross_category_excluded_images = 0

        for image_hash, records in hash_groups.items():

            categories = {
                record["category"] for record in records
            }

            if len(categories) > 1:

                # Do not train on identical content with
                # conflicting category labels.
                cross_category_conflict_groups += 1
                cross_category_excluded_images += len(records)

                for record in records:
                    manifest.append({
                        "original_path": record["path"],
                        "category": record["category"],
                        "sha256": image_hash,
                        "status": "QUARANTINED_CROSS_CATEGORY",
                        "prepared_path": ""
                    })

                continue

            # Keep one deterministic copy for each
            # unique image within its category.
            records.sort(key=lambda record: record["path"])

            retained_record = records[0]
            retained.append(retained_record)

            manifest.append({
                "original_path": retained_record["path"],
                "category": retained_record["category"],
                "sha256": image_hash,
                "status": "RETAINED",
                "prepared_path": ""
            })

            # Exclude additional identical copies.
            for duplicate in records[1:]:

                same_category_duplicates += 1

                manifest.append({
                    "original_path": duplicate["path"],
                    "category": duplicate["category"],
                    "sha256": image_hash,
                    "status": "EXACT_DUPLICATE_REMOVED",
                    "prepared_path": ""
                })

        # ----------------------------------------------------
        # PASS 3: Extract retained images into class folders
        # ----------------------------------------------------

        retained_by_path = {
            record["path"]: record
            for record in retained
        }

        manifest_by_path = {
            record["original_path"]: record
            for record in manifest
        }

        for index, record in enumerate(retained, start=1):

            original_path = record["path"]
            category = record["category"]

            destination_dir = OUTPUT_DIR / category
            destination_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            filename = PurePosixPath(original_path).name
            destination = destination_dir / filename

            image_bytes = archive.read(original_path)
            destination.write_bytes(image_bytes)

            manifest_by_path[original_path][
                "prepared_path"
            ] = destination.relative_to(ROOT).as_posix()

            if index % 5000 == 0:
                print(
                    f"Prepared {index:,}/"
                    f"{len(retained):,} images"
                )

    # --------------------------------------------------------
    # SAVE CLEANING MANIFEST
    # --------------------------------------------------------

    manifest_path = (
        MANIFEST_DIR / "dataset_cleaning_manifest.csv"
    )

    manifest.sort(key=lambda item: item["original_path"])

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "original_path",
                "category",
                "sha256",
                "status",
                "prepared_path"
            ]
        )

        writer.writeheader()
        writer.writerows(manifest)

    # --------------------------------------------------------
    # SAVE CLEANING REPORT
    # --------------------------------------------------------

    retained_counts = Counter(
        record["category"] for record in retained
    )

    report = {
        "dataset": "MWCD",
        "original_images_found": len(image_items),
        "valid_images_inspected": sum(
            len(records) for records in hash_groups.values()
        ),
        "retained_images": len(retained),
        "same_category_exact_duplicates_removed":
            same_category_duplicates,
        "cross_category_conflict_groups":
            cross_category_conflict_groups,
        "cross_category_images_quarantined":
            cross_category_excluded_images,
        "invalid_images": invalid_images,
        "ignored_images": ignored_images,
        "retained_class_distribution": {
            category: retained_counts[category]
            for category in CATEGORIES
        },
        "near_duplicates_removed": 0,
        "cleaning_policy": (
            "Retain one copy of same-category exact duplicates; "
            "quarantine all copies of cross-category exact "
            "duplicate groups; retain near-duplicate candidates."
        )
    }

    report_path = (
        MANIFEST_DIR / "dataset_cleaning_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("DATASET CLEANING SUMMARY")
    print("=" * 65)

    print(f"Original images: {len(image_items):,}")
    print(f"Retained images: {len(retained):,}")

    print(
        "Same-category exact duplicates removed: "
        f"{same_category_duplicates:,}"
    )

    print(
        "Cross-category conflict groups: "
        f"{cross_category_conflict_groups:,}"
    )

    print(
        "Cross-category images quarantined: "
        f"{cross_category_excluded_images:,}"
    )

    print(f"Invalid images: {len(invalid_images):,}")
    print(f"Ignored images: {len(ignored_images):,}")

    print("\nRetained class distribution:")

    for category in CATEGORIES:
        print(
            f"  {category:<12} "
            f"{retained_counts[category]:,}"
        )

    print(f"\nPrepared dataset: {OUTPUT_DIR}")
    print(f"Cleaning manifest: {manifest_path}")
    print(f"Cleaning report: {report_path}")

    if invalid_images or ignored_images:
        print(
            "\nWARNING: Inspect invalid or ignored image records "
            "before proceeding."
        )


if __name__ == "__main__":
    main()
