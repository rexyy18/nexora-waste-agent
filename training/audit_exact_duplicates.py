
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
import hashlib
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


def calculate_sha256(data):
    """Return the SHA-256 hash of an image's bytes."""
    return hashlib.sha256(data).hexdigest()


def audit_exact_duplicates():

    hashes = defaultdict(list)
    total_images = 0

    print("\nNEXORA - EXACT DUPLICATE AUDIT")
    print("=" * 60)

    with ZipFile(ARCHIVE, "r") as archive:

        image_items = [
            item for item in archive.infolist()
            if not item.is_dir()
            and Path(item.filename).suffix.lower()
            in IMAGE_EXTENSIONS
        ]

        print(f"Images to inspect: {len(image_items):,}")

        for index, item in enumerate(image_items, start=1):

            image_bytes = archive.read(item)
            image_hash = calculate_sha256(image_bytes)

            hashes[image_hash].append(item.filename)
            total_images += 1

            if index % 1000 == 0:
                print(
                    f"Processed {index:,}/{len(image_items):,} images"
                )

    duplicate_groups = [
        paths for paths in hashes.values()
        if len(paths) > 1
    ]

    duplicate_file_count = sum(
        len(paths) for paths in duplicate_groups
    )

    excess_copies = sum(
        len(paths) - 1 for paths in duplicate_groups
    )

    cross_category_groups = []

    for paths in duplicate_groups:
        categories = {
            Path(path).parts[1]
            for path in paths
            if len(Path(path).parts) >= 3
        }

        if len(categories) > 1:
            cross_category_groups.append({
                "categories": sorted(categories),
                "files": paths
            })

    csv_path = MANIFEST_DIR / "exact_duplicate_groups.csv"
    json_path = MANIFEST_DIR / "exact_duplicate_audit.json"

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow([
            "sha256",
            "category",
            "image_path",
            "group_size"
        ])

        for image_hash, paths in hashes.items():

            if len(paths) <= 1:
                continue

            for path in paths:
                parts = Path(path).parts
                category = parts[1] if len(parts) >= 3 else "unknown"

                writer.writerow([
                    image_hash,
                    category,
                    path,
                    len(paths)
                ])

    report = {
        "total_images_inspected": total_images,
        "unique_sha256_hashes": len(hashes),
        "duplicate_groups": len(duplicate_groups),
        "files_in_duplicate_groups": duplicate_file_count,
        "excess_duplicate_copies": excess_copies,
        "cross_category_duplicate_groups": len(
            cross_category_groups
        ),
        "duplicate_groups_detail": [
            {
                "sha256": image_hash,
                "files": paths
            }
            for image_hash, paths in hashes.items()
            if len(paths) > 1
        ],
        "cross_category_details": cross_category_groups
    }

    json_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("EXACT DUPLICATE AUDIT SUMMARY")
    print("=" * 60)

    print(f"Images inspected: {total_images:,}")
    print(f"Unique SHA-256 hashes: {len(hashes):,}")
    print(f"Duplicate groups: {len(duplicate_groups):,}")
    print(f"Files in duplicate groups: {duplicate_file_count:,}")
    print(f"Excess duplicate copies: {excess_copies:,}")
    print(
        "Cross-category duplicate groups: "
        f"{len(cross_category_groups):,}"
    )

    print(f"\nCSV report: {csv_path}")
    print(f"JSON report: {json_path}")


if __name__ == "__main__":
    audit_exact_duplicates()
