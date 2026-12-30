
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict, Counter
from io import BytesIO
import csv
import json
import math

import numpy as np
from PIL import Image


# ============================================================
# NEXORA - NEAR-DUPLICATE IMAGE AUDIT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = (
    ROOT
    / "data"
    / "raw"
    / "mwcd"
    / "Waste_classification_dataset.zip"
)

MANIFEST_DIR = ROOT / "data" / "manifests"

HASH_SIZE = 8

# Candidate threshold, not a final similarity rule.
MAX_DISTANCE = 6

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# PERCEPTUAL HASH IMPLEMENTATION
# ============================================================

def calculate_phash(image, hash_size=8, highfreq_factor=4):
    """
    Calculate a 64-bit perceptual hash using a NumPy DCT.

    This implementation avoids SciPy's native DCT dependency.
    """

    size = hash_size * highfreq_factor

    # Convert to grayscale and resize.
    image = image.convert("L").resize((size, size))

    pixels = np.asarray(image, dtype=np.float64)

    # Construct the DCT-II transformation matrix.
    coordinates = np.arange(size)
    frequencies = np.arange(hash_size)[:, None]

    dct_matrix = np.cos(
        (math.pi / size)
        * (coordinates + 0.5)
        * frequencies
    )

    # Apply DCT normalization.
    dct_matrix[0, :] *= 1 / math.sqrt(2)
    dct_matrix *= math.sqrt(2 / size)

    # Perform the two-dimensional DCT.
    dct = dct_matrix @ pixels @ dct_matrix.T

    # Extract the low-frequency coefficients.
    low_frequency = dct[:hash_size, :hash_size]

    # Exclude the DC coefficient when calculating the median.
    median = np.median(
        low_frequency.flatten()[1:]
    )

    # Convert coefficients into binary hash bits.
    bits = low_frequency > median

    hash_value = 0

    for bit in bits.flatten():
        hash_value = (hash_value << 1) | int(bit)

    return hash_value


# ============================================================
# BK-TREE IMPLEMENTATION
# ============================================================

class BKTree:
    """BK-tree for efficient Hamming-distance hash searches."""

    def __init__(self):
        self.root = None

    @staticmethod
    def distance(first, second):
        return (first ^ second).bit_count()

    def add(self, value):

        if self.root is None:
            self.root = [value, {}, []]
            return

        node = self.root

        while True:
            node_value, children, paths = node

            distance = self.distance(value, node_value)

            if distance == 0:
                return

            if distance not in children:
                children[distance] = [value, {}, []]
                return

            node = children[distance]

    def search(self, value, maximum_distance):

        if self.root is None:
            return []

        matches = []
        stack = [self.root]

        while stack:
            node_value, children, paths = stack.pop()

            distance = self.distance(value, node_value)

            if 0 < distance <= maximum_distance:
                matches.append((node_value, distance))

            lower = distance - maximum_distance
            upper = distance + maximum_distance

            for edge, child in children.items():

                if lower <= edge <= upper:
                    stack.append(child)

        return matches


# ============================================================
# MAIN AUDIT
# ============================================================

def audit_near_duplicates():

    if not ARCHIVE.exists():
        raise FileNotFoundError(
            f"Dataset archive not found: {ARCHIVE}"
        )

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tree = BKTree()

    hash_to_paths = defaultdict(list)

    candidate_pairs = []
    unreadable_images = []

    total = 0

    print("\nNEXORA - NEAR-DUPLICATE IMAGE AUDIT")
    print("=" * 65)

    print(
        f"Maximum candidate Hamming distance: {MAX_DISTANCE}"
    )

    with ZipFile(ARCHIVE, "r") as archive:

        image_items = [
            item
            for item in archive.infolist()
            if not item.is_dir()
            and Path(item.filename).suffix.lower()
            in SUPPORTED_EXTENSIONS
        ]

        print(
            f"Images to inspect: {len(image_items):,}"
        )

        for index, item in enumerate(
            image_items,
            start=1
        ):

            try:

                image_bytes = archive.read(item)

                with Image.open(
                    BytesIO(image_bytes)
                ) as image:

                    image.load()

                    hash_value = calculate_phash(
                        image,
                        hash_size=HASH_SIZE
                    )

                # Search previously processed hashes.
                matches = tree.search(
                    hash_value,
                    MAX_DISTANCE
                )

                current_category = Path(
                    item.filename
                ).parts[1]

                for previous_hash, distance in matches:

                    for previous_path in hash_to_paths[
                        previous_hash
                    ]:

                        previous_category = Path(
                            previous_path
                        ).parts[1]

                        candidate_pairs.append({
                            "image_a": previous_path,
                            "image_b": item.filename,
                            "hamming_distance": distance,
                            "category_a": previous_category,
                            "category_b": current_category,
                            "cross_category": (
                                previous_category
                                != current_category
                            )
                        })

                # Add a new unique hash to the BK-tree.
                if hash_value not in hash_to_paths:
                    tree.add(hash_value)

                hash_to_paths[hash_value].append(
                    item.filename
                )

                total += 1

            except Exception as error:

                unreadable_images.append({
                    "path": item.filename,
                    "error": str(error)
                })

            if index % 1000 == 0:

                print(
                    f"Processed {index:,}/"
                    f"{len(image_items):,} images"
                )

    # ========================================================
    # SUMMARY STATISTICS
    # ========================================================

    distance_counts = Counter(
        pair["hamming_distance"]
        for pair in candidate_pairs
    )

    cross_category_pairs = [
        pair
        for pair in candidate_pairs
        if pair["cross_category"]
    ]

    # ========================================================
    # OUTPUT FILE PATHS
    # ========================================================

    json_path = (
        MANIFEST_DIR
        / "near_duplicate_audit.json"
    )

    csv_path = (
        MANIFEST_DIR
        / "near_duplicate_candidates.csv"
    )

    hash_path = (
        MANIFEST_DIR
        / "perceptual_hash_manifest.csv"
    )

    # ========================================================
    # SAVE CANDIDATE PAIRS
    # ========================================================

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image_a",
                "image_b",
                "hamming_distance",
                "category_a",
                "category_b",
                "cross_category"
            ]
        )

        writer.writeheader()
        writer.writerows(candidate_pairs)

    # ========================================================
    # SAVE PERCEPTUAL HASH MANIFEST
    # ========================================================

    with hash_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "category",
            "perceptual_hash"
        ])

        for hash_value, paths in hash_to_paths.items():

            for path in paths:

                writer.writerow([
                    path,
                    Path(path).parts[1],
                    format(hash_value, "016x")
                ])

    # ========================================================
    # SAVE JSON REPORT
    # ========================================================

    report = {
        "images_processed": total,
        "hash_algorithm": "pHash",
        "hash_implementation": "NumPy DCT-II",
        "hash_size": HASH_SIZE,
        "maximum_hamming_distance": MAX_DISTANCE,
        "unique_perceptual_hashes": len(hash_to_paths),
        "candidate_pair_count": len(candidate_pairs),
        "cross_category_candidate_pairs": len(
            cross_category_pairs
        ),
        "distance_distribution": dict(
            sorted(distance_counts.items())
        ),
        "unreadable_images": unreadable_images,
        "candidate_pairs": candidate_pairs
    }

    json_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n" + "=" * 65)
    print("NEAR-DUPLICATE AUDIT SUMMARY")
    print("=" * 65)

    print(f"Images processed: {total:,}")

    print(
        "Unique perceptual hashes: "
        f"{len(hash_to_paths):,}"
    )

    print(
        f"Candidate pairs: {len(candidate_pairs):,}"
    )

    print(
        "Cross-category candidate pairs: "
        f"{len(cross_category_pairs):,}"
    )

    print(
        f"Unreadable images: {len(unreadable_images):,}"
    )

    print("\nHamming-distance distribution:")

    for distance in sorted(distance_counts):

        print(
            f"  Distance {distance}: "
            f"{distance_counts[distance]:,} pairs"
        )

    print("\nGenerated reports:")

    print(f"JSON report: {json_path}")
    print(f"Candidate CSV: {csv_path}")
    print(f"Hash manifest: {hash_path}")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    audit_near_duplicates()
