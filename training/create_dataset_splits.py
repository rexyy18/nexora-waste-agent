
from pathlib import Path
from collections import Counter
import csv
import json

from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    ROOT / "data" / "processed" / "mwcd_clean"
)

CANDIDATES_CSV = (
    ROOT / "data" / "manifests"
    / "near_duplicate_candidates.csv"
)

CLEANING_MANIFEST = (
    ROOT / "data" / "manifests"
    / "dataset_cleaning_manifest.csv"
)

OUTPUT_DIR = ROOT / "data" / "splits"

RANDOM_STATE = 42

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

CLASS_TO_INDEX = {
    category: index
    for index, category in enumerate(CATEGORIES)
}


# ============================================================
# UNION-FIND: GROUP NEAR-DUPLICATE IMAGES
# ============================================================

class UnionFind:
    """Groups connected near-duplicate image paths."""

    def __init__(self):
        self.parent = {}
        self.rank = {}

    def add(self, item):

        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item):

        if self.parent[item] != item:
            self.parent[item] = self.find(
                self.parent[item]
            )

        return self.parent[item]

    def union(self, first, second):

        root_a = self.find(first)
        root_b = self.find(second)

        if root_a == root_b:
            return

        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


# ============================================================
# LOAD CLEANED DATASET
# ============================================================

def load_dataset():

    records = []

    for category in CATEGORIES:

        category_dir = DATASET_DIR / category

        if not category_dir.exists():
            raise FileNotFoundError(
                f"Category directory not found: {category_dir}"
            )

        for path in sorted(category_dir.iterdir()):

            if not path.is_file():
                continue

            relative_path = (
                path.relative_to(ROOT).as_posix()
            )

            records.append({
                "image_path": relative_path,
                "category": category,
                "label": CLASS_TO_INDEX[category]
            })

    if not records:
        raise RuntimeError(
            "No cleaned images were found."
        )

    return records


# ============================================================
# BUILD NEAR-DUPLICATE GROUPS
# ============================================================

def build_groups(records):

    union_find = UnionFind()

    dataset_paths = {
        record["image_path"]
        for record in records
    }

    for path in dataset_paths:
        union_find.add(path)

    # --------------------------------------------------------
    # Map original archive paths to cleaned dataset paths.
    # --------------------------------------------------------

    if not CLEANING_MANIFEST.exists():
        raise FileNotFoundError(
            f"Cleaning manifest not found: {CLEANING_MANIFEST}"
        )

    original_to_cleaned = {}

    with CLEANING_MANIFEST.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if (
                row["status"] == "RETAINED"
                and row["prepared_path"]
            ):

                original_to_cleaned[
                    row["original_path"]
                ] = row["prepared_path"]

    # --------------------------------------------------------
    # Read near-duplicate candidates and connect retained pairs.
    # --------------------------------------------------------

    if not CANDIDATES_CSV.exists():
        raise FileNotFoundError(
            f"Near-duplicate candidate file not found: "
            f"{CANDIDATES_CSV}"
        )

    candidate_count = 0
    matched_pairs = 0

    with CANDIDATES_CSV.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for pair in reader:

            candidate_count += 1

            original_a = pair["image_a"]
            original_b = pair["image_b"]

            cleaned_a = original_to_cleaned.get(
                original_a
            )

            cleaned_b = original_to_cleaned.get(
                original_b
            )

            # Only group pairs whose two images survived
            # the dataset-cleaning stage.
            if cleaned_a and cleaned_b:

                if (
                    cleaned_a in dataset_paths
                    and cleaned_b in dataset_paths
                ):

                    union_find.union(
                        cleaned_a,
                        cleaned_b
                    )

                    matched_pairs += 1

    # --------------------------------------------------------
    # Resolve connected components.
    # --------------------------------------------------------

    groups = {
        path: union_find.find(path)
        for path in dataset_paths
    }

    unique_group_count = len(
        set(groups.values())
    )

    connected_image_count = (
        len(dataset_paths) - unique_group_count
    )

    print("\nNEAR-DUPLICATE GROUPING")
    print("-" * 65)

    print(
        f"Candidate relationships inspected: "
        f"{candidate_count:,}"
    )

    print(
        f"Relationships matched to retained images: "
        f"{matched_pairs:,}"
    )

    print(
        f"Unique image groups: "
        f"{unique_group_count:,}"
    )

    print(
        f"Images connected to other images: "
        f"{connected_image_count:,}"
    )

    if matched_pairs == 0:
        raise RuntimeError(
            "No near-duplicate relationships matched the "
            "cleaned dataset. Check the cleaning manifest "
            "and candidate file paths before proceeding."
        )

    return groups, {
        "candidate_relationships_inspected": candidate_count,
        "matched_candidate_relationships": matched_pairs,
        "unique_image_groups": unique_group_count,
        "images_connected_to_other_images": connected_image_count
    }


# ============================================================
# STRATIFIED GROUP SPLITTING
# ============================================================

def create_splits(records, groups):

    y = [
        record["label"]
        for record in records
    ]

    group_values = [
        groups[record["image_path"]]
        for record in records
    ]

    # --------------------------------------------------------
    # First split:
    # Approximately 1/7 of all images for testing.
    # --------------------------------------------------------

    first_splitter = StratifiedGroupKFold(
        n_splits=7,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_validation_indices, test_indices = next(
        first_splitter.split(
            records,
            y,
            groups=group_values
        )
    )

    remaining_records = [
        records[index]
        for index in train_validation_indices
    ]

    remaining_y = [
        y[index]
        for index in train_validation_indices
    ]

    remaining_groups = [
        group_values[index]
        for index in train_validation_indices
    ]

    # --------------------------------------------------------
    # Second split:
    # Approximately 1/6 of the remaining images for validation.
    # --------------------------------------------------------

    second_splitter = StratifiedGroupKFold(
        n_splits=6,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_indices, validation_indices = next(
        second_splitter.split(
            remaining_records,
            remaining_y,
            groups=remaining_groups
        )
    )

    train = [
        remaining_records[index]
        for index in train_indices
    ]

    validation = [
        remaining_records[index]
        for index in validation_indices
    ]

    test = [
        records[index]
        for index in test_indices
    ]

    return {
        "train": train,
        "validation": validation,
        "test": test
    }


# ============================================================
# VERIFY SPLITS
# ============================================================

def verify_splits(splits, groups, original_count):

    all_paths = []

    split_group_sets = {}

    # --------------------------------------------------------
    # Check duplicate paths and collect groups.
    # --------------------------------------------------------

    for split_name, records in splits.items():

        paths = [
            record["image_path"]
            for record in records
        ]

        if len(paths) != len(set(paths)):
            raise RuntimeError(
                f"Duplicate image paths found in {split_name}."
            )

        all_paths.extend(paths)

        split_group_sets[split_name] = {
            groups[path] for path in paths
        }

        # Verify all nine classes are represented.
        present_categories = {
            record["category"]
            for record in records
        }

        missing_categories = (
            set(CATEGORIES) - present_categories
        )

        if missing_categories:
            raise RuntimeError(
                f"Missing categories in {split_name}: "
                f"{sorted(missing_categories)}"
            )

    # --------------------------------------------------------
    # Check that images are assigned exactly once.
    # --------------------------------------------------------

    if len(all_paths) != len(set(all_paths)):
        raise RuntimeError(
            "Image leakage detected: an image appears "
            "in more than one subset."
        )

    if len(all_paths) != original_count:
        raise RuntimeError(
            "Some images are missing from the split."
        )

    # --------------------------------------------------------
    # Check that connected near-duplicate groups do not
    # appear across different subsets.
    # --------------------------------------------------------

    names = list(splits.keys())

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            overlap = (
                split_group_sets[names[i]]
                & split_group_sets[names[j]]
            )

            if overlap:
                raise RuntimeError(
                    f"Near-duplicate group leakage between "
                    f"{names[i]} and {names[j]}."
                )

    return True


# ============================================================
# SAVE CSV MANIFESTS
# ============================================================

def save_split(name, records):

    output_path = OUTPUT_DIR / f"{name}.csv"

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image_path",
                "category",
                "label"
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    return output_path


# ============================================================
# MAIN
# ============================================================

def main():

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATASET_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load cleaned dataset.
    # --------------------------------------------------------

    records = load_dataset()

    print("\nNEXORA - DATASET SPLITTING")
    print("=" * 65)

    print(
        f"Total cleaned images: {len(records):,}"
    )

    # --------------------------------------------------------
    # Build near-duplicate groups.
    # --------------------------------------------------------

    groups, grouping_stats = build_groups(records)

    # --------------------------------------------------------
    # Create train, validation and test subsets.
    # --------------------------------------------------------

    splits = create_splits(
        records,
        groups
    )

    # --------------------------------------------------------
    # Verify the generated splits.
    # --------------------------------------------------------

    verify_splits(
        splits,
        groups,
        len(records)
    )

    # --------------------------------------------------------
    # Prepare summary.
    # --------------------------------------------------------

    print("\nSPLIT SUMMARY")
    print("=" * 65)

    summary = {
        "dataset": "MWCD",
        "random_state": RANDOM_STATE,
        "method": "StratifiedGroupKFold",
        "near_duplicate_grouping": True,
        "total_images": len(records),
        "class_mapping": CLASS_TO_INDEX,
        "grouping_statistics": grouping_stats,
        "splits": {}
    }

    # --------------------------------------------------------
    # Save each subset.
    # --------------------------------------------------------

    for split_name, split_records in splits.items():

        counts = Counter(
            record["category"]
            for record in split_records
        )

        percentage = (
            len(split_records) / len(records)
        ) * 100

        print(
            f"\n{split_name.upper()}: "
            f"{len(split_records):,} images "
            f"({percentage:.2f}%)"
        )

        for category in CATEGORIES:

            print(
                f"  {category:<12} "
                f"{counts[category]:,}"
            )

        output_path = save_split(
            split_name,
            split_records
        )

        summary["splits"][split_name] = {
            "image_count": len(split_records),
            "percentage": round(percentage, 2),
            "class_distribution": {
                category: counts[category]
                for category in CATEGORIES
            },
            "manifest": (
                output_path.relative_to(ROOT).as_posix()
            )
        }

    # --------------------------------------------------------
    # Save verification results.
    # --------------------------------------------------------

    summary["verification"] = {
        "all_images_assigned_once": True,
        "no_image_overlap": True,
        "no_near_duplicate_group_overlap": True,
        "all_nine_categories_present_in_each_subset": True
    }

    report_path = (
        OUTPUT_DIR / "split_summary.json"
    )

    report_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Final output.
    # --------------------------------------------------------

    print("\nSPLIT VERIFICATION")
    print("=" * 65)

    print(
        "All images assigned exactly once: PASSED"
    )

    print(
        "No image overlap: PASSED"
    )

    print(
        "No near-duplicate group overlap: PASSED"
    )

    print(
        "All nine categories represented: PASSED"
    )

    print("\nGENERATED FILES")

    print(
        f"Train: {OUTPUT_DIR / 'train.csv'}"
    )

    print(
        f"Validation: {OUTPUT_DIR / 'validation.csv'}"
    )

    print(
        f"Test: {OUTPUT_DIR / 'test.csv'}"
    )

    print(
        f"Summary: {report_path}"
    )


if __name__ == "__main__":
    main()
