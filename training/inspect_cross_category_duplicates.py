
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "exact_duplicate_audit.json"
)


def inspect_cross_category_duplicates():

    report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8")
    )

    groups = report["cross_category_details"]

    print("\nNEXORA - CROSS-CATEGORY DUPLICATE INVESTIGATION")
    print("=" * 65)

    print(f"Groups found: {len(groups)}")

    for index, group in enumerate(groups, start=1):

        print(f"\nDuplicate group {index}")
        print("-" * 50)

        print("Categories:", ", ".join(group["categories"]))

        for image_path in group["files"]:
            print("Image:", image_path)

    print("\nInvestigation complete.")


if __name__ == "__main__":
    inspect_cross_category_duplicates()
