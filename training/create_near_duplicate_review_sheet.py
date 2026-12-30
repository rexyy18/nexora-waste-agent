
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import csv
import math

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = (
    ROOT / "data" / "raw" / "mwcd"
    / "Waste_classification_dataset.zip"
)

CANDIDATES_CSV = (
    ROOT / "data" / "manifests"
    / "near_duplicate_candidates.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed"
    / "near_duplicate_review" / "glass_trash"
)

REVIEW_CSV = (
    ROOT / "data" / "manifests"
    / "glass_trash_visual_review.csv"
)

CATEGORY_A = "glass"
CATEGORY_B = "trash"

PAIRS_PER_PAGE = 10

THUMB_WIDTH = 300
THUMB_HEIGHT = 190

PAGE_WIDTH = 1400
ROW_HEIGHT = 230
HEADER_HEIGHT = 100


def load_font(size=18):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def create_thumbnail(image_bytes):
    with Image.open(BytesIO(image_bytes)) as image:
        image.load()
        image = image.convert("RGB")
        image.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

        canvas = Image.new(
            "RGB",
            (THUMB_WIDTH, THUMB_HEIGHT),
            "white"
        )

        x = (THUMB_WIDTH - image.width) // 2
        y = (THUMB_HEIGHT - image.height) // 2

        canvas.paste(image, (x, y))

        return canvas


def main():

    if not ARCHIVE.exists():
        raise FileNotFoundError(ARCHIVE)

    if not CANDIDATES_CSV.exists():
        raise FileNotFoundError(CANDIDATES_CSV)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Read and filter the candidate pairs.
    with CANDIDATES_CSV.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        all_candidates = list(csv.DictReader(file))

    candidates = []

    for pair in all_candidates:

        if pair["cross_category"].lower() != "true":
            continue

        categories = {
            pair["category_a"],
            pair["category_b"]
        }

        if categories == {CATEGORY_A, CATEGORY_B}:
            candidates.append(pair)

    # Review closest perceptual matches first.
    candidates.sort(
        key=lambda pair: int(pair["hamming_distance"])
    )

    if not candidates:
        print("No matching candidate pairs found.")
        return

    print(f"Glass-trash candidate pairs: {len(candidates)}")

    review_records = []

    with ZipFile(ARCHIVE, "r") as archive:

        total_pages = math.ceil(
            len(candidates) / PAIRS_PER_PAGE
        )

        for page_index in range(total_pages):

            start = page_index * PAIRS_PER_PAGE
            end = start + PAIRS_PER_PAGE

            page_pairs = candidates[start:end]

            page = Image.new(
                "RGB",
                (
                    PAGE_WIDTH,
                    HEADER_HEIGHT + ROW_HEIGHT * len(page_pairs)
                ),
                "#f2f2f2"
            )

            draw = ImageDraw.Draw(page)

            title_font = load_font(25)
            label_font = load_font(16)
            small_font = load_font(13)

            draw.text(
                (30, 20),
                "NEXORA - GLASS / TRASH NEAR-DUPLICATE REVIEW",
                fill="black",
                font=title_font
            )

            draw.text(
                (30, 62),
                f"Page {page_index + 1} of {total_pages} | "
                f"{len(candidates)} candidate pairs",
                fill="black",
                font=label_font
            )

            for row_index, pair in enumerate(page_pairs):

                y = HEADER_HEIGHT + row_index * ROW_HEIGHT

                image_a_path = pair["image_a"]
                image_b_path = pair["image_b"]

                image_a_bytes = archive.read(image_a_path)
                image_b_bytes = archive.read(image_b_path)

                image_a = create_thumbnail(image_a_bytes)
                image_b = create_thumbnail(image_b_bytes)

                draw.text(
                    (20, y + 5),
                    f"PAIR {start + row_index + 1} | "
                    f"Hamming distance: {pair['hamming_distance']}",
                    fill="black",
                    font=label_font
                )

                image_a_x = 20
                image_b_x = 720
                image_y = y + 32

                page.paste(image_a, (image_a_x, image_y))
                page.paste(image_b, (image_b_x, image_y))

                draw.text(
                    (image_a_x, image_y + THUMB_HEIGHT + 5),
                    f"{pair['category_a'].upper()} | "
                    f"{Path(image_a_path).name}",
                    fill="black",
                    font=small_font
                )

                draw.text(
                    (image_b_x, image_y + THUMB_HEIGHT + 5),
                    f"{pair['category_b'].upper()} | "
                    f"{Path(image_b_path).name}",
                    fill="black",
                    font=small_font
                )

                draw.line(
                    (680, image_y, 680, image_y + THUMB_HEIGHT),
                    fill="#999999",
                    width=2
                )

                review_records.append({
                    "image_a": image_a_path,
                    "image_b": image_b_path,
                    "category_a": pair["category_a"],
                    "category_b": pair["category_b"],
                    "hamming_distance": pair["hamming_distance"],
                    "visual_review_status": "PENDING",
                    "review_observation": ""
                })

            output_path = (
                OUTPUT_DIR
                / f"glass_trash_page_{page_index + 1:02d}.png"
            )

            page.save(output_path)

            print(f"Created: {output_path}")

    # Create a review register.
    with REVIEW_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "image_a",
            "image_b",
            "category_a",
            "category_b",
            "hamming_distance",
            "visual_review_status",
            "review_observation"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(review_records)

    print("\nVisual review sheet generation completed.")
    print(f"Candidate pairs: {len(candidates)}")
    print(f"Review pages: {total_pages}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Review register: {REVIEW_CSV}")


if __name__ == "__main__":
    main()
