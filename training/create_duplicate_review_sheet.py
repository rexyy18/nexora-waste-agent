
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import json

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = ROOT / "data/raw/mwcd/Waste_classification_dataset.zip"

REPORT = ROOT / "data/manifests/exact_duplicate_audit.json"

OUTPUT_DIR = ROOT / "data/processed/duplicate_review"

OUTPUT_IMAGE = OUTPUT_DIR / "cross_category_duplicate_review.png"


def create_review_sheet():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    groups = report["cross_category_details"]

    cell_width = 360
    image_height = 250
    text_height = 75
    margin = 20
    gap = 15

    columns = 2
    rows = sum(len(group["files"]) for group in groups)

    canvas_width = columns * cell_width + (columns + 1) * gap
    canvas_height = rows * (image_height + text_height) + (
        rows + 1
    ) * gap

    sheet = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
        title_font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
        title_font = font

    with ZipFile(ARCHIVE, "r") as archive:

        position = 0

        for group_number, group in enumerate(groups, start=1):

            draw.text(
                (gap, position * (image_height + text_height) + 5),
                f"Duplicate Group {group_number}",
                fill="black",
                font=title_font
            )

            position += 1

            for image_path in group["files"]:

                image_bytes = archive.read(image_path)

                with Image.open(BytesIO(image_bytes)) as image:
                    image = image.convert("RGB")
                    image.thumbnail((cell_width - 20, image_height - 20))

                    column = (position - 1) % columns
                    row = (position - 1) // columns

                    x = gap + column * (cell_width + gap)
                    y = gap + row * (
                        image_height + text_height + gap
                    )

                    draw.rectangle(
                        [
                            x, y,
                            x + cell_width,
                            y + image_height + text_height
                        ],
                        outline="gray",
                        width=2
                    )

                    image_x = x + (cell_width - image.width) // 2
                    image_y = y + 10

                    sheet.paste(image, (image_x, image_y))

                    draw.text(
                        (x + 10, y + image_height),
                        f"Label: {Path(image_path).parts[1]}",
                        fill="blue",
                        font=font
                    )

                    draw.text(
                        (x + 10, y + image_height + 25),
                        Path(image_path).name[:42],
                        fill="black",
                        font=font
                    )

                position += 1

    sheet.save(OUTPUT_IMAGE)

    print("\nNEXORA - CROSS-CATEGORY DUPLICATE VISUAL REVIEW")
    print("=" * 60)
    print(f"Duplicate groups: {len(groups)}")
    print("Images included:", sum(len(g["files"]) for g in groups))
    print(f"Contact sheet saved: {OUTPUT_IMAGE}")


if __name__ == "__main__":
    create_review_sheet()
