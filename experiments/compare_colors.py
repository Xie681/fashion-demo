import sys
import csv
import json
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from segmentation import load_segmenter, segment
from optimization.segmentation_refine import refine_mask
from optimization.color_analysis import extract_dominant_colors

OUTPUT_DIR = BASE_DIR / "experiments" / "color_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading DeepLabV3...")
model, weights = load_segmenter()

person_id = weights.meta["categories"].index("person")

records = []
summary = []

for image_path in sorted((BASE_DIR / "examples").glob("*.jpg")):

    print("\n" + "=" * 50)
    print("Image:", image_path.name)

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    original_mask = segment(image, model, weights)

    mask, _ = refine_mask(
        original_mask,
        person_id=person_id
    )

    colors = extract_dominant_colors(
        image,
        mask,
        person_id=person_id,
        k=5,
        max_samples=20000,
        seed=42
    )

    if not colors:
        print("No person region found")
        continue

    preview = image.copy()
    preview.thumbnail((440, 600))

    canvas = Image.new(
        "RGB",
        (1000, max(680, preview.height + 80)),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    title_font = ImageFont.load_default(size=26)
    text_font = ImageFont.load_default(size=20)
    small_font = ImageFont.load_default(size=16)

    draw.text(
        (25, 20),
        f"Dominant Colors - {image_path.name}",
        fill="#202020",
        font=title_font
    )

    canvas.paste(preview, (25, 65))

    for rank, color in enumerate(colors, start=1):

        ratio = color["ratio"]
        rgb = tuple(color["rgb"])
        hex_code = color["hex"]

        print(
            f"Color {rank}: {hex_code} "
            f"RGB={rgb} Ratio={ratio:.2%}"
        )

        y = 75 + (rank - 1) * 105

        draw.rectangle(
            (500, y, 570, y + 70),
            fill=rgb,
            outline="#CCCCCC"
        )

        draw.text(
            (590, y),
            f"{rank}. {hex_code}",
            fill="#202020",
            font=text_font
        )

        draw.text(
            (590, y + 30),
            f"RGB: {rgb} | {ratio:.2%}",
            fill="#555555",
            font=small_font
        )

        draw.rectangle(
            (590, y + 55, 960, y + 68),
            fill="#EEEEEE"
        )

        bar_width = round(370 * ratio)

        if bar_width > 0:
            draw.rectangle(
                (590, y + 55,
                 590 + bar_width - 1, y + 68),
                fill=rgb
            )

        records.append({
            "image": image_path.name,
            "rank": rank,
            "hex": hex_code,
            "red": rgb[0],
            "green": rgb[1],
            "blue": rgb[2],
            "ratio_percent": round(ratio * 100, 4),
            "sample_pixels": color["sample_pixels"],
            "region_pixels": color["region_pixels"]
        })

    # Draw proportional color palette.
    x = 500
    cumulative = 0.0

    for color in colors:

        cumulative += color["ratio"]
        end_x = 500 + round(460 * cumulative)

        if end_x > x:
            draw.rectangle(
                (x, 610, end_x - 1, 645),
                fill=tuple(color["rgb"])
            )

        x = end_x

    draw.text(
        (500, 655),
        "Person-region colors, not clothing-only colors",
        fill="#555555",
        font=small_font
    )

    canvas.save(
        OUTPUT_DIR / f"{image_path.stem}_palette.png"
    )

    with (
        OUTPUT_DIR / f"{image_path.stem}_colors.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            colors, f,
            ensure_ascii=False,
            indent=2
        )

    summary.append({
        "image": image_path.name,
        "dominant_color": colors[0]["hex"],
        "dominant_ratio": round(colors[0]["ratio"] * 100, 4),
        "color_count": len(colors),
        "region_pixels": colors[0]["region_pixels"],
        "sample_pixels": colors[0]["sample_pixels"]
    })


def save_csv(filename, rows):

    if not rows:
        return

    with (OUTPUT_DIR / filename).open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


if not records:
    raise RuntimeError("No valid color analysis results")

save_csv("colors.csv", records)
save_csv("summary.csv", summary)

print("\nExperiment completed.")
print("Results:", OUTPUT_DIR)
