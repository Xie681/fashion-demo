"""Generate reproducible edge-case test images."""

from pathlib import Path

import numpy as np

from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parents[1]

OUTPUT = BASE / "experiments" / "edge_cases" / "inputs"

OUTPUT.mkdir(parents=True, exist_ok=True)

Image.new(
    "RGB", (640, 480), "white"
).save(OUTPUT / "white.png")

Image.new(
    "RGB", (640, 480), "black"
).save(OUTPUT / "black.png")

rng = np.random.default_rng(42)

noise = rng.integers(
    0, 256,
    (480, 640, 3),
    dtype=np.uint8
)

Image.fromarray(noise).save(
    OUTPUT / "noise.png"
)

with Image.open(BASE / "examples/test4.jpg") as source:

    image = ImageOps.exif_transpose(source).convert("RGB")

    image.resize((32, 32)).save(
        OUTPUT / "tiny.png"
    )

    image.resize((4096, 3072)).save(
        OUTPUT / "large.jpg",
        quality=90
    )

    image.convert("L").save(
        OUTPUT / "grayscale.png"
    )

    image.crop((450, 0, 900, 190)).save(
        OUTPUT / "no_person.png"
    )

    rgba = image.convert("RGBA")

    alpha = Image.new("L", image.size, 255)

    alpha.paste(0, (0, 0, 100, 100))

    rgba.putalpha(alpha)

    rgba.save(OUTPUT / "transparent.png")

(OUTPUT / "corrupted.jpg").write_bytes(
    b"This is not a valid image."
)

for path in sorted(OUTPUT.iterdir()):
    print(path.name, path.stat().st_size, "bytes")

print("Test image generation: PASSED")
