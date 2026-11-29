"""Assemble the captured SPA frames into a looping demo GIF.

Run with the project virtualenv:  .\\.venv\\Scripts\\python.exe tools\\e2e\\gif.py
Frames come from tools/e2e/.frames/ (written by capture-gif.mjs) and are deleted
after the GIF is written.
"""

import shutil
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FRAMES = HERE / ".frames"
OUTPUT = ROOT / "docs" / "assets" / "demo" / "spa" / "demo.gif"

WIDTH = 1100
COLOURS = 128
DURATION_MS = 180


def main() -> None:
    paths = sorted(FRAMES.glob("frame-*.png"))
    if not paths:
        raise SystemExit(f"No frame-*.png files found in {FRAMES}")

    frames = []
    source_colours = []
    for path in paths:
        with Image.open(path) as source:
            # Blank check on the unquantised screenshots (>300 unique colours).
            probe = source.convert("RGB").resize(
                (360, 225), Image.Resampling.LANCZOS
            )
            source_colours.append(len(probe.getcolors(maxcolors=360 * 225) or []))
            height = round(source.height * WIDTH / source.width)
            resized = source.convert("RGB").resize(
                (WIDTH, height), Image.Resampling.LANCZOS
            )
            quantized = resized.quantize(
                colors=COLOURS,
                method=Image.Quantize.FASTOCTREE,
                dither=Image.Dither.FLOYDSTEINBERG,
            )
            # Pillow silently drops pixel-identical consecutive GIF frames and
            # stacks their durations, which would collapse static holds (66
            # captured frames -> 21, 180 ms -> 1260 ms). A single alternating
            # corner pixel keeps every frame while being invisible in a 1100px
            # wide demo.
            quantized.putpixel((0, 0), len(frames) % 2)
            frames.append(quantized)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        OUTPUT,
        save_all=True,
        append_images=frames[1:],
        duration=DURATION_MS,
        loop=0,  # loop forever
        # Do not let the writer optimise palettes; the alternating corner
        # pixel above already prevents frame coalescing.
        optimize=False,
    )

    output_bytes = OUTPUT.stat().st_size
    print(f"frame count: {len(frames)}")
    print(f"output bytes: {output_bytes}")
    print(f"per-frame duration: {DURATION_MS} ms")
    print(f"dimensions: {frames[0].size[0]}x{frames[0].size[1]}")
    for label, index in (
        ("frame 1", 0),
        ("middle", len(frames) // 2),
        ("last", len(frames) - 1),
    ):
        print(f"{label} source unique colours: {source_colours[index]}")
        assert source_colours[index] > 300, f"{label} source screenshot looks blank"

    shutil.rmtree(FRAMES)
    print(f"deleted temp frames: {FRAMES}")


if __name__ == "__main__":
    main()
