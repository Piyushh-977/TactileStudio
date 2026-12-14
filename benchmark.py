"""Generate controlled flaws and compare each with a clean reference."""
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from tactile.core import Settings, png
from tactile.__main__ import batch


def fixtures():
    clean = np.full((512, 512), 255, np.uint8)
    for x in (150, 362):
        for y in (150, 362):
            cv.circle(clean, (x, y), 80, 0, 5)
    yield "clean", clean
    thin = np.full_like(clean, 255)
    for x in (150, 362):
        for y in (150, 362):
            cv.circle(thin, (x, y), 80, 0, 1)
    yield "thin", thin
    narrow = clean.copy()
    for x in (150, 362):
        for y in (150, 362):
            cv.circle(narrow, (x, y), 68, 0, 3)
    yield "narrow", narrow
    broken = clean.copy()
    for i in (150, 362):
        broken[:, i-7:i+7] = 255
        broken[i-7:i+7] = 255
    yield "broken", broken
    dots = clean.copy()
    for i in range(10, 503, 16):
        for j in range(10, 503, 16):
            dots[i:i+3, j:j+3] = 0
    yield "specks", dots
    shaded = clean.copy()
    shaded[shaded == 255] = 210
    yield "shaded", shaded
    dense = clean.copy()
    dense[100:412, 100:412] = 0
    yield "dense", dense


def benchmark(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for key, im in fixtures():
        (folder / (key+".png")).write_bytes(png(im))
    return batch(folder, folder / "analysis", Settings(), folder / "clean.png", details=False)


if __name__ == "__main__":
    sys.exit(benchmark(Path(sys.argv[1] if len(sys.argv) > 1 else "benchmark-results")))
