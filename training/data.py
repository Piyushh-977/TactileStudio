"""Reproducible class split and aligned synthetic scans of TactileNet drawings."""
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np

from tactile.core import load, resize

SEED = 824
RES = 384


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def images(root):
    """Select line drawings and reject nearly identical thumbnails across the corpus."""
    files = sorted(f for f in root.glob("*/Inputs/*") if f.suffix.lower() in {".jpeg", ".jpg", ".png"})
    if not files:
        raise ValueError("Specify the TactileNet train directory containing class/Inputs/images.")
    names = sorted({p.parent.parent.name for p in files}, key=lambda s: sha256(s.encode()).hexdigest())
    partition = {c: ("test" if i < 8 else "validation" if i < 16 else "train")
                 for i, c in enumerate(names)}
    rows, thumbs, seen = [], [], set()
    for f in files:
        uid = digest(f)
        if uid in seen:
            continue
        seen.add(uid)
        if f.stat().st_size < 160:
            raise ValueError(f"Download the actual images with Git LFS before running. Found pointer {f}")
        try:
            gray = cv.cvtColor(resize(load(f), RES), cv.COLOR_RGB2GRAY)
        except ValueError:
            continue
        if min(gray.shape) < 128 or np.mean(gray > 220) < .72:
            continue
        _, ink = cv.threshold(gray, 0, 1, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
        if not .009 <= ink.mean() <= .16:
            continue
        thumb = cv.resize(ink.astype(np.float32), (32,32), interpolation=cv.INTER_AREA).ravel()
        thumb /= max(np.linalg.norm(thumb), 1e-6)
        if any(float(t @ thumb) > .96 for t in thumbs):
            continue
        thumbs.append(thumb)
        cls = f.parent.parent.name
        rows.append(dict(path=f.relative_to(root).as_posix(), sha256=uid, category=cls,
                         split=partition[cls], seed=int(uid[:8],16)))
    return rows


def clean(root, row):
    path = Path(root)/row["path"]
    if digest(path) != row["sha256"]:
        raise ValueError(f"Checksum mismatch at {path}")
    gray = cv.cvtColor(resize(load(path), RES), cv.COLOR_RGB2GRAY)
    return cv.threshold(gray, 0, 1, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]


def patch(ink, rng, size=96):
    """Keep strokes in most crops while providing some empty background examples."""
    h, w = ink.shape
    for _ in range(6):
        x, y = rng.integers(w-size+1), rng.integers(h-size+1)
        crop = ink[y:y+size, x:x+size]
        if crop.mean() > .02 or rng.random() < .06:
            break
    if rng.random() < .5:
        crop = crop[:, ::-1]
    return np.ascontiguousarray(np.rot90(crop, int(rng.integers(4))))


def scan(ink, rng):
    """Simulate uneven paper, faded ink, breaks, blur, texture, dust and camera noise."""
    h,w = ink.shape
    def field(grid):
        coarse = rng.random((grid,grid), dtype=np.float32)
        return cv.resize(coarse, (w,h), interpolation=cv.INTER_CUBIC).clip(0,1)
    paper = rng.uniform(205,255) - rng.uniform(12,110) * field(3)
    if rng.random() < .7:
        paper -= rng.uniform(5,40) * field(max(3, w//10))
    pigment = ink.astype(np.float32)
    if rng.random() < .65:
        cuts = (rng.random(ink.shape) < .0013) & (ink > 0)
        pigment[cv.dilate(cuts.astype(np.uint8), np.ones((4,4),np.uint8)) > 0] = 0
    contrast = rng.uniform(.36,.97) * (.7 + .3 * field(4))
    image = paper * (1. - pigment * contrast)
    if rng.random() < .8:
        specks = (rng.random(ink.shape) < rng.uniform(.0002,.004)).astype(np.uint8)
        if rng.random() < .6:
            specks = cv.dilate(specks, np.ones((2,2),np.uint8))
        image *= 1. - specks*rng.uniform(.3,.95)
    image = cv.GaussianBlur(image, (5,5), rng.uniform(.25,1.15))
    image += rng.standard_normal(ink.shape, dtype=np.float32) * rng.uniform(1,15)
    return np.clip(image, 0, 255).astype(np.uint8)
