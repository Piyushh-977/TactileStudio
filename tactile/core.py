"""Reference-free tactile evaluation. All public image arrays use RGB or gray uint8."""
from dataclasses import asdict, dataclass
from io import BytesIO
from math import isfinite

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.morphology import skeletonize
from skimage.metrics import structural_similarity

KEYS = ("spacing", "stroke", "closure", "feature", "clutter", "binarity")
EPS = 1e-8


@dataclass(frozen=True)
class Settings:
    width_mm: float = 99.84
    size: int = 512
    gap_mm: float = 3.2
    stroke_mm: float = .5
    feature_mm: float = 3.
    rho_lo: float = .02
    rho_hi: float = .12
    kappa: float = 2.5
    threshold: int = 127
    mode: str = "evaluate"
    line_px: int = 3
    invert: bool = False

    def __post_init__(self):
        if self.mode not in ("evaluate", "edges", "drawing", "silhouette", "binary", "restore", "otsu"):
            raise ValueError("Unknown conversion mode.")
        for name, lo, hi in (("width_mm", 1, 2000), ("size", 128, 1536),
                             ("gap_mm", .01, 50), ("stroke_mm", .01, 25),
                             ("feature_mm", .01, 100), ("kappa", 0, 100),
                             ("threshold", 1, 254), ("line_px", 1, 15)):
            v = getattr(self, name)
            if not isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"{name} must be between {lo} and {hi}.")
        if not 0 < self.rho_lo < self.rho_hi <= 1:
            raise ValueError("Ink limits must increase and lie between 0 and 1.")
        if any(type(n) is not int for n in (self.size, self.threshold, self.line_px)):
            raise ValueError("Resolution, threshold and line width must be integers.")
        if type(self.invert) is not bool:
            raise ValueError("Invert must be true or false.")


def load(source):
    try:
        with Image.open(source, formats=["PNG", "JPEG", "WEBP", "BMP", "TIFF"]) as im:
            w, h = im.size
            if min(w, h) < 8 or max(w, h) > 12 * min(w, h) or w*h > 24_000_000:
                raise ValueError("Use an image of 8 px or more per side, up to 24 MP and 12:1 aspect ratio.")
            rgba = ImageOps.exif_transpose(im).convert("RGBA")
            paper = Image.new("RGB", rgba.size, "white")
            paper.paste(rgba, mask=rgba.getchannel("A"))
            return np.asarray(paper)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Cannot read that image. Try a valid PNG, JPEG, WebP, BMP or TIFF.") from exc


def resize(rgb, size):
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    return cv.resize(rgb, (round(w * scale), round(h * scale)),
                     interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)


def generate(gray, cfg):
    """Return grayscale candidate prior to scoring. Evaluation preserves mid-tones."""
    if cfg.invert:
        gray = 255 - gray
    if cfg.mode == "evaluate":
        return gray
    mask = (gray <= cfg.threshold).astype(np.uint8)
    if cfg.mode == "binary":
        return 255 - mask*255
    if cfg.mode == "otsu":
        _, mask = cv.threshold(gray, 0, 1, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
    if cfg.mode == "restore":
        from .restore import restore
        mask = restore(gray, cfg.threshold)
    if cfg.mode == "edges":
        smooth = cv.bilateralFilter(gray, 9, 65, 6)
        smooth = cv.GaussianBlur(smooth, (5, 5), 1.2)
        mask = cv.Canny(smooth, cfg.threshold * .45, cfg.threshold)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if cfg.mode == "silhouette":
        contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        mask.fill(0)
        cv.drawContours(mask, contours, -1, 1, 1)
    return render_ink(mask, cfg)


def render_ink(mask, cfg):
    """Shared cleanup, thinning and stroke expansion for all outline extractors."""
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv.CC_STAT_AREA] >= max(4, round(cfg.size * (.045 if cfg.mode == "edges" else .016)))
    keep[0] = False
    axes = skeletonize(keep[labels]).astype(np.uint8)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (cfg.line_px, cfg.line_px))
    return 255 - cv.dilate(axes, kernel) * 255


def coverage_score(rho, low, high):
    return max(0., min(rho/low, 1., 1. - (rho-high)/high))


def measure(gray, cfg):
    """Equations 3.1–3.29. Keep pixel maps for the diagnostic views."""
    h, w = gray.shape
    mm = cfg.width_mm / w
    ink = (gray <= cfg.threshold).astype(np.uint8)
    amount = int(ink.sum())
    valid = 0 < amount < ink.size
    sk = skeletonize(ink) if valid else np.zeros_like(ink, bool)
    length = int(sk.sum())
    background = 1 - ink
    gaps = 2 * mm * cv.distanceTransform(background, cv.DIST_L2, 5)
    mid = skeletonize(background) & (gaps < 4 * cfg.gap_mm) if valid else sk
    bad = mid & (gaps < cfg.gap_mm)
    spacing = max(0., 1 - bad.sum() / (length + EPS)) if length else 0.

    width_map = 2 * mm * cv.distanceTransform(ink, cv.DIST_L2, 5) if valid else np.zeros_like(gaps)
    widths = width_map[sk].astype(float)
    median = float(np.median(widths)) if length else 0.
    cv_width = float(widths.std() / (widths.mean()+EPS)) if length else 0.
    stroke = min(1., median / cfg.stroke_mm) * max(0., 1 - cv_width)
    counts = cv.boxFilter(sk.astype(np.uint8), -1, (3, 3), normalize=False,
                         borderType=cv.BORDER_CONSTANT)
    ends = sk & (counts == 2)  # includes the centre itself
    closure = max(0., 1 - ends.sum() / (2 * max(1, length / 100))) if length else 0.

    _, labels, stats, _ = cv.connectedComponentsWithStats(ink, connectivity=8)
    areas = stats[1:, cv.CC_STAT_AREA]
    small = areas < (cfg.feature_mm / mm)**2
    feature = areas[~small].sum() / (amount + EPS)
    rho = amount / ink.size
    clutter = coverage_score(rho, cfg.rho_lo, cfg.rho_hi)
    hist = np.bincount(gray.ravel(), minlength=256)
    mass = float(hist[40:216].sum() / gray.size)
    binarity = max(0., 1 - cfg.kappa * mass)
    scores = dict(zip(KEYS, map(float, [spacing, stroke, closure, feature, clutter, binarity])))
    report = dict(trs=sum(scores.values())/6, scores=scores, settings=asdict(cfg),
                  measurements=dict(width=w, height=h, mm_per_px=mm, skeleton_px=length,
                                    gap_samples=int(mid.sum()), narrow_gaps=int(bad.sum()),
                                    median_mm=median, width_cv=cv_width, endpoints=int(ends.sum()),
                                    components=len(areas), small=int(small.sum()), coverage=rho,
                                    midgray=mass), warning=None)
    if not valid:
        report["warning"] = ("No ink detected." if not amount else "The entire canvas is ink.") +             " Change the threshold or mode before interpreting TRS."
    maps = dict(ink=ink, skeleton=sk, widths=width_map, labels=labels,
                boxes=stats[1:][small], mid=mid, bad=bad, ends=ends, hist=hist)
    return report, maps


def run(rgb, cfg, reference=None):
    scaled = resize(rgb, cfg.size)
    gray = cv.cvtColor(scaled, cv.COLOR_RGB2GRAY)
    candidate = generate(gray, cfg)
    report, maps = measure(candidate, cfg)
    if cfg.mode == "otsu":
        report["auto_threshold"] = int(cv.threshold(255-gray if cfg.invert else gray, 0, 1,
                                                     cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[0])
    if cfg.mode == "restore":
        report["model"] = "scan-repair-v1"
    report["source_size"] = [rgb.shape[1], rgb.shape[0]]
    if reference is not None:
        ref = cv.cvtColor(resize(reference, cfg.size), cv.COLOR_RGB2GRAY)
        if ref.shape != gray.shape:
            raise ValueError("The reference must have the same aspect ratio as the source.")
        report["ssim"] = float(structural_similarity(ref, candidate, data_range=255))
    return report, maps, candidate


def png(array, mm_per_px=None):
    out = BytesIO()
    opts = {} if mm_per_px is None else {"dpi": (25.4 / mm_per_px,)*2}
    Image.fromarray(array).save(out, format="PNG", **opts)
    return out.getvalue()
