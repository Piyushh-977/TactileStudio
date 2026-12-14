"""Diagnostic images. RGB tuples are used throughout, including OpenCV drawing."""
import cv2 as cv
import numpy as np

from .core import png


def histogram(hist):
    plot = np.full((320, 512, 3), 255, np.uint8)
    left = 24
    x = lambda v: left + int(v*464/255)
    cv.rectangle(plot, (x(40), 24), (x(215), 273), (255, 229, 230), -1)
    levels = np.log1p(hist)
    for i, y in enumerate(levels):
        if y > 0:
            color = (212, 55, 80) if 40 <= i <= 215 else (67, 74, 173)
            cv.line(plot, (x(i), 274), (x(i), 274-int(244*y/levels.max())), color, 3)
    cv.line(plot, (left, 275), (488, 275), (39, 40, 53), 1)
    for i in (0, 40, 128, 215, 255):
        cv.putText(plot, str(i), (x(i)-len(str(i))*5, 300), cv.FONT_HERSHEY_SIMPLEX,
                   .52, (37, 42, 67), 1, cv.LINE_AA)
    return plot


def diagnostics(m, mm):
    ink = m["ink"]
    sk = m["skeleton"]
    red = (226, 41, 64)
    result = {"ink": png(255 - ink*255, mm)}

    def expand(mask, size=3):
        return cv.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0

    def paper():
        return cv.cvtColor(255 - ink * 60, cv.COLOR_GRAY2RGB)

    skeleton = paper()
    skeleton[sk] = (70, 56, 210)
    skeleton[expand(m["ends"], 7)] = red
    result["skeleton"] = png(skeleton)

    scale = np.where(sk, m["widths"], 0.)
    full = max(.001, float(scale.max()))
    intensity = cv.dilate(scale, np.ones((3, 3), np.uint8))
    colors = cv.applyColorMap((intensity/full * 255).astype("uint8"), cv.COLORMAP_VIRIDIS)
    stroke = paper()
    stroke[intensity > 0] = colors[:, :, ::-1][intensity > 0]
    result["stroke"] = png(stroke)

    palette = np.array([[255, 255, 255], [0, 147, 133], [96, 69, 206], [29, 126, 205],
                        [188, 119, 14], [162, 68, 131]], np.uint8)
    labels = m["labels"]
    components = palette[np.where(labels, (labels-1) % 5 + 1, 0)]
    for x, y, w, h, _ in m["boxes"]:
        cv.rectangle(components, (x-2, y-2), (x+w+1, y+h+1), red, 2)
    result["components"] = png(components)

    gaps = paper()
    gaps[expand(m["mid"])] = (17, 139, 125)
    gaps[expand(m["bad"])] = red
    result["gaps"] = png(gaps)
    result["histogram"] = png(histogram(m["hist"]))
    return result
