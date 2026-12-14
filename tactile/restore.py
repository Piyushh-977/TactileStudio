"""CPU inference for the bundled scan model. No PyTorch runtime is required."""
from pathlib import Path
import cv2 as cv
import numpy as np

MODEL = Path(__file__).with_name("models") / "restore.onnx"


def restore(gray, threshold, model=MODEL):
    # Make a fresh network per request. OpenCV Net.setInput stores mutable state.
    if not model.is_file():
        raise ValueError("Scan repair model is missing. Restore tactile/models/restore.onnx.")
    net = cv.dnn.readNetFromONNX(str(model))
    h, w = gray.shape
    padded = cv.copyMakeBorder(gray,16,16+(-h)%4,16,16+(-w)%4,cv.BORDER_REFLECT_101)
    net.setInput((1 - padded.astype(np.float32)/255)[None, None])
    logits = net.forward()[0, 0, 16:h+16, 16:w+16]
    # As in line art, increasing the slider admits more ink.
    cutoff = np.log((255-threshold)/threshold)
    return (logits >= cutoff).astype(np.uint8)
