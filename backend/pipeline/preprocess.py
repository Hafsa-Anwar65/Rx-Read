"""Image cleanup before the AI reads the prescription.

normal pass : resize + gentle contrast boost (keeps colour, best for most photos)
strong pass : grayscale, upscale, stronger contrast + sharpening (used on retry)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MAX_SIDE = 2000
BLUR_THRESHOLD = 40.0   # variance of Laplacian below this = probably blurry


@dataclass
class Prepared:
    data: bytes
    mime_type: str
    blurry: bool
    width: int
    height: int


def decode(image_bytes: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("The uploaded file is not a readable image")
    return img


def _resize(img: np.ndarray, target: int, allow_upscale: bool) -> np.ndarray:
    h, w = img.shape[:2]
    scale = target / max(h, w)
    if scale < 1 or (allow_upscale and scale > 1):
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=interp)
    return img


def is_blurry(img: np.ndarray) -> bool:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) < BLUR_THRESHOLD


def preprocess(image_bytes: bytes, strong: bool = False) -> Prepared:
    img = decode(image_bytes)
    blurry = is_blurry(img)

    if not strong:
        img = _resize(img, MAX_SIDE, allow_upscale=False)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    else:
        img = _resize(img, MAX_SIDE, allow_upscale=True)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        blur = cv2.GaussianBlur(gray, (0, 0), 2)
        img = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)   # unsharp mask

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Could not process the image")
    h, w = img.shape[:2]
    return Prepared(buf.tobytes(), "image/jpeg", blurry, w, h)
