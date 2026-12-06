"""Image cleanup before the AI reads the prescription.

Both passes first find the sheet of paper in a phone photo (table, hand and
background around it) and flatten it, as a document scanner app would.

normal pass : crop + flatten the page, gentle contrast boost (keeps colour)
strong pass : crop + flatten, remove shadows, grayscale, upscale, sharpen (used on retry)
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
    page_cropped: bool = False      # True when the paper was found and flattened
    problems: list[str] = None      # dark / washed-out photo warnings


MIN_SIDE = 400          # shorter side below this: too few pixels to read handwriting


def decode(image_bytes: bytes) -> np.ndarray:
    """JPEG/PNG through OpenCV (which also applies the phone's rotation flag); anything else
    (HEIC from iPhones, WEBP, TIFF, ...) through Pillow."""
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        import io

        from PIL import Image, ImageOps
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            pass
        with Image.open(io.BytesIO(image_bytes)) as pil:
            pil = ImageOps.exif_transpose(pil).convert("RGB")
            return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise ValueError("The uploaded file is not a readable image. Please send a photo (JPG, PNG or HEIC)") from exc


def photo_problems(img: np.ndarray) -> list[str]:
    """Plain-language problems with the photo itself (shown to the patient as flags)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    problems = []
    if mean < 70:
        problems.append("Photo is very dark. Retake it in better light for better accuracy")
    elif mean > 235 and float(gray.std()) < 25:
        problems.append("Photo is very bright / washed out. Avoid the flash or direct light and retake it")
    return problems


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


def _order_corners(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype("float32")
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")


def find_page(img: np.ndarray) -> np.ndarray | None:
    """Corners of the paper sheet (tl, tr, br, bl) or None if no clear page outline is visible.
    Only accepts a large, convex four-sided shape, so a photo that is already just the page is left alone."""
    h, w = img.shape[:2]
    scale = 800 / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
    scale = min(scale, 1.0)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = small.shape[0] * small.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        a = cv2.contourArea(c)
        if a < 0.25 * area or a > 0.97 * area:     # too small, or the whole frame (already cropped)
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return _order_corners(approx / scale)
    return None


def flatten_page(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 200 or height < 200:
        return img
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(corners, dst), (width, height))


def remove_shadows(gray: np.ndarray) -> np.ndarray:
    """Divide by the blurred background so shadows and uneven light become plain white paper."""
    background = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 21)
    return cv2.normalize(cv2.divide(gray, background, scale=255), None, 0, 255, cv2.NORM_MINMAX)


def preprocess(image_bytes: bytes, strong: bool = False) -> Prepared:
    img = decode(image_bytes)
    if min(img.shape[:2]) < MIN_SIDE:
        raise ValueError("The photo is too small to read. Take it closer, with the whole prescription filling the screen")
    problems = photo_problems(img)
    blurry = is_blurry(img)
    corners = find_page(img)
    cropped = corners is not None
    if cropped:
        img = flatten_page(img, corners)

    if not strong:
        img = _resize(img, MAX_SIDE, allow_upscale=False)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    else:
        img = _resize(img, MAX_SIDE, allow_upscale=True)
        gray = remove_shadows(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        blur = cv2.GaussianBlur(gray, (0, 0), 2)
        img = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)   # unsharp mask

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Could not process the image")
    h, w = img.shape[:2]
    return Prepared(buf.tobytes(), "image/jpeg", blurry, w, h, cropped, problems)
