"""Sequential video decoding (PyAV) and the image preprocessing shared by both datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import av
import cv2
import numpy as np

WRIST_SHAPE = (480, 640)     # H, W  (D435i)
TACTILE_SHAPE = (240, 420)   # H, W  (UMI pads are 400 x 700)


def decode_range(path: Path, start_s: float, stop_s: float, fps: int, count: int) -> Iterator[np.ndarray]:
    """Yield exactly ``count`` RGB frames for timestamps start_s + k/fps (nearest decoded frame)."""
    container = av.open(str(path))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    container.seek(int(max(start_s - 1.0, 0) / stream.time_base), stream=stream, backward=True, any_frame=False)
    k = 0
    last = None
    for frame in container.decode(stream):
        t = float(frame.pts * stream.time_base)
        if t < start_s - 0.5 / fps:
            continue
        img = frame.to_ndarray(format="rgb24")
        while k < count and t >= start_s + (k - 0.5) / fps:
            yield img
            k += 1
        last = img
        if k >= count or t > stop_s + 1.0:
            break
    container.close()
    while k < count and last is not None:  # pad the tail with the last frame
        yield last
        k += 1
    if k < count:
        raise RuntimeError(f"{path}: no frames in [{start_s}, {stop_s}]")


def center_crop_resize(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Crop the largest centred window with the target aspect ratio, then resize."""
    h, w = img.shape[:2]
    th, tw = shape
    target = tw / th
    if w / h > target:
        nw = int(round(h * target))
        x0 = (w - nw) // 2
        img = img[:, x0:x0 + nw]
    else:
        nh = int(round(w / target))
        y0 = (h - nh) // 2
        img = img[y0:y0 + nh]
    return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)


def wrist_image(img: np.ndarray) -> np.ndarray:
    return center_crop_resize(img, WRIST_SHAPE)


def tactile_image(img: np.ndarray) -> np.ndarray:
    return center_crop_resize(img, TACTILE_SHAPE)
