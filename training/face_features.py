"""Face measurements shared by the RAVDESS training code and the browser.

Everything is computed from the standard 68 face points (the iBUG layout that
OpenFace outputs). The browser converts MediaPipe's mesh to the same 68 points
and runs the same formulas in web/face_models.js, so a model trained here can
run there. Keep the two files in step: tests/face_features_parity.test.mjs
checks that they give the same numbers.

Head movement is handled in two ways. The face is first rotated so the eyes
are level. Then heights are divided by the length of the nose and widths by
the distance between the eyes, so nodding or turning a little shrinks the
measurement and its yardstick together.
"""
from __future__ import annotations

import numpy as np

FEATURES = [
    "brow_inner_height",
    "brow_middle_height",
    "brow_outer_height",
    "brow_gap",
    "eye_opening",
    "mouth_width",
    "mouth_opening",
    "lip_corner_lift",
    "upper_lip_to_nose",
]
BROW_FEATURES = FEATURES[:5]  # what the brow model looks at


def measure(points: np.ndarray) -> np.ndarray:
    """points: (..., 68, 2) image coordinates. Returns (..., 9) measurements."""
    p = np.asarray(points, np.float64)
    # Rotate so the line between the outer eye corners is level.
    eye_line = p[..., 45, :] - p[..., 36, :]
    angle = np.arctan2(eye_line[..., 1], eye_line[..., 0])
    cos, sin = np.cos(angle)[..., None], np.sin(angle)[..., None]
    x = p[..., 0] * cos + p[..., 1] * sin
    y = -p[..., 0] * sin + p[..., 1] * cos

    width = np.abs(x[..., 45] - x[..., 36])  # between the outer eye corners
    height = np.abs(y[..., 33] - y[..., 27])  # top of the nose bridge to its base
    width, height = np.maximum(width, 1e-6), np.maximum(height, 1e-6)
    eye_y = (y[..., 36] + y[..., 39] + y[..., 42] + y[..., 45]) / 4
    mean = lambda arr, *idx: sum(arr[..., i] for i in idx) / len(idx)

    return np.stack(
        [
            (eye_y - mean(y, 21, 22)) / height,
            (eye_y - mean(y, 19, 24)) / height,
            (eye_y - mean(y, 17, 26)) / height,
            np.abs(x[..., 22] - x[..., 21]) / width,
            (mean(y, 40, 41, 46, 47) - mean(y, 37, 38, 43, 44)) / height,
            np.abs(x[..., 54] - x[..., 48]) / width,
            (y[..., 66] - y[..., 62]) / height,
            (mean(y, 51, 57) - mean(y, 48, 54)) / height,
            (y[..., 51] - y[..., 33]) / height,
        ],
        axis=-1,
    )


def relative(measurements: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    """Change from the person's own neutral face, so face shape drops out."""
    return np.asarray(measurements, np.float64) - np.asarray(neutral, np.float64)


def clip_summary(rel: np.ndarray) -> np.ndarray:
    """Summarises a clip of relative measurements (frames, 9) as one row of 36."""
    return np.concatenate([rel.mean(0), rel.std(0), np.percentile(rel, 10, axis=0), np.percentile(rel, 90, axis=0)])
