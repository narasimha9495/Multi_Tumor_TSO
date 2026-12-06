"""
Macenko stain normalisation and the tissue-content check.

Pure numpy so the pipeline does not depend on torchstain being installed;
swap in torchstain later if you want the GPU path.
"""

import numpy as np


def tissue_fraction(rgb, sat_thresh=0.10, val_thresh=0.90):
    """
    Fraction of pixels that look like tissue rather than slide background.
    Background on an H&E scan is bright and almost colourless.
    """
    a = np.asarray(rgb, dtype=np.float32) / 255.0
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return float(np.mean((sat > sat_thresh) & (mx < val_thresh)))


def _od(rgb, io=240):
    a = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    return -np.log10(np.maximum(a, 1.0) / io)


def stain_matrix(rgb, beta=0.15, alpha=1.0, io=240):
    """Estimate the two dominant stain vectors (haematoxylin, eosin)."""
    od = _od(rgb, io)
    od = od[np.linalg.norm(od, axis=1) > beta]
    if len(od) < 10:
        return None

    _, _, v = np.linalg.svd(od - od.mean(0), full_matrices=False)
    plane = od @ v[:2].T
    ang = np.arctan2(plane[:, 1], plane[:, 0])
    lo, hi = np.percentile(ang, alpha), np.percentile(ang, 100 - alpha)

    e1 = v[:2].T @ np.array([np.cos(lo), np.sin(lo)])
    e2 = v[:2].T @ np.array([np.cos(hi), np.sin(hi)])
    he = np.stack([e1, e2] if e1[0] > e2[0] else [e2, e1], axis=1)
    return he / np.maximum(np.linalg.norm(he, axis=0, keepdims=True), 1e-6)


DEFAULT_TARGET = np.array([[0.5626, 0.2159],
                           [0.7201, 0.8012],
                           [0.4062, 0.5581]])
DEFAULT_MAXC = np.array([1.9705, 1.0308])


def normalise(rgb, target=DEFAULT_TARGET, target_maxc=DEFAULT_MAXC, io=240):
    """Map a tile onto the reference stain profile. Returns uint8 RGB."""
    rgb = np.asarray(rgb)
    h, w = rgb.shape[:2]

    src = stain_matrix(rgb, io=io)
    if src is None:
        return rgb.astype(np.uint8)

    od = _od(rgb, io).T
    conc, *_ = np.linalg.lstsq(src, od, rcond=None)

    maxc = np.percentile(conc, 99, axis=1)
    maxc = np.where(maxc < 1e-6, 1.0, maxc)
    conc = conc * (target_maxc / maxc)[:, None]

    out = io * np.exp(-target @ conc)
    return np.clip(out.T.reshape(h, w, 3), 0, 255).astype(np.uint8)
