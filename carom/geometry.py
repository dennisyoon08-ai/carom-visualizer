"""Vehicle geometry helpers (all in the ground XYZ frame, meters)."""
import numpy as np

from .schema import D


def unit_axes(rows: np.ndarray):
    """Unit heading and left vectors (N, 2) on the ground plane.

    The doc gives heading/left in meters without saying their length, so they
    are normalized. Falls back to the velocity direction, then to +x.
    """
    h = rows[:, D.HEADING][:, :2].copy()
    n = np.linalg.norm(h, axis=1)
    bad = n < 1e-9
    if bad.any():
        v = rows[bad][:, D.VEL][:, :2]
        vn = np.linalg.norm(v, axis=1)
        h[bad] = np.where(vn[:, None] > 0.3, v, [1.0, 0.0])
        n = np.linalg.norm(h, axis=1)
    h /= n[:, None]
    left = np.stack([-h[:, 1], h[:, 0]], axis=1)  # z-up right-handed: left = rot90(heading)
    return h, left


def footprints(rows: np.ndarray) -> np.ndarray:
    """(N, 4, 2) corners: rear-right, front-right, front-left, rear-left."""
    if len(rows) == 0:
        return np.zeros((0, 4, 2))
    c = rows[:, D.POS][:, :2]
    L = np.maximum(rows[:, D.DIM.start], 0.5)[:, None] / 2
    W = np.maximum(rows[:, D.DIM.start + 1], 0.3)[:, None] / 2
    h, left = unit_axes(rows)
    return np.stack([c - L * h - W * left,
                     c + L * h - W * left,
                     c + L * h + W * left,
                     c - L * h + W * left], axis=1)


def heading_deg(rows: np.ndarray) -> np.ndarray:
    h, _ = unit_axes(rows)
    return np.degrees(np.arctan2(h[:, 1], h[:, 0]))
