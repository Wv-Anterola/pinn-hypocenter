"""The three velocity sections, all on the Otway grid: rows are depth, columns distance, km/s."""
from pathlib import Path

import numpy as np

from eikonal import SPACING, load_velocity

SHAPE = (246, 305)
X, Z = np.meshgrid(np.arange(SHAPE[1]) * SPACING, np.arange(SHAPE[0]) * SPACING)


def smooth():
    """Velocity that grows steadily with depth and changes gently along the section."""
    return 1.7 + 1.2 * Z + 0.15 * np.sin(2 * np.pi * X / 2.4)


def faulted():
    """Dipping layers cut by a fault, one of them slow, with a fast lens below."""
    drop = np.where(X > 1.45 - 0.45 * Z, 0.16, 0.0)
    depth = Z - drop - 0.12 * X - 0.03 * np.sin(5 * X)
    v = np.array([1.7, 2.3, 2.0, 2.8, 3.3, 3.9])[np.digitize(depth, [0.18, 0.45, 0.62, 0.95, 1.4])] + 0.15 * Z
    lens = ((X - 0.75) / 0.42) ** 2 + ((Z - 1.18) / 0.13) ** 2 < 1
    return np.where(lens, 4.3, v)


def sections():
    out = {"smooth": smooth(), "faulted": faulted()}
    if Path("data/otway2.csv").exists():
        out["Otway"] = load_velocity()
    return out
