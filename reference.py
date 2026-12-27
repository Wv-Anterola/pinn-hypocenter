"""Exact answer to the location problem: tabulated traveltimes from every receiver, searched on a grid."""
import numpy as np

from eikonal import SPACING, sample, traveltimes

SOURCE = np.array([1.0, 0.7])  # km
SIGMA = 0.002  # s


def receivers(velocity, n=21):
    return np.linspace(0.1, (velocity.shape[1] - 1) * SPACING - 0.1, n)


class Locator:
    """Least-squares location and posterior for picks at fixed receivers."""

    def __init__(self, velocity, x, margin=0.05):
        self.table = traveltimes(velocity, x, 0.0)
        nz, nx = velocity.shape
        self.nodes = np.stack(np.meshgrid(np.arange(nx) * SPACING, np.arange(nz) * SPACING), -1).reshape(-1, 2)
        inside = ((self.nodes > margin) & (self.nodes < self.nodes.max(0) - margin)).all(1)
        self.nodes, self.coarse = self.nodes[inside], self.table.reshape(len(x), -1).T[inside]
        self.low, self.high = self.nodes.min(0), self.nodes.max(0)

    def misfit(self, predicted, picks, keep, paired):
        """Sum of squares; double differences use neighboring retained receivers."""
        d = predicted[:, keep] - picks[keep]
        return (np.diff(d, axis=1) ** 2).sum(1) if paired else (d ** 2).sum(1)

    def locate(self, picks, keep=slice(None), paired=False):
        best = self.nodes[np.argmin(self.misfit(self.coarse, picks, keep, paired))]
        for width in (SPACING, SPACING / 8):
            p = patch(best, width, 17, self.low, self.high)
            best = p[np.argmin(self.misfit(self.times(p), picks, keep, paired))]
        return best

    def times(self, points):
        return sample(self.table, points[:, 0], points[:, 1]).T


def patch(center, half, n, low=-np.inf, high=np.inf):
    a = np.linspace(-half, half, n)
    return np.clip(np.stack(np.meshgrid(center[0] + a, center[1] + a), -1).reshape(-1, 2), low, high)


def credible_level(misfit, misfit_at_truth, sigma):
    """Posterior mass more probable than the true source; below 0.9 means the 90% region contains it."""
    p = np.exp(-0.5 * (misfit - misfit.min()) / sigma ** 2)
    return p[misfit < misfit_at_truth].sum() / p.sum()


def spread(points, misfit, sigma):
    p = np.exp(-0.5 * (misfit - misfit.min()) / sigma ** 2)
    p /= p.sum()
    return np.sqrt(p @ (points - p @ points) ** 2)
