"""First-arrival traveltimes by fast sweeping on the factored eikonal equation."""
import numpy as np
from numba import njit, prange
from scipy.ndimage import zoom

SPACING = 0.008  # km


def load_velocity(path="data/otway2.csv"):
    """Otway section as (depth, distance), km/s."""
    return np.loadtxt(path, delimiter=",").T


@njit(cache=True)
def _update(t0, sx, sz, tau, s, i, j, h):
    """Upwind solution for tau at one node, where the traveltime is t0 * tau."""
    nz, nx = tau.shape
    here = t0[i, j]
    west = t0[i, j - 1] * tau[i, j - 1] if j > 0 else np.inf
    east = t0[i, j + 1] * tau[i, j + 1] if j < nx - 1 else np.inf
    up = t0[i - 1, j] * tau[i - 1, j] if i > 0 else np.inf
    down = t0[i + 1, j] * tau[i + 1, j] if i < nz - 1 else np.inf
    # each derivative of t0 * tau is a * tau + b
    if west < east:
        x_sign, ax, bx = 1, sx[i, j] + here / h, -here * tau[i, j - 1] / h
    else:
        x_sign, ax, bx = -1, sx[i, j] - here / h, here * tau[i, j + 1] / h if j < nx - 1 else 0.0
    if up < down:
        z_sign, az, bz = 1, sz[i, j] + here / h, -here * tau[i - 1, j] / h
    else:
        z_sign, az, bz = -1, sz[i, j] - here / h, here * tau[i + 1, j] / h if i < nz - 1 else 0.0
    use_x, use_z = min(west, east) < np.inf, min(up, down) < np.inf
    if use_x and use_z:
        a, b, c = ax * ax + az * az, ax * bx + az * bz, bx * bx + bz * bz - s * s
        d = b * b - a * c
        if d >= 0:
            t = (-b + np.sqrt(d)) / a
            if x_sign * (ax * t + bx) >= 0 and z_sign * (az * t + bz) >= 0:
                return t
    best = np.inf
    if use_x and x_sign * ax > 0:
        best = (s - x_sign * bx) / (x_sign * ax)
    if use_z and z_sign * az > 0:
        best = min(best, (s - z_sign * bz) / (z_sign * az))
    return best


@njit(cache=True)
def _solve(slow, x0, z0, h, tol):
    nz, nx = slow.shape
    j0, i0 = min(int(x0 / h), nx - 2), min(int(z0 / h), nz - 2)
    fx, fz = x0 / h - j0, z0 / h - i0
    s0 = (1 - fz) * ((1 - fx) * slow[i0, j0] + fx * slow[i0, j0 + 1]) + fz * ((1 - fx) * slow[i0 + 1, j0] + fx * slow[i0 + 1, j0 + 1])
    t0, sx, sz = np.empty((nz, nx)), np.empty((nz, nx)), np.empty((nz, nx))
    tau = np.full((nz, nx), 1e6)
    for i in range(nz):
        for j in range(nx):
            dx, dz = j * h - x0, i * h - z0
            r = max(np.hypot(dx, dz), 1e-12)
            t0[i, j], sx[i, j], sz[i, j] = s0 * r, s0 * dx / r, s0 * dz / r
    fixed = np.zeros((nz, nx), np.bool_)
    fixed[i0:i0 + 2, j0:j0 + 2] = True
    tau[i0:i0 + 2, j0:j0 + 2] = 1.0
    for _ in range(100):
        change = 0.0
        for di in (1, -1):
            for dj in (1, -1):
                for i in (range(nz) if di > 0 else range(nz - 1, -1, -1)):
                    for j in (range(nx) if dj > 0 else range(nx - 1, -1, -1)):
                        if not fixed[i, j]:
                            t = _update(t0, sx, sz, tau, slow[i, j], i, j, h)
                            if t < tau[i, j]:
                                change = max(change, (tau[i, j] - t) * t0[i, j])
                                tau[i, j] = t
        if change < tol:
            break
    return t0 * tau


@njit(parallel=True, cache=True)
def _solve_many(slow, x, z, h, tol):
    out = np.empty((len(x), *slow.shape))
    for k in prange(len(x)):
        out[k] = _solve(slow, x[k], z[k], h, tol)
    return out


def traveltimes(velocity, x, z, spacing=SPACING, refine=2):
    """Traveltime (s) from each point (x, z) to every node of the velocity grid."""
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
    v = np.asarray(velocity, float)
    if refine > 1:
        v = zoom(v, [(n - 1) * refine + 1 for n in v.shape] / np.array(v.shape), order=1, grid_mode=False)
    t = _solve_many(1 / v, x, np.broadcast_to(z, x.shape).astype(float), spacing / refine, 1e-9)
    return t[:, ::refine, ::refine]


def sample(table, x, z, spacing=SPACING):
    """Bilinear lookup of a (..., depth, distance) table."""
    x, z = np.asarray(x) / spacing, np.asarray(z) / spacing
    j, i = np.clip(x.astype(int), 0, table.shape[-1] - 2), np.clip(z.astype(int), 0, table.shape[-2] - 2)
    fx, fz = x - j, z - i
    return ((1 - fz) * ((1 - fx) * table[..., i, j] + fx * table[..., i, j + 1])
            + fz * ((1 - fx) * table[..., i + 1, j] + fx * table[..., i + 1, j + 1]))
