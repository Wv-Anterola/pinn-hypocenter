import numpy as np
import pytest

from eikonal import SPACING, sample, traveltimes

Z, X = np.meshgrid(np.arange(120) * SPACING, np.arange(150) * SPACING, indexing="ij")


def test_constant_velocity_is_exact():
    t = traveltimes(np.full(X.shape, 2.5), 0.501, 0.303)[0]
    assert np.abs(t - np.hypot(X - 0.501, Z - 0.303) / 2.5).max() < 1e-9


@pytest.mark.parametrize("x0, z0", [(0.5, 0.0), (0.503, 0.4)])
def test_linear_gradient_matches_closed_form(x0, z0):
    g, v = 1.2, 1.7 + 1.2 * Z
    exact = np.arccosh(1 + g ** 2 * ((X - x0) ** 2 + (Z - z0) ** 2) / (2 * v * (1.7 + g * z0))) / g
    assert np.abs(traveltimes(v, x0, z0)[0] - exact).max() < 5e-4


def test_error_falls_with_refinement():
    g, v = 1.2, 1.7 + 1.2 * Z
    exact = np.arccosh(1 + g ** 2 * ((X - 0.5) ** 2 + Z ** 2) / (2 * v * 1.7)) / g
    e = [np.abs(traveltimes(v, 0.5, 0.0, refine=k)[0] - exact).max() for k in (1, 2, 4)]
    assert e[0] > e[1] > e[2]


def test_reciprocity():
    v = 2 + 0.5 * np.sin(6 * X) + Z
    a, b = (0.2, 0.0), (0.9, 0.6)
    there, back = sample(traveltimes(v, *a)[0], *b), sample(traveltimes(v, *b)[0], *a)
    assert abs(there - back) < 5e-4
