"""Locate 100 random earthquakes in each section, with one network per earthquake, one for all of them, and the search.

    python anywhere.py picks smooth               arrival times, from a finer grid than the search uses
    python anywhere.py single smooth              one network per earthquake
    python anywhere.py cause smooth               whether the training or the loss puts the source in the wrong place
    python anywhere.py shared smooth physics 0    one network for all, one random start
    python anywhere.py interpolated smooth        ordinary interpolation instead of a network
    python anywhere.py wrong smooth               everything again with speeds 5% too low and too high
    python anywhere.py regions smooth             two ways to get an uncertainty from one network per earthquake
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import RBFInterpolator

import pinn
import shared
from eikonal import SPACING, traveltimes
from reference import SIGMA, Locator, credible_level, patch, receivers
from sections import sections

EVENTS = 100
PLACES = 300
OUT = Path("results/anywhere")
REPEATS = 10
KINDS = {"physics": (0, True), "times": (PLACES, False), "both": (PLACES, True)}


def earthquakes(v, n, place, noise):
    """True positions, noise-free times and picks; `place` and `noise` are random seeds."""
    x, size = receivers(v), np.array(v.shape[::-1]) * SPACING
    source = np.random.default_rng(place).uniform(0.1, size - 0.1, (n, 2))
    clean = []
    for part in np.array_split(source, n // 10):
        fine = traveltimes(v, part[:, 0], part[:, 1], refine=4)
        clean += [np.interp(x, np.arange(v.shape[1]) * SPACING, t[0]) for t in fine]
    clean = np.array(clean)
    return source, clean, clean + SIGMA * np.random.default_rng(noise).standard_normal(clean.shape)


def picks(name):
    """The 100 earthquakes and where the search puts them."""
    v = sections()[name]
    x = receivers(v)
    source, clean, observed = earthquakes(v, EVENTS, 11, 12)
    exact = Locator(v, x)
    found = {kind: np.array([exact.locate(o, paired=kind == "differences") for o in observed]) for kind in ("times", "differences")}
    np.savez_compressed(OUT / f"picks {name}.npz", source=source, clean=clean, picks=observed, solver_difference=exact.times(source) - clean, **found)
    print(name, {k: median(f, source) for k, f in found.items()}, "m", flush=True)


def problem(name):
    d, v = np.load(OUT / f"picks {name}.npz"), sections()[name]
    return v, receivers(v), d["source"], d["picks"]


def fit(v, x, observed, seeds, paired=False, start=None, weight=0.1, rate=3e-2, near=0, steps=3000):
    """One network per row of picks, starting from the middle of the section unless told otherwise."""
    n = len(observed)
    start = np.array(v.shape[::-1]) * SPACING / 2 if start is None else start
    return pinn.train(v[None], np.zeros(n, int), x, observed, np.ones(observed.shape, bool), np.full(n, paired), seeds, start,
                      np.full(n, weight), steps=steps, source_rate=rate, near=near)[0]


def median(found, source):
    return round(1000 * np.median(np.hypot(*(found - source).T)), 1)


def single(name):
    """Train with arrival times, with differences, and with the source held at its true place and no data that matter."""
    v, x, source, observed = problem(name)
    center, path = np.array(v.shape[::-1]) * SPACING / 2, OUT / f"single {name}.npz"
    out = dict(np.load(path)) if path.exists() else {}
    surface = torch.tensor(np.stack([x, 0 * x], -1), dtype=torch.float32, device=pinn.DEVICE).expand(EVENTS, -1, -1)
    for kind, start, weight, rate in (("times", center, 0.1, 3e-2), ("differences", center, 0.1, 3e-2), ("held", source, 1e6, 0.0)):
        if kind in out:
            continue
        net = fit(v, x, observed, np.arange(EVENTS), kind == "differences", start, weight, rate)
        out |= {kind: net.source.cpu().numpy(), f"{kind} predicted": net.times(surface).cpu().numpy()}
        print(name, kind, median(out[kind], source), "m", flush=True)
        np.savez_compressed(path, **out)


def losses(net, v, x, observed, paired):
    """Data misfit (s^2) and physics residual of each trained network, the residual over every grid node instead of a random draw."""
    z, along = np.indices(v.shape) * SPACING
    nodes = torch.tensor(np.stack([along.ravel(), z.ravel()], -1), dtype=torch.float32, device=pinn.DEVICE)
    slowness2, total = torch.tensor(v.ravel(), dtype=torch.float32, device=pinn.DEVICE) ** -2, 0
    with torch.no_grad():
        for part in torch.arange(len(nodes), device=pinn.DEVICE).chunk(20):
            tau, tx, tz = net.times(nodes[part].expand(len(observed), -1, -1), slopes=True)
            total = total + ((tx ** 2 + tz ** 2 - slowness2[part]) ** 2 + 0.1 * torch.relu(-tau) ** 2).sum(1)
        surface = torch.tensor(np.stack([x, 0 * x], -1), dtype=torch.float32, device=pinn.DEVICE).expand(len(observed), -1, -1)
        miss = net.times(surface).cpu().numpy() - observed
    return ((np.diff(miss, axis=1) if paired else miss) ** 2).mean(1), (total / len(nodes)).cpu().numpy()


def cause(name):
    """Is it the training or the loss? Start at the true source, hold it there, change the weight on the physics, and train for longer."""
    v, x, source, observed = problem(name)
    center, path = np.array(v.shape[::-1]) * SPACING / 2, OUT / f"cause {name}.npz"
    out = dict(np.load(path)) if path.exists() else {}
    for paired, data in ((False, "times"), (True, "differences")):
        for kind, start, weight, rate, near, steps in (("as is", center, 0.1, 3e-2, 0, 3000), ("started at the source", source, 0.1, 3e-2, 0, 3000),
                                                ("held at the source", source, 0.1, 0.0, 0, 3000), ("weight 1", center, 1.0, 3e-2, 0, 3000),
                                                ("weight 0.01", center, 0.01, 3e-2, 0, 3000), ("points near the source", center, 0.1, 3e-2, 0.5, 3000),
                                                ("four times the steps", center, 0.1, 3e-2, 0, 12000), ("sixteen times the steps", center, 0.1, 3e-2, 0, 48000)):
            if f"{data} {kind}" in out:
                continue
            net = fit(v, x, observed, np.arange(EVENTS), paired, start, weight, rate, near, steps)
            misfit, physics = losses(net, v, x, observed, paired)
            out |= {f"{data} {kind}": net.source.cpu().numpy(), f"{data} {kind} misfit": misfit, f"{data} {kind} physics": physics}
            print(name, data, kind, median(out[f"{data} {kind}"], source), "m, median misfit", np.median(misfit), "physics", np.median(physics), flush=True)
            np.savez_compressed(path, **out)


def levels(finder, found, source, observed):
    """For each earthquake, the probability a finder's own region needs before it reaches the true source."""
    out = []
    for f, s, o in zip(found, source, observed):
        q = ((finder.times(patch(f, 0.04, 81, finder.low, finder.high)) - o) ** 2).sum(1)
        out.append(credible_level(q, ((finder.times(s[None]) - o) ** 2).sum(), SIGMA))
    return np.array(out)


def frozen_levels(net, x, source, observed):
    """The same for networks whose weights stay fixed while the source moves."""
    surface = torch.tensor(np.stack([x, 0 * x], -1), dtype=torch.float32, device=pinn.DEVICE).expand(len(source), -1, -1)
    misfit = lambda p: ((net.times(surface, torch.tensor(p, dtype=torch.float32, device=pinn.DEVICE)).cpu().numpy() - observed) ** 2).sum(1)
    found = net.source.cpu().numpy()
    points = np.stack([patch(f, 0.03, 61) for f in found], 1)
    q, sigma = np.stack([misfit(p) for p in points], 1), np.maximum(SIGMA, np.sqrt(misfit(found) / len(x)))
    return np.array([credible_level(a, b, s) for a, b, s in zip(q, misfit(source), sigma)])


def regions(name):
    """Train again with new starting weights and freshly disturbed picks, and use the scatter as the uncertainty."""
    v, x, source, observed = problem(name)
    exact, found = Locator(v, x), np.load(OUT / f"picks {name}.npz")["times"]
    net = fit(v, x, observed, np.arange(EVENTS))
    out = dict(first=net.source.cpu().numpy(), frozen=frozen_levels(net, x, source, observed), search=levels(exact, found, source, observed), again=[])
    rng = np.random.default_rng(13)
    for k in range(1, REPEATS + 1):
        again = fit(v, x, observed + SIGMA * rng.standard_normal(observed.shape), np.arange(EVENTS) + k * EVENTS)
        out["again"].append(again.source.cpu().numpy())
        print(name, "repeat", k, median(out["again"][-1], source), "m", flush=True)
        np.savez_compressed(OUT / f"regions {name}.npz", **out)


def wrong(name):
    """Speeds 5% too low or too high, for the search, one network per earthquake and one network for all."""
    v, x, source, observed = problem(name)
    path = OUT / f"wrong {name}.npz"
    out = dict(np.load(path)) if path.exists() else {}
    for scale in (0.95, 1.05):
        if f"single {scale} differences" in out:
            continue
        exact = Locator(v * scale, x)
        shared_finder = shared.SharedLocator(shared.train(exact, v * scale, x, PLACES, True), x, exact)
        for paired, kind in ((False, "times"), (True, "differences")):
            out[f"search {scale} {kind}"] = np.array([exact.locate(o, paired=paired) for o in observed])
            out[f"shared {scale} {kind}"] = np.array([shared_finder.locate(o, paired=paired) for o in observed])
            out[f"single {scale} {kind}"] = fit(v * scale, x, observed, np.arange(EVENTS), paired).source.cpu().numpy()
            print(name, scale, kind, {k.split()[0]: median(f, source) for k, f in out.items() if k.endswith(f"{scale} {kind}")}, flush=True)
        np.savez_compressed(path, **out)


def one_for_all(name, kind, seed, steps):
    v, x, source, observed = problem(name)
    exact = Locator(v, x)
    places, physics = KINDS[kind]
    start = time.time()
    net = shared.train(exact, v, x, places, physics, seed, steps)
    seconds = time.time() - start
    finder = shared.SharedLocator(net, x, exact)
    found = np.array([finder.locate(o) for o in observed])
    late = finder.coarse - exact.coarse
    np.savez_compressed(OUT / f"shared {name} {kind} {seed} {steps}.npz", found=found, seconds=seconds,
                        differences=[finder.locate(o, paired=True) for o in observed], level=levels(finder, found, source, observed),
                        late=late[np.random.default_rng(0).permutation(len(late))[:5000]], late_mean=np.abs(late).mean(), late_max=np.abs(late).max())
    print(name, kind, seed, steps, "median", median(found, source), "m,", round(seconds), "s", flush=True)


def interpolator(exact, x, seed):
    """The search with arrival times interpolated between the same 300 places, through the mean slowness."""
    chosen = np.random.default_rng(seed).permutation(len(exact.nodes))[:PLACES]
    r = np.hypot(exact.nodes[:, :1] - x, exact.nodes[:, 1:])
    slowness = RBFInterpolator(exact.nodes[chosen], (exact.coarse / r)[chosen])
    finder = Locator.__new__(Locator)
    finder.nodes, finder.low, finder.high = exact.nodes, exact.low, exact.high
    finder.times = lambda p: slowness(p) * np.hypot(p[:, :1] - x, p[:, 1:])
    finder.coarse = finder.times(exact.nodes)
    return finder


def interpolated(name):
    v, x, _, observed = problem(name)
    exact = Locator(v, x)
    finders = [interpolator(exact, x, seed) for seed in range(3)]
    np.savez_compressed(OUT / f"interpolated {name}.npz", found=[[f.locate(o) for o in observed] for f in finders])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    job, *rest = sys.argv[1:]
    if job == "shared":
        one_for_all(rest[0], rest[1], int(rest[2]), int(rest[3]) if len(rest) > 3 else 4000)
    else:
        {"picks": picks, "single": single, "cause": cause, "interpolated": interpolated, "wrong": wrong, "regions": regions}[job](*rest)
