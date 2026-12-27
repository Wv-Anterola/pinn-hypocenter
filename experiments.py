"""Train the networks for every experiment and save estimates next to the exact answer.

    python experiments.py noise start          run some of the experiments
    python experiments.py                      run all of them
"""
import sys
import time

import numpy as np
import torch

import pinn
from eikonal import SPACING, load_velocity, sample
from reference import SIGMA, SOURCE, Locator, credible_level, patch, receivers, spread

V = load_velocity()
X = receivers(V)
MODELS = {"true": V, "constant": np.full_like(V, V[0].mean()), **{f"{b:+d}%": V * (1 + b / 100) for b in (-5, -2, 2, 5)}}
NAMES = list(MODELS)
TRUTH = sample(Locator(V, X).table, *SOURCE)


def case(label, noise, start=None, keep=None, paired=False, model="true", weight=0.1):
    """One network: which noise draw, initial weights, receivers, loss, velocity model and weight on the physics."""
    mask = np.zeros(len(X), bool)
    mask[np.arange(len(X)) if keep is None else keep] = True
    return dict(label=label, noise=noise, start=noise if start is None else start, keep=mask, paired=paired, model=model, weight=weight)


def subset(n, k):
    return np.sort(np.random.default_rng([n, k]).choice(len(X), n, replace=False))


NEAR = np.flatnonzero(np.abs(X - SOURCE[0]) < 0.4)
FAR = np.setdiff1d(np.arange(len(X)), NEAR)
CASES = {
    "noise": [case("all", k) for k in range(100)],
    "start": [case("same noise", 0, start=k) for k in range(50)] + [case("same start", k, start=0) for k in range(50)],
    "density": [case(n, k, keep=subset(n, k)) for n in (2, 4, 8, 13, 17) for k in range(30)],
    "offset": [case(name, k, keep=ix) for name, ix in (("near", NEAR), ("far", FAR)) for k in range(30)],
    "bias": [case(m, k, model=m, paired=p) for m in ("-5%", "-2%", "true", "+2%", "+5%") for p in (False, True) for k in range(20)],
    "aperture": [case(m, k, keep=np.arange(5), model=m) for m in ("true", "constant") for k in range(20)],
    "weight": [case(w, k, paired=p, weight=w) for p in (False, True) for w in (0.01, 1.0, 10.0) for k in range(20)],
    "long": [case("15000 steps", k, paired=p) for p in (False, True) for k in range(20)],
    "wide": [case("64 units", k, paired=p) for p in (False, True) for k in range(20)],
}
CHANGES = {"long": dict(steps=15000), "wide": dict(width=64)}


def picks(noise):
    return TRUTH + SIGMA * np.random.default_rng(1000 + noise).standard_normal(len(X))


def frozen_posterior(net, observed, half=0.03, n=61):
    """Posterior from moving the source under fixed network weights, for members that saw every receiver."""
    center = net.source.cpu().numpy()
    surface = torch.tensor(np.stack([X, np.zeros_like(X)], -1), dtype=torch.float32, device=net.source.device)
    surface = surface.expand(len(center), -1, -1)
    points = np.stack([patch(c, half, n) for c in center])
    predict = lambda p: net.times(surface, torch.tensor(p, dtype=torch.float32, device=surface.device)).cpu().numpy()
    q = np.stack([((predict(points[:, k]) - observed) ** 2).sum(1) for k in range(points.shape[1])], 1)
    truth = ((predict(np.tile(SOURCE, (len(center), 1))) - observed) ** 2).sum(1)
    rms = np.sqrt(((predict(center) - observed) ** 2).mean(1))
    sigma = np.maximum(SIGMA, rms)
    level = [credible_level(a, b, s) for a, b, s in zip(q, truth, sigma)]
    width = [spread(p, a, s) for p, a, s in zip(points, q, sigma)]
    e = 0.004
    slope = np.stack([(predict(center + [e, 0]) - predict(center - [e, 0])) / (2 * e),
                      (predict(center + [0, e]) - predict(center - [0, e])) / (2 * e)], -1)
    return dict(frozen_level=np.array(level), frozen_spread=np.array(width), rms=rms, frozen_slope=slope)


def run(name, batch=100):
    cases, out, t = CASES[name], [], time.time()
    observed = np.array([picks(c["noise"]) for c in cases])
    keep = np.array([c["keep"] for c in cases])
    paired = np.array([c["paired"] for c in cases])
    exact = {m: Locator(MODELS[m], X) for m in {c["model"] for c in cases}}
    solved = np.array([exact[c["model"]].locate(o, c["keep"], c["paired"]) for c, o in zip(cases, observed)])
    center = ((V.shape[1] - 1) * SPACING / 2, (V.shape[0] - 1) * SPACING / 2)
    for a in range(0, len(cases), batch):
        part = slice(a, a + batch)
        net, path = pinn.train(np.stack(list(MODELS.values())), [NAMES.index(c["model"]) for c in cases[part]], X,
                               observed[part], keep[part], paired[part], [c["start"] for c in cases[part]], center,
                               [c["weight"] for c in cases[part]], **CHANGES.get(name, {}))
        fit = dict(pinn=net.source.cpu().numpy(), path=path[::50, :5].numpy() if a == 0 else None)
        if name in ("noise", "start"):
            fit |= frozen_posterior(net, observed[part])
        if name == "noise" and a == 0:
            save_fields(net)
        out.append(fit)
        print(name, min(a + batch, len(cases)), "of", len(cases), round(time.time() - t), "s", flush=True)
    result = {k: np.concatenate([o[k] for o in out]) for k in out[0] if k != "path"}
    if name in ("noise", "start"):
        loc = exact["true"]
        near = [patch(s, 0.012, 97) for s in solved]
        q = [((loc.times(p) - o) ** 2).sum(1) for p, o in zip(near, observed)]
        result["exact_level"] = np.array([credible_level(a, ((TRUTH - o) ** 2).sum(), SIGMA) for a, o in zip(q, observed)])
        result["exact_spread"] = np.array([spread(p, a, SIGMA) for p, a in zip(near, q)])
        e = 0.004
        result["exact_slope"] = np.stack([(loc.times(SOURCE[None] + d) - loc.times(SOURCE[None] - d))[0] / (2 * e) for d in e * np.eye(2)], -1)
    np.savez_compressed(f"results/{name}.npz", exact=solved, path=out[0]["path"], label=[str(c["label"]) for c in cases],
                        paired=paired, noise=[c["noise"] for c in cases], start=[c["start"] for c in cases], **result)


def save_fields(net):
    """Traveltime error and eikonal residual over the section for the first network."""
    nz, nx = V.shape
    points = np.stack(np.meshgrid(np.arange(nx), np.arange(nz)), -1).reshape(-1, 2) * SPACING
    grid = torch.tensor(points, dtype=torch.float32, device=net.source.device).expand(len(net.source), -1, -1)
    tau, tx, tz = (a[0].reshape(nz, nx).cpu().numpy() for a in net.times(grid, slopes=True))
    from eikonal import traveltimes
    np.savez_compressed("results/field.npz", error=tau - traveltimes(V, *SOURCE)[0], speed=1 / np.hypot(tx, tz))


if __name__ == "__main__":
    for name in sys.argv[1:] or CASES:
        run(name)
