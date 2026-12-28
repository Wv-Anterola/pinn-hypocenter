"""The main comparison repeated in 200 random sections with 30 earthquakes each.

    python many.py picks 0 200       arrival times, the search and interpolation
    python many.py networks 0 200    one network per earthquake, and one network for all
    python many.py networks 0 200 1  the same again from other random starts
    python many.py longer 0 200      the same networks trained four times as long
    python many.py                   results/many.csv, the median error of each method in each section
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import shared
from anywhere import KINDS, earthquakes, fit, interpolator, median
from reference import Locator, receivers
from sections import X, Z

EVENTS = 30
OUT = Path("results/many")
DATA = ("times", "differences")
STARTS = 3


def section(number):
    """One to seven dipping, wavy layers, a fault in two sections of three and a lens in one of two."""
    g = np.random.default_rng(1000 + number)
    layers, fault, lens = g.integers(1, 8), g.random() < 2 / 3, g.random() < 1 / 2
    depth = Z - g.uniform(-0.25, 0.25) * (X - 1.2) - 0.04 * np.sin(g.uniform(2, 6) * X + g.uniform(0, 6))
    if fault:
        depth = depth - np.where(X > g.uniform(0.6, 1.8) + g.uniform(-0.6, 0.6) * Z, g.uniform(0.05, 0.3), 0.0) * g.choice([-1, 1])
    v = g.uniform(1.5, 2.2) + g.uniform(0.1, 0.8) * Z
    for top, step in zip(np.sort(g.uniform(0.1, 1.8, layers - 1)), g.uniform(-0.4, 0.9, layers - 1)):
        v = v + np.where(depth > top, step, 0.0)
    if lens:
        inside = ((X - g.uniform(0.4, 2.0)) / g.uniform(0.2, 0.5)) ** 2 + ((Z - g.uniform(0.4, 1.6)) / g.uniform(0.08, 0.2)) ** 2 < 1
        v = v + np.where(inside, g.choice([-0.6, 0.6, 1.0]), 0.0)
    return np.clip(v, 1.4, 5.0), dict(layers=int(layers), fault=bool(fault), lens=bool(lens))


def located(finder, picks, name):
    return {f"{name} {data}": np.array([finder.locate(o, paired=data == "differences") for o in picks]) for data in DATA}


def named(job, number, start):
    return OUT / (f"{job} {number}.npz" if start == 0 else f"{job} {number} start {start}.npz")


def exact_answers(number, start):
    v, _ = section(number)
    x = receivers(v)
    source, clean, picks = earthquakes(v, EVENTS, 2000 + number, 3000 + number)
    exact = Locator(v, x)
    return dict(source=source, picks=picks) | located(exact, picks, "search") | located(interpolator(exact, x, number), picks, "interpolation")


def networks(number, start):
    v, _ = section(number)
    x, picks = receivers(v), np.load(OUT / f"picks {number}.npz")["picks"]
    exact, out = Locator(v, x), {}
    for data in DATA:
        net = fit(v, x, picks, 1000 * number + EVENTS * start + np.arange(EVENTS), data == "differences")
        out[f"each {data}"] = net.source.cpu().numpy()
    for kind, (places, physics) in KINDS.items():
        out |= located(shared.SharedLocator(shared.train(exact, v, x, places, physics, seed=number + 1000 * start), x, exact), picks, f"all {kind}")
    return out


def longer(number, start):
    v, _ = section(number)
    x, picks = receivers(v), np.load(OUT / f"picks {number}.npz")["picks"]
    exact, out = Locator(v, x), {}
    for data in DATA:
        net = fit(v, x, picks, 1000 * number + EVENTS * start + np.arange(EVENTS), data == "differences", steps=12000)
        out[f"each {data}, longer"] = net.source.cpu().numpy()
    for kind, (places, physics) in KINDS.items():
        net = shared.train(exact, v, x, places, physics, seed=number + 1000 * start, steps=16000)
        out |= located(shared.SharedLocator(net, x, exact), picks, f"all {kind}, longer")
    return out


def table():
    """The median error of each method in each section, one row for every random start of the networks."""
    rows = []
    for path in sorted(OUT.glob("picks *.npz"), key=lambda p: int(p.stem.split()[1])):
        number, found = int(path.stem.split()[1]), dict(np.load(path))
        source, _ = found.pop("source"), found.pop("picks")
        for start in range(STARTS):
            for job in ("networks", "longer"):
                more = named(job, number, start)
                found |= dict(np.load(more)) if more.exists() else {}
            rows.append(dict(section=number, start=start) | section(number)[1] | {k: median(f, source) for k, f in found.items()})
            found = {}
    pd.DataFrame(rows).to_csv("results/many.csv", index=False)


def summary(rows, draws=10000):
    """Median over the sections with a 95% interval, the range, and how each method compares with the search in the same section."""
    d, spread = rows.groupby("section").mean(), rows.groupby("section").std().median()
    for name in d.columns[4:]:
        done = d[d[name].notna()]
        e, best = done[name].to_numpy(), done["search differences" if "differences" in name else "search times"].to_numpy()
        pick = np.random.default_rng(0).integers(len(done), size=(draws, len(done)))
        low, high = np.quantile(np.median(e[pick], 1), [0.025, 0.975])
        extra = np.quantile(np.median((e - best)[pick], 1), [0.025, 0.975])
        print(f"{name:36} {np.median(e):6.1f} ({low:.1f} to {high:.1f})  range {e.min():.1f} to {e.max():.1f}  "
              f"above the search by {np.median(e - best):.1f} ({extra[0]:.1f} to {extra[1]:.1f}), in {(e > best).sum()} of {len(done)}, "
              f"within 1 m in {(e - best < 1).sum()}, more than 10 m in {(e - best > 10).sum()}  "
              f"fault {np.median(e[done.fault == 1]):.1f}, none {np.median(e[done.fault == 0]):.1f}  lens {np.median(e[done.lens == 1]):.1f}, "
              f"none {np.median(e[done.lens == 0]):.1f}  layers r {done.layers.corr(done[name], method='spearman'):+.2f}  between starts {spread[name]:.1f}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        table()
        summary(pd.read_csv("results/many.csv"))
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        job, first, last, start = sys.argv[1], *map(int, (sys.argv[2:] + ["0"])[:3])
        for number in range(first, last):
            path = named(job, number, start)
            if not path.exists():
                began = time.time()
                np.savez_compressed(path, **{"picks": exact_answers, "networks": networks, "longer": longer}[job](number, start))
                print(job, number, round(time.time() - began), "s", flush=True)
