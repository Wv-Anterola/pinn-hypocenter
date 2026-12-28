"""Collect the runs over 100 random earthquakes into one table of errors, then summarize it.

    python compare.py    writes results/errors.csv (meters, one row per location), results/methods.csv,
                         results/regions.csv and results/causes.csv
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f

RUNS = Path("results/anywhere")
SECTIONS = ["smooth", "faulted", "Otway"]
LEVELS = (0.5, 0.68, 0.9, 0.95)


def load(name):
    path = RUNS / f"{name}.npz"
    return dict(np.load(path)) if path.exists() else {}


def errors():
    rows = []

    def add(section, method, data, found, source, seed=0, speed=0):
        for event, (dx, dz) in enumerate(1000 * (found - source)):
            rows.append((section, method, data, speed, seed, event, dx, dz))

    for section in SECTIONS:
        truth = load(f"picks {section}")
        source = truth["source"]
        for data in ("times", "differences"):
            add(section, "search", data, truth[data], source)
            add(section, "one network each", data, load(f"single {section}")[data], source)
        for path in sorted(RUNS.glob(f"shared {section} *.npz")):
            kind, seed, steps = re.fullmatch(rf"shared {section} (\w+) (\d) (\d+)", path.stem).groups()
            run, method = np.load(path), f"one network for all, {kind}" + ("" if steps == "4000" else ", long")
            add(section, method, "times", run["found"], source, int(seed))
            if "differences" in run:
                add(section, method, "differences", run["differences"], source, int(seed))
        for seed, found in enumerate(load(f"interpolated {section}")["found"]):
            add(section, "interpolation", "times", found, source, seed)
        for key, found in load(f"wrong {section}").items():
            method, scale, data = key.split()
            method = {"single": "one network each", "shared": "one network for all, both"}.get(method, method)
            add(section, method, data, found, source, speed=round(100 * float(scale) - 100))
    return pd.DataFrame(rows, columns=["section", "method", "data", "speed", "seed", "event", "dx", "dz"])


def interval(table, resamples=2000):
    """Median error with a 95% interval from resampling earthquakes, keeping all the trainings of an earthquake together."""
    r = table.assign(r=np.hypot(table.dx, table.dz)).pivot(index="event", columns="seed", values="r").to_numpy()
    draws = np.random.default_rng(0).integers(len(r), size=(resamples, len(r)))
    low, high = np.quantile(np.median(r[draws].reshape(resamples, -1), axis=1), (0.025, 0.975))
    return pd.Series(dict(trainings=r.shape[1], median=np.median(r), low=low, high=high, p90=np.quantile(r, 0.9), max=r.max(),
                          bias_x=table.dx.mean(), bias_z=table.dz.mean(), deeper=(table.dz > 0).mean()))


def levels(section):
    """For each kind of credible region, the probability it needs before it reaches each true source."""
    run, source = load(f"regions {section}"), load(f"picks {section}")["source"]
    again, off = run["again"], run["first"] - source
    k = len(again)
    spread = again - again.mean(0)
    cov = np.einsum("kei,kej->eij", spread, spread) / (k - 1)
    t2 = np.einsum("ei,eij,ej->e", off, np.linalg.inv(cov), off)
    retrained = f.cdf(t2 * (k - 2) / (2 * (k - 1)), 2, k - 2)  # Hotelling: a covariance from k runs is itself uncertain
    shared = [np.load(RUNS / f"shared {section} both {seed} 4000.npz")["level"] for seed in range(3)]
    return {"search": run["search"], "one network for all, both": np.concatenate(shared), "one network each, retrained": retrained,
            "one network each, weights fixed": run["frozen"]}


def regions():
    """How often each method's own credible region holds the true source."""
    return pd.DataFrame([dict(section=section, regions=name, **{f"{p:.0%}": (v < p).mean() for p in LEVELS})
                         for section in SECTIONS if load(f"regions {section}") for name, v in levels(section).items()])


def causes():
    """What changes when one network per earthquake starts at the source, is held there, or weighs the physics differently."""
    rows = []
    for section in SECTIONS:
        run = load(f"cause {section}")
        for data in ("times", "differences"):
            kinds = [key.removeprefix(f"{data} ").removesuffix(" misfit") for key in run if key.startswith(data) and key.endswith("misfit")]
            loss = {kind: run[f"{data} {kind} misfit"] + 0.1 * run[f"{data} {kind} physics"] for kind in kinds}
            for kind in kinds:
                miss = 1000 * np.linalg.norm(run[f"{data} {kind}"] - load(f"picks {section}")["source"], axis=1)
                rows.append(dict(section=section, data=data, network=kind, median=np.median(miss), p90=np.quantile(miss, 0.9),
                                 misfit=np.median(run[f"{data} {kind} misfit"]), physics=np.median(run[f"{data} {kind} physics"]),
                                 lower_loss_as_is=(loss["as is"] < loss[kind]).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = errors()
    table.to_csv("results/errors.csv", index=False, float_format="%.2f", lineterminator="\n")
    methods = table.groupby(["speed", "section", "data", "method"], sort=False)[["event", "seed", "dx", "dz"]].apply(interval).reset_index()
    methods.to_csv("results/methods.csv", index=False, float_format="%.3f", lineterminator="\n")
    print(methods.round(1).to_string(index=False))
    cover = regions()
    if len(cover):
        cover.to_csv("results/regions.csv", index=False, float_format="%.2f", lineterminator="\n")
        print(cover.round(2).to_string(index=False))
    cause = causes()
    if len(cause):
        cause.to_csv("results/causes.csv", index=False, float_format="%.4g", lineterminator="\n")
        print(cause.round(3).to_string(index=False))
