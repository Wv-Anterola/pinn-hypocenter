"""Tables behind the paper: location errors in meters, and how often credible regions hold the source."""
from pathlib import Path

import numpy as np
import pandas as pd

from reference import SOURCE

METHODS = {"network": "pinn", "exact": "exact"}


def load(name):
    return dict(np.load(f"results/{name}.npz", allow_pickle=True))


def errors(d, method):
    return 1000 * (d[METHODS[method]] - SOURCE)


def locations(name):
    d, rows = load(name), []
    for label, paired in dict.fromkeys(zip(d["label"], d["paired"])):
        here = (d["label"] == label) & (d["paired"] == paired)
        for method in METHODS:
            e = errors(d, method)[here]
            r = np.hypot(*e.T)
            rows.append(dict(experiment=name, case=label, data="differences" if paired else "arrival times", method=method, runs=len(r),
                             median=np.median(r), mean=r.mean(), p90=np.quantile(r, 0.9), max=r.max(),
                             bias_x=e[:, 0].mean(), bias_z=e[:, 1].mean(), sd_x=e[:, 0].std(ddof=1), sd_z=e[:, 1].std(ddof=1)))
    return rows


def retrained_levels():
    """Gaussian regions whose covariance comes from retraining, checked on noise draws not used to build them."""
    d, test = load("start"), errors(load("noise"), "network")[50:]
    e = errors(d, "network")
    inverse = np.linalg.inv(sum(np.cov(e[d["label"] == k].T) for k in ("same noise", "same start")))
    return 1 - np.exp(-0.5 * np.einsum("ij,jk,ik->i", test, inverse, test))


def coverage():
    d = load("noise")
    levels = {"exact": d["exact_level"], "network, weights fixed": d["frozen_level"], "network, retrained": retrained_levels()}
    return [dict(regions=k, **{f"{p:.0%}": (v < p).mean() for p in (0.5, 0.68, 0.9, 0.95)}) for k, v in levels.items()]


if __name__ == "__main__":
    names = [n for n in ("noise", "start", "density", "offset", "bias", "aperture", "weight", "wide", "long") if Path(f"results/{n}.npz").exists()]
    table = pd.DataFrame([row for n in names for row in locations(n)])
    table.to_csv("results/summary.csv", index=False, float_format="%.2f", lineterminator="\n")
    cover = pd.DataFrame(coverage())
    cover.to_csv("results/coverage.csv", index=False, float_format="%.2f", lineterminator="\n")
    print(table[["experiment", "case", "data", "method", "median", "mean", "p90", "bias_x", "bias_z"]].round(1).to_string(index=False))
    print(cover.round(2).to_string(index=False))
