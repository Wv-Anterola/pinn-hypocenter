"""Writes docs/networks.json, the answers of the trained networks for the web page, in meters from the earthquake."""
import json

import numpy as np

SOURCE = np.array([1.0, 0.7])


def meters(points):
    return np.round(1000 * (points - SOURCE), 1).tolist()


def main():
    noise, bias = np.load("results/noise.npz"), np.load("results/bias.npz")
    answers = {"0": meters(noise["pinn"])}
    for label in np.unique(bias["label"]):
        for paired in (False, True):
            key = ("0" if label == "true" else str(int(label.strip("%")))) + (" neighbors" if paired else "")
            answers.setdefault(key, meters(bias["pinn"][(bias["label"] == label) & (bias["paired"] == paired)]))
    with open("docs/networks.json", "w", encoding="utf-8") as f:
        json.dump(dict(answers=answers, paths=meters(noise["path"].transpose(1, 0, 2))), f, separators=(",", ":"))


if __name__ == "__main__":
    main()
