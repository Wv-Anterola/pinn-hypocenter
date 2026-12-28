"""Draw the paper's figures from results/."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare import RUNS, SECTIONS, load
from eikonal import SPACING
from reference import receivers
from sections import sections

BLUE, ORANGE, GREEN, VIOLET, INK, GRAY = "#257de0", "#f47230", "#00966e", "#8a5cd0", "#191919", "#666666"
NAMES = {"smooth": "Smooth", "faulted": "Faulted layers", "Otway": "Otway"}
METHODS = {"search": (BLUE, "-", "direct search"), "one network for all, both": (GREEN, "-", "one for all, physics and examples"),
           "one network for all, physics": (VIOLET, "--", "one for all, physics only"), "one network each": (ORANGE, "-", "one network per earthquake")}
plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9, "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "axes.linewidth": 0.7, "xtick.color": GRAY, "ytick.color": GRAY, "text.color": INK,
                     "axes.labelcolor": INK, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})


def panels(**options):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True, gridspec_kw=dict(wspace=0.08), **options)
    for ax, letter, name in zip(axes, "abc", SECTIONS):
        ax.set_title(f"({letter}) {NAMES[name]}", loc="left", fontsize=9)
    return fig, axes


def places():
    fig, axes = panels()
    for ax, name in zip(axes, SECTIONS):
        v = sections()[name]
        image = ax.imshow(v, extent=(0, (v.shape[1] - 1) * SPACING, (v.shape[0] - 1) * SPACING, 0), cmap="Blues", vmin=1.6, vmax=4.5, rasterized=True)
        ax.plot(receivers(v), np.zeros(21), "v", color=INK, ms=3.5, clip_on=False)
        ax.plot(*load(f"picks {name}")["source"].T, "o", color=ORANGE, ms=2.6, mec="white", mew=0.3)
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=9, pad=8)
        ax.set_xlabel("distance (km)")
    axes[0].set_ylabel("depth (km)")
    fig.colorbar(image, ax=axes, fraction=0.014, pad=0.015).set_label("speed (km/s)", fontsize=8)
    fig.savefig("paper/sections.pdf", dpi=300)


def accuracy(table):
    fig, axes = panels()
    for ax, name in zip(axes, SECTIONS):
        for method, (color, style, label) in METHODS.items():
            rows = table[(table.section == name) & (table.method == method) & (table.data == "times") & (table.speed == 0)]
            r = np.sort(np.hypot(rows.dx, rows.dz))
            ax.plot(r, np.arange(1, len(r) + 1) / len(r), color=color, ls=style, lw=1.8, label=label)
        ax.set(xscale="log", xlim=(0.4, 1000), ylim=(0, 1), xticks=[1, 10, 100], xticklabels=["1", "10", "100"], xlabel="location error (m)")
        ax.grid(axis="y", color="#dddddd", lw=0.5)
    axes[0].set_ylabel("share of earthquakes")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=7.8, handlelength=2, columnspacing=1.4)
    fig.savefig("paper/accuracy.pdf")
    fig.savefig("paper/accuracy.png", dpi=200)


def lateness():
    """Mean absolute error of the predicted arrivals against horizontal distance from source to receiver."""
    edges = np.arange(0, 2.21, 0.2)
    fig, axes = panels()
    for ax, name in zip(axes, SECTIONS):
        x, picks = receivers(sections()[name]), load(f"picks {name}")
        nodes = np.stack(np.meshgrid(np.arange(305) * SPACING, np.arange(246) * SPACING), -1).reshape(-1, 2)
        inside = ((nodes > 0.05) & (nodes < nodes.max(0) - 0.05)).all(1)
        shown = nodes[inside][np.random.default_rng(0).permutation(inside.sum())[:5000]]
        curves = {"one network each": (picks["source"], load(f"single {name}")["held predicted"] - picks["clean"])}
        for kind in ("physics", "both"):
            curves[f"one network for all, {kind}"] = (shown, np.mean([np.load(RUNS / f"shared {name} {kind} {s} 4000.npz")["late"] for s in range(3)], 0))
        for method, (source, late) in curves.items():
            color, style, label = METHODS[method]
            bin_of = np.digitize(np.abs(x - source[:, :1]), edges) - 1
            mean = [1000 * np.abs(late[bin_of == k]).mean() for k in range(len(edges) - 1)]
            ax.plot((edges[1:] + edges[:-1]) / 2, mean, color=color, ls=style, lw=1.8, label=label)
        ax.set(xlabel="distance to receiver (km)", xlim=(0, 2.2), yscale="log", ylim=(0.01, 100), yticks=[0.01, 0.1, 1, 10, 100], yticklabels=["0.01", "0.1", "1", "10", "100"])
    axes[0].set_ylabel("mean error of arrival (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8, handlelength=2)
    fig.savefig("paper/lateness.pdf")


def wrong_speed(table):
    fig, axes = panels()
    rows = table[table.speed != 0]
    for ax, name in zip(axes, SECTIONS):
        for offset, method in ((-0.24, "search"), (0, "one network for all, both"), (0.24, "one network each")):
            color, _, label = METHODS[method]
            for k, (data, speed) in enumerate([("times", -5), ("times", 5), ("differences", -5), ("differences", 5)]):
                here = rows[(rows.section == name) & (rows.method == method) & (rows.data == data) & (rows.speed == speed)]
                if len(here):
                    low, mid, high = np.quantile(np.hypot(here.dx, here.dz), (0.1, 0.5, 0.9))
                    ax.plot([k + offset] * 2, [low, high], color=color, lw=1.4)
                    ax.plot(k + offset, mid, "o", color=color, ms=5.5, mec="white", mew=0.7, label=label.replace(", physics and examples", "") if k == 0 else None)
        ax.set(yscale="log", ylim=(1, 1000), yticks=[1, 10, 100, 1000], yticklabels=["1", "10", "100", "1,000"], xlim=(-0.6, 3.6), xticks=range(4))
        ax.set_xticklabels(["\u22125%", "+5%"] * 2)
        ax.axvline(1.5, color="#dddddd", lw=0.7)
        ax.text(0.5, 0.02, "arrival times", ha="center", va="bottom", fontsize=7.5, color=GRAY, transform=ax.get_xaxis_transform())
        ax.text(2.5, 0.02, "differences", ha="center", va="bottom", fontsize=7.5, color=GRAY, transform=ax.get_xaxis_transform())
    axes[0].set_ylabel("location error (m)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8, handletextpad=0.2)
    fig.savefig("paper/speed.pdf")


def coverage(levels):
    looks = {"search": METHODS["search"], "one network for all, both": METHODS["one network for all, both"],
             "one network each, retrained": (ORANGE, "--", "one per earthquake, retrained"), "one network each, weights fixed": (ORANGE, "-", "one per earthquake, weights fixed")}
    p = np.linspace(0, 1, 101)
    fig, axes = panels()
    for ax, name in zip(axes, SECTIONS):
        ax.plot(p, p, color=GRAY, lw=0.7, ls=":")
        for region, level in levels(name).items():
            color, style, label = looks[region]
            ax.plot(p, [(level < q).mean() for q in p], color=color, ls=style, lw=1.8, label=label)
        ax.set(xlabel="stated probability", xlim=(0, 1), ylim=(0, 1), xticks=[0.1, 0.5, 0.9], aspect="equal")
    axes[0].set_ylabel("share holding the source")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=7.8, handlelength=2, columnspacing=1.4)
    fig.savefig("paper/coverage.pdf")


def random_sections():
    """Each dot is the median error of one method in one random section, averaged over the random starts."""
    t = pd.read_csv("results/many.csv").groupby("section").mean().reset_index()
    rows = {"search": "direct search", "all both": "one for all, physics and examples", "all times": "one for all, examples only",
            "interpolation": "interpolation of the examples", "all physics": "one for all, physics only", "each": "one network per earthquake"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, data, title in zip(axes, ("times", "differences"), ("(a) Arrival times", "(b) Differences between neighbors")):
        for y, name in enumerate(rows):
            error = t[f"{name} {data}"]
            shift = np.random.default_rng(y).uniform(-0.25, 0.25, len(t))
            for fault, color in ((False, BLUE), (True, ORANGE)):
                ax.plot(error[t.fault == fault], (y + shift)[t.fault == fault], "o", color=color, ms=3, mec="white", mew=0.3)
            ax.plot([error.median()] * 2, [y - 0.36, y + 0.36], color=INK, lw=1.8)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set(xscale="log", xlim=(1, 800), xticks=[1, 3, 10, 30, 100, 300], xticklabels=["1", "3", "10", "30", "100", "300"], xlabel="median location error (m)")
        ax.minorticks_off()
        ax.grid(axis="x", color="#dddddd", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set(yticks=range(len(rows)), yticklabels=rows.values(), ylim=(len(rows) - 0.5, -0.5))
    marks = [plt.Line2D([], [], color=c, marker="o", lw=0, ms=4, label=n) for c, n in ((BLUE, "section without a fault"), (ORANGE, "section with a fault"))]
    fig.legend(handles=marks + [plt.Line2D([], [], color=INK, lw=1.8, label="median section")], loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.8)
    fig.savefig("paper/many.pdf")
    fig.savefig("paper/many.png", dpi=200)


if __name__ == "__main__":
    from compare import levels
    table = pd.read_csv("results/errors.csv")
    places()
    accuracy(table)
    lateness()
    wrong_speed(table)
    if all(load(f"regions {name}") for name in SECTIONS):
        coverage(levels)
    random_sections()
