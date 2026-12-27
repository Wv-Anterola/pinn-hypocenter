"""Draw the paper's figures from results/."""
import matplotlib.pyplot as plt
import numpy as np

from eikonal import SPACING, load_velocity
from reference import SOURCE, receivers
from summary import load, retrained_levels

BLUE, ORANGE, AQUA, INK, GRAY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "axes.linewidth": 0.7, "xtick.color": GRAY, "ytick.color": GRAY, "text.color": INK,
                     "axes.labelcolor": INK, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})


def error(d, key):
    return 1000 * np.linalg.norm(d[key] - SOURCE, axis=1)


def setting():
    v = load_velocity()
    size = ((v.shape[1] - 1) * SPACING, (v.shape[0] - 1) * SPACING)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True, gridspec_kw=dict(wspace=0.42))
    misfit = 1000 * load("field")["error"]
    for ax, image, limits, cmap, label in ((a, v, (None, None), "Blues", "velocity (km/s)"), (b, misfit, (-15, 15), "RdBu_r", "traveltime error (ms)")):
        im = ax.imshow(image, extent=(0, size[0], size[1], 0), cmap=cmap, vmin=limits[0], vmax=limits[1], rasterized=True)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, extend="both" if limits[0] else "neither").set_label(label, fontsize=8)
        ax.plot(*SOURCE, "*", color=INK, ms=10, mec="white", mew=0.7)
        ax.set_xlabel("distance (km)")
    a.plot(receivers(v), np.zeros(21), "v", color=INK, ms=4, clip_on=False)
    a.set_ylabel("depth (km)")
    a.set_title("(a) velocity, receivers and source", loc="left", fontsize=9, pad=9)
    b.set_title("(b) error of one trained network", loc="left", fontsize=9, pad=9)
    fig.savefig("paper/setting.pdf", dpi=300)


def location():
    d = load("noise")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.9), gridspec_kw=dict(wspace=0.35))
    for key, color, name in (("pinn", ORANGE, "network"), ("exact", BLUE, "direct search")):
        e = 1000 * (d[key] - SOURCE)
        a.scatter(e[:, 0], e[:, 1], s=18, color=color, edgecolor="white", lw=0.5, label=name)
    a.axhline(0, color=GRAY, lw=0.5, zorder=0)
    a.axvline(0, color=GRAY, lw=0.5, zorder=0)
    a.set(xlabel="error in distance (m)", ylabel="error in depth (m)", aspect="equal", xlim=(-24, 24), ylim=(24, -24))
    a.legend(loc="upper left", fontsize=8, handletextpad=0.1, borderpad=0)
    a.set_title("(a) 100 sets of picks", loc="left", fontsize=9)
    p = np.linspace(0, 1, 101)
    b.plot(p, p, color=GRAY, lw=0.8, ls="--")
    for level, color, name in ((d["exact_level"], BLUE, "direct search"), (retrained_levels(), AQUA, "network, retrained"),
                                (d["frozen_level"], ORANGE, "network, weights fixed")):
        b.plot(p, [(level < q).mean() for q in p], color=color, lw=2, label=name)
    b.set(xlabel="stated probability", ylabel="share containing the source", xlim=(0, 1), ylim=(0, 1), aspect="equal")
    b.legend(loc="upper left", fontsize=7.5, borderpad=0, handlelength=1.2)
    b.set_title("(b) coverage of credible regions", loc="left", fontsize=9)
    fig.savefig("paper/location.pdf")
    fig.savefig("paper/location.png", dpi=200)


def velocity():
    d = load("bias")
    bias = [-5, -2, 0, 2, 5]
    names = ["-5%", "-2%", "true", "+2%", "+5%"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True, gridspec_kw=dict(wspace=0.1))
    for ax, paired, title in zip(axes, (False, True), ("(a) arrival times", "(b) differences between neighbors")):
        for key, color, name in (("pinn", ORANGE, "network"), ("exact", BLUE, "direct search")):
            e = [error(d, key)[(d["label"] == n) & (d["paired"] == paired)] for n in names]
            low, mid, high = np.array([np.quantile(x, (0.1, 0.5, 0.9)) for x in e]).T
            ax.fill_between(bias, low, high, color=color, alpha=0.18, lw=0)
            ax.plot(bias, mid, color=color, lw=2, marker="o", ms=5, mec="white", mew=0.7, label=name)
        ax.set(xlabel="error in velocity model (%)", xticks=bias, ylim=(0, 185))
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].set_ylabel("location error (m)")
    axes[0].legend(loc="upper left", fontsize=8, handlelength=1.6)
    fig.savefig("paper/velocity.pdf")


if __name__ == "__main__":
    setting()
    location()
    velocity()
