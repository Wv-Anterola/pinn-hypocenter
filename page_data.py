"""Writes docs/network.bin for the web page: what one network, trained once, says about every place in the faulted section.

For each receiver it holds the network's mean slowness to every fourth node across and every fifth down, as 16-bit
steps between the smallest and largest slowness of the section. The network is seed 0 of "both" in anywhere.py.
"""
import numpy as np

import shared
from anywhere import KINDS
from eikonal import SPACING
from reference import Locator, receivers
from sections import faulted

ACROSS, DOWN = 4, 5


def main():
    v = faulted()
    x, places = receivers(v), np.stack(np.meshgrid(np.arange(0, v.shape[1], ACROSS), np.arange(0, v.shape[0], DOWN)), -1).reshape(-1, 2) * SPACING
    net = shared.train(Locator(v, x), v, x, *KINDS["both"])
    r = np.hypot(places[:, :1] - x, places[:, 1:]).clip(1e-5)
    finder = shared.SharedLocator.__new__(shared.SharedLocator)
    finder.net, finder.x = net.eval(), x
    slowness = finder.times(places) / r
    low, high = 1 / v.max(), 1 / v.min()
    np.round((slowness - low) / (high - low) * 65535).clip(0, 65535).astype("<u2").T.tofile("docs/network.bin")


if __name__ == "__main__":
    main()
