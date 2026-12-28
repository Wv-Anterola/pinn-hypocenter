import numpy as np
import torch

import shared
from reference import Locator, receivers


def example():
    torch.manual_seed(1)
    velocity = np.linspace(2.0, 5.0, 30)[:, None] * np.ones((30, 60))
    net = shared.Shared(velocity, width=16, depth=2).double()
    torch.nn.init.normal_(net.last.weight, std=0.5)
    size = net.size
    return velocity, net, torch.rand(200, dtype=torch.float64) * size[0], torch.rand(200, 2, dtype=torch.float64) * size


def test_slopes_match_autograd():
    _, net, receiver, point = example()
    point.requires_grad_()
    expected, = torch.autograd.grad(net(receiver, point).sum(), point)
    tx, tz = net(receiver, point, slopes=True)
    assert torch.allclose(torch.stack([tx, tz], 1), expected, atol=1e-9)


def test_times_stay_between_the_fastest_and_slowest_straight_line():
    velocity, net, receiver, point = example()
    r = torch.hypot(point[:, 0] - receiver, point[:, 1])
    t = net(receiver, point)
    assert (t >= r / velocity.max() - 1e-9).all() and (t <= r / velocity.min() + 1e-5).all()


def test_training_on_exact_times_brings_them_closer():
    velocity = np.linspace(2.0, 5.0, 30)[:, None] * np.ones((30, 60))
    x = receivers(velocity)
    exact = Locator(velocity, x)
    miss = [np.abs(shared.SharedLocator(shared.train(exact, velocity, x, 100, True, steps=n, batch=512, device="cpu"), x, exact).coarse
                   - exact.coarse).mean() for n in (1, 150)]
    assert miss[1] < miss[0] / 2
