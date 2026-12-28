"""One network for every earthquake in a section: it takes a receiver and a point and returns the traveltime."""
import numpy as np
import torch
from torch.nn.functional import elu, linear

from eikonal import SPACING
from pinn import DEVICE
from reference import Locator


class Shared(torch.nn.Module):
    """T = r * s, where the mean slowness s stays between the smallest and largest in the section."""

    def __init__(self, velocity, width=128, depth=5):
        super().__init__()
        nz, nx = velocity.shape
        self.register_buffer("size", torch.tensor([(nx - 1) * SPACING, (nz - 1) * SPACING], dtype=torch.float32))
        self.low, self.span = 1 / velocity.max(), 1 / velocity.min() - 1 / velocity.max()
        self.first = torch.nn.Linear(4, width)
        self.hidden = torch.nn.ModuleList(torch.nn.Linear(width, width) for _ in range(depth))
        self.last = torch.nn.Linear(width, 1)
        torch.nn.init.zeros_(self.last.weight)
        torch.nn.init.zeros_(self.last.bias)

    def forward(self, receiver, point, slopes=False):
        """Traveltimes for pairs of a receiver position (n,) and a point (n, 2), or their x and z derivatives."""
        dx, dz = point[:, 0] - receiver, point[:, 1]
        r = torch.sqrt(dx ** 2 + dz ** 2 + 1e-10)
        inputs = 2 * torch.cat([point / self.size * 2 - 1, (receiver / self.size[0] * 2 - 1)[:, None], r[:, None]], 1)
        if not slopes:
            h = elu(self.first(inputs))
            for layer in self.hidden:
                h = h + elu(layer(h))
            return r * (self.low + self.span * torch.sigmoid(self.last(h)[:, 0]))
        zero, one = torch.zeros_like(r), torch.ones_like(r)
        along = 2 * torch.stack([2 / self.size[0] * one, zero, zero, dx / r], 1)
        down = 2 * torch.stack([zero, 2 / self.size[1] * one, zero, dz / r], 1)

        def step(layer, h):  # value and both derivatives together
            a = linear(h, layer.weight)
            value = a[0] + layer.bias
            y = elu(value)
            gain = torch.where(value > 0, 1.0, y + 1)
            return torch.stack([y, gain * a[1], gain * a[2]])

        h = step(self.first, torch.stack([inputs, along, down]))
        for layer in self.hidden:
            h = h + step(layer, h)
        out = linear(h, self.last.weight)[..., 0]
        q = torch.sigmoid(out[0] + self.last.bias)
        s, change = self.low + self.span * q, r * self.span * q * (1 - q)
        return dx / r * s + change * out[1], dz / r * s + change * out[2]


def train(locator, velocity, receivers, places, physics, seed=0, steps=4000, batch=8192, device=DEVICE):
    """Learn from the wave equation if `physics`, and from exact times at `places` random points of the section."""
    torch.manual_seed(seed)
    net = Shared(velocity).to(device)
    v = torch.tensor(velocity, dtype=torch.float32, device=device)
    nz, nx = v.shape
    chosen = np.random.default_rng(seed).permutation(len(locator.nodes))[:places]
    known = torch.tensor(locator.nodes[chosen], dtype=torch.float32, device=device)
    exact = torch.tensor(locator.coarse[chosen], dtype=torch.float32, device=device)
    x = torch.tensor(receivers, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(net.parameters(), lr=2e-3, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-6)
    for _ in range(steps):
        loss = 0.0
        if physics:
            cell = torch.randint(0, nz * nx, (batch,), device=device)
            i, j = cell // nx, cell % nx
            tx, tz = net(torch.rand(batch, device=device) * net.size[0], torch.stack([j, i], 1) * SPACING, slopes=True)
            loss = (torch.sqrt(tx ** 2 + tz ** 2 + 1e-12) * v[i, j] - 1).abs().mean()
        if places:
            a = torch.randint(0, places, (batch,), device=device)
            b = torch.randint(0, len(x), (batch,), device=device)
            loss = loss + 10 * (net(x[b], known[a]) - exact[a, b]).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    return net


class SharedLocator(Locator):
    """The same search as the exact one, with traveltimes from a trained network."""

    def __init__(self, net, receivers, exact):
        self.net, self.x = net.eval(), receivers
        self.nodes, self.low, self.high = exact.nodes, exact.low, exact.high
        self.coarse = self.times(self.nodes)

    @torch.no_grad()
    def times(self, points):
        p = torch.tensor(points, dtype=torch.float32, device=self.net.size.device)
        return torch.stack([self.net(torch.full((len(p),), float(x), device=p.device), p) for x in self.x], 1).cpu().numpy()
