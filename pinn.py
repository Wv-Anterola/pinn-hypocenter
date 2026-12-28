"""Physics-informed networks that fit a traveltime field and a source location together.

Many independent networks are trained side by side: every weight tensor has a leading
member axis, and each member has its own data, receivers, velocity model and loss.
"""
import torch

from eikonal import SPACING

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Ensemble:
    """tau = |x - xs| / v_ref * (1 + 0.1 * net(x - xs)), one tanh network and one source per member."""

    def __init__(self, members, v_ref, start, seeds, width=20, depth=5, device=DEVICE):
        sizes = [2] + [width] * depth + [1]
        gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
        self.weights, self.biases = [], []
        for a, b in zip(sizes, sizes[1:]):
            gain = 0.1 if b == 1 else 1.0
            w = torch.stack([torch.randn(a, b, generator=g) for g in gens]) * gain * (2 / (a + b)) ** 0.5
            self.weights.append(w.to(device).requires_grad_())
            self.biases.append(torch.zeros(members, 1, b, device=device, requires_grad=True))
        self.source = torch.as_tensor(start, dtype=torch.float32, device=device).expand(members, 2).clone().requires_grad_()
        self.v_ref = torch.as_tensor(v_ref, dtype=torch.float32, device=device).expand(members).view(-1, 1)

    def times(self, points, source=None, slopes=False):
        """Traveltimes at points (member, n, 2), optionally with their x and z derivatives."""
        d = points - (self.source if source is None else source)[:, None]
        r = torch.sqrt((d ** 2).sum(-1) + 1e-12)
        h, hx, hz = d, None, None
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = torch.baddbmm(b, h, w)
            if slopes:
                hx = w[:, :1] if k == 0 else torch.bmm(hx, w)
                hz = w[:, 1:] if k == 0 else torch.bmm(hz, w)
            if k < len(self.weights) - 1:
                h = torch.tanh(h)
                if slopes:
                    hx, hz = (1 - h ** 2) * hx, (1 - h ** 2) * hz
        t0, f = r / self.v_ref, 1 + 0.1 * h[..., 0]
        if not slopes:
            return t0 * f
        unit = d / (r * self.v_ref)[..., None]
        return t0 * f, unit[..., 0] * f + 0.1 * t0 * hx[..., 0], unit[..., 1] * f + 0.1 * t0 * hz[..., 0]


def train(velocity, model_of, receivers, observed, keep, double_difference, seeds, start,
          weight, steps=3000, width=20, collocation=2500, near=0, source_rate=3e-2, device=DEVICE):
    """Fit one network per row of `observed`.

    velocity (models, nz, nx) and model_of (member,) choose each member's velocity model;
    keep (member, receiver) masks out missing receivers; weight (member,) multiplies the physics loss;
    near is the share of collocation points drawn within 0.3 km of the current source;
    source_rate is the step size for the source, and 0 holds it at `start`.
    """
    velocity = torch.as_tensor(velocity, dtype=torch.float32, device=device)
    model_of = torch.as_tensor(model_of, device=device)
    observed = torch.as_tensor(observed, dtype=torch.float32, device=device)
    keep = torch.as_tensor(keep, dtype=torch.float32, device=device)
    weight = torch.as_tensor(weight, dtype=torch.float32, device=device)
    dd = torch.as_tensor(double_difference, dtype=torch.bool, device=device)
    members, (_, nz, nx) = len(observed), velocity.shape
    flat = velocity.reshape(len(velocity), -1)
    surface = torch.zeros(members, len(receivers), 2, device=device)
    surface[..., 0] = torch.as_tensor(receivers, dtype=torch.float32, device=device)

    net = Ensemble(members, flat.mean(1)[model_of], start, seeds, width, device=device)
    optimizer = torch.optim.Adam([{"params": net.weights + net.biases, "lr": 3e-3}, {"params": [net.source], "lr": source_rate}], fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    draw = torch.Generator(device).manual_seed(int(seeds[0]))
    path = torch.empty(steps, members, 2)
    for step in range(steps):
        cell = torch.randint(0, nz * nx, (members, collocation), generator=draw, device=device)
        if near:
            n = int(near * collocation)
            offset = 0.3 * torch.rand(members, n, 2, generator=draw, device=device).mul(2).sub(1)
            node = ((net.source.detach()[:, None] + offset) / SPACING).round().long()
            cell[:, :n] = node[..., 1].clamp(0, nz - 1) * nx + node[..., 0].clamp(0, nx - 1)
        points = torch.stack([cell % nx, cell // nx], -1) * SPACING
        tau, tx, tz = net.times(points, slopes=True)
        slowness2 = flat[model_of[:, None], cell] ** -2
        physics = ((tx ** 2 + tz ** 2 - slowness2) ** 2).mean(1) + 0.1 * torch.relu(-tau).pow(2).mean(1)
        miss = net.times(surface) - observed
        single = (miss ** 2 * keep).sum(1) / keep.sum(1)
        pairs = keep[:, 1:] * keep[:, :-1]
        paired = ((miss[:, 1:] - miss[:, :-1]) ** 2 * pairs).sum(1) / pairs.sum(1).clamp(min=1)
        loss = torch.where(dd, paired, single) + weight * physics
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()
        optimizer.step()
        schedule.step()
        path[step] = net.source.detach()
    for p in net.weights + net.biases:
        p.requires_grad_(False)
    net.source.requires_grad_(False)
    return net, path
