"""Prospective validation. Shared model, training and panel operations."""
import copy
import hashlib
from pathlib import Path
import tarfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ablation import build, draw, update
from .channel_bias import classify, controls
from .corruptions import Static
from .layer_bias import LayerControl
from .learned_bias import batch, controllers, features, tensor, classify as first
from .manifest import C, IDS, _draw_plan
from .render import _scene_from_plan, encode, surface

SYN = tuple(range(8101, 8111))
PHOTO = (8201, 8202, 8203)
TRANSFER = ("single", "triple", "channel")
A1 = ("original", "rule", "gain", "clipped")
ADAPT = (*TRANSFER, "wide", "static", "tuned")
EV = (0, -3, -6)
ARCHIVE = Path("runs/cifar-10-binary.tar.gz")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def synthetic(identities, seed):
    """Class-interleaved views, same geometry and texture at each exposure."""
    images, labels, ids = [], [], []
    for i in range(identities.size * C["views"] // C["batch"]):
        p, _, a, bg = _scene_from_plan(_draw_plan(seed, i, identities))
        images.append(bg*(1-a) + a*surface(p["random"], p["tile_seed"]))
        labels.append(p["labels"])
        ids.append(p["ids"])
    rgb = np.concatenate(images)
    ids = np.concatenate(ids)
    require(np.array_equal(ids, identities.T.ravel().repeat(8)), "identity order")
    return np.stack([encode(rgb*2.**ev) for ev in EV]), np.concatenate(labels), ids


def cifar(train=True):
    """Read only the requested members of the official binary archive."""
    with ARCHIVE.open("rb") as f:
        require(hashlib.file_digest(f, "md5").hexdigest() ==
                "c32a1d4ab5d03f1284b67883e8d87530", "CIFAR archive checksum")
    names = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        rows = []
        for name in names:
            with archive.extractfile("cifar-10-batches-bin/"+name+".bin") as f:
                rows.append(np.frombuffer(f.read(), np.uint8).reshape(10000, 3073))
    data = np.concatenate(rows)
    labels = data[:, 0].astype(np.int64)
    require(np.all(np.bincount(labels, minlength=10) == len(labels)//10), "class counts")
    return data[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy(), labels


def photo_panel(x, y):
    # Use a byte lookup to avoid a large float64 copy of the entire panel.
    u = np.arange(256)/255
    linear = np.where(u <= .04045, u/12.92, ((u+.055)/1.055)**2.4)
    images = np.stack([x, encode(linear/8)[x], encode(linear/64)[x]])
    return images, y, np.arange(len(y))


def classifier(seed, photo=False):
    m = build("cnn", seed)
    if photo:
        m[-1] = nn.Linear(64, 10)
    return m


def heads(seed):
    nets = controls(seed)
    nets["single"] = controllers(seed)["learned"]
    nets["triple"] = LayerControl(seed)
    nets["static"] = Static()
    return nets


def light(m, x):
    z, s = features(m, x)
    # Match 8C, including the zero-response case before the log floor.
    g = z.reshape(len(x), m[1].num_groups, -1)
    a = ((g-g.mean(-1, keepdim=True)).square().mean((1, 2)).sqrt()/.12).clamp(max=1)
    amplified = x / torch.where(a > 0, a, 1.)[:, None, None, None]
    return z, s, a, amplified


def baseline(m, x, z, a, amplified):
    return dict(original=m(x), rule=first(m, z, a), gain=m(amplified),
                clipped=m(amplified.clamp(0, 1)))


def controlled(m, z, s, name, net):
    return (first if name == "single" else classify)(m, z, net(s))


@torch.no_grad()
def identity(m, x):
    m = copy.deepcopy(m).double()
    z, _, a, amplified = light(m, x.double())
    keep = a > 0
    require(bool(((a < 1) & keep).any()), "no nontrivial gain")
    norm = m[1]
    lhs = norm(z[keep] + a[keep, None, None, None]*m[0].bias[None, :, None, None])
    rhs = torch.cat([F.group_norm(v, norm.num_groups, norm.weight, norm.bias,
                                  norm.eps/float(k)**2)
                     for v, k in zip(m[0](amplified[keep]).split(1), a[keep], strict=True)])
    torch.testing.assert_close(lhs, rhs, atol=1e-7, rtol=1e-7)
    return (lhs-rhs).abs().max().item()


def stream(seed, photos=None, steps=500, epochs=20):
    if photos is None:
        for i in range(steps):
            p, pools = draw(seed, i, only="mixed")
            yield pools["mixed"], p["labels"]
    else:
        x, y = photos
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            order = rng.permutation(len(y))
            for j in range(0, len(y), 128):
                idx = order[j:j+128]
                yield x[idx], y[idx]


def train_base(seed, batches, photo=False):
    m = classifier(seed, photo)
    opt = torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.01)
    h = hashlib.sha256()
    for x, y in batches:
        h.update(x.tobytes())
        h.update(y.tobytes())
        require(np.isfinite(update((m, opt), x, y)), "nonfinite training loss")
    m.zero_grad(set_to_none=True)
    return m.eval().requires_grad_(False), h.hexdigest()


def adapt(seed, m, steps=300):
    frozen = copy.deepcopy(m.state_dict())
    tuned = copy.deepcopy(m).requires_grad_(True).train()
    nets = heads(seed)
    opts = (torch.optim.Adam(nets.parameters(), lr=.01),
            torch.optim.AdamW(tuned.parameters(), lr=.0001, weight_decay=.01))
    h = hashlib.sha256()
    for i in range(steps):
        x, y = batch(seed, i)
        h.update(x.tobytes())
        h.update(y.tobytes())
        inputs, labels = tensor(x), torch.from_numpy(y).long()
        z, s = features(m, inputs)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for name, net in nets.items():
            F.cross_entropy(controlled(m, z, s, name, net), labels).backward()
        F.cross_entropy(tuned(inputs), labels).backward()
        for opt in opts:
            opt.step()
    require(all(torch.equal(v, frozen[k]) for k, v in m.state_dict().items()), "base mutated")
    require(all(p.grad is None for p in m.parameters()), "base gradients")
    return nets.eval(), tuned.eval(), h.hexdigest()
