"""Read only archived development records and CIFAR training members."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import validation as v
from .ablation_report import LEVELS, panel
from .channel_bias import average, controls
from .layer_bias import controls as layers
from .layer_bias_report import load_weights
from .learned_bias import frozen


def rows(exp, file):
    with Path(f"evidence/{exp}/{file}.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["seed"] == "7001"]


def archived(exp, nets):
    return load_weights(nets, json.loads(Path(f"evidence/{exp}/weights.json").read_text())["7001"])


@torch.no_grad()
def replay():
    m, _ = frozen(7001)
    other = v.build("first_off", 7001).eval()
    path = Path("runs/v27/first_off-7001.pt")
    expected = next(r["checkpoint"] for r in rows("8C", "training") if r["arch"] == "first_off")
    v.require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "first_off checkpoint")
    other.load_state_dict(torch.load(path, weights_only=True))
    nets = archived("8F", controls(7001))
    triple = archived("8E", layers(7001))["triple"]
    reference = {(int(r["ev"]), r["method"], int(r["rep"])): int(r["hits"])
                 for exp in ("8C", "8F") for r in rows(exp, "scores")}
    observed = {}
    images, labels, _ = v.synthetic(v.IDS["dev"], 451)
    for ev in LEVELS:
        x, y = panel(ev)
        if ev in v.EV:
            v.require(torch.equal(v.tensor(images[v.EV.index(ev)]), x[:len(y)]) and
                      np.array_equal(labels, y.numpy()), "panel mismatch")
        if ev == -6:
            print("Maximum normalization error", v.identity(m, x[:128]), flush=True)
        counts = {}
        for b in x.split(128):
            z, s, a, amplified = v.light(m, b)
            logits = v.baseline(m, b, z, a, amplified)
            preds = dict(original=logits["original"], dynamic=logits["rule"],
                         first_off=other(b), quarter=v.first(m, z, torch.full_like(a, .25)),
                         triple=v.controlled(m, z, s, "triple", triple))
            for name, net in nets.items():
                preds[name] = v.controlled(m, z, s, name, net)
            for name, groups in (("avg1", (1,)), ("avg23", (2, 3)), ("avg_all", (1, 2, 3))):
                preds[name] = v.classify(m, z, average(nets["channel"](s), groups))
            for name, result in preds.items():
                counts.setdefault(name, []).append(result.argmax(1))
        for name, parts in counts.items():
            hits = (torch.cat(parts).reshape(4, -1) == y).sum(1)
            for rep, n in enumerate(hits):
                key = ev, name, rep
                v.require(int(n) == reference[key], (key, int(n), reference[key]))
                observed[key] = int(n)
        print("Matched development exposure", ev, flush=True)
    v.require(observed == reference and len(observed) == 280, "incomplete replay")
    print("Matched all 280 archived counts, seed 7001")


def training_smoke():
    x, y = v.cifar(train=True)
    images, _, _ = v.photo_panel(x[:129], y[:129])
    v.require(np.array_equal(images[0], x[:129]), "daylight bytes changed")
    v.require(np.all(images[1:] <= images[:-1]), "dimming")
    batches = list(v.stream(7001, (x[:129], y[:129]), epochs=1))
    v.require([len(t) for _, t in batches] == [128, 1], "partial minibatch")
    m, _ = v.train_base(7001, batches, photo=True)
    with torch.no_grad():
        for image in images:
            b = v.tensor(image)
            z, _, a, amplified = v.light(m, b)
            for logits in v.baseline(m, b, z, a, amplified).values():
                v.require(logits.shape == (129, 10) and torch.isfinite(logits).all(), "photo logits")
    print("CIFAR training-only checks passed")
    m, _ = v.train_base(7001, v.stream(7001, steps=2))
    nets, tuned, shared = v.adapt(7001, m, steps=1)
    v.require(shared == rows("8D", "training")[0]["digest"], "8D paired batch digest")
    v.require(not torch.equal(m[0].weight, tuned[0].weight), "fine-tuning")
    v.require(nets["static"].logits.abs().sum() > 0, "fixed multipliers")
    print("All six adaptation paths completed a development smoke test")


if __name__ == "__main__":
    v.require(v.C["version"] == 20 and __debug__, "use teacher.json and normal Python")
    torch.set_num_threads(4)
    training_smoke()
    replay()
