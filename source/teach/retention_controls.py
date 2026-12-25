"""Exploratory controls. Raw features, and unlabeled moment matching."""
from .retention_probe import daylight, readout
from .retention import ARMS, write
from .train import setup, restore
from .manifest import C, ROOT
from .pair_train import probe
import torch


def align(features, source, target):
    return ((features-source.mean(0))/source.std(0).clamp_min(1e-5)
            *target.std(0)+target.mean(0))


def controls(seed,dev):
    day,y = daylight(seed)
    dark,_ = daylight(seed,1/64)
    xs,labels = dev
    states = setup(seed,ARMS)
    rows = []
    for step in (0,900):
        if step:
            restore(ROOT/f"keep-{seed}-900.pt",seed,states)
        for a,(model,_) in states.items():
            if not step and a!="easy":
                continue
            model.eval().requires_grad_(False)
            def features(x):
                return torch.cat([model[:-1](b) for b in x.split(128)])
            train,z = features(day),features(xs[0])
            raw = readout((train,y),(z,labels),seed,False)
            def score(u):
                return float((model[-1](u).argmax(1)==labels).float().mean())
            rows.append(dict(seed=seed,arm=a if step else "untrained",original=score(z),
                             aligned=score(align(z,train,features(dark))),
                             **{f"raw_{n}":v for n,v in raw.items()}))
    write(ROOT/f"controls-{seed}.csv",rows)


if __name__=="__main__":
    assert C["version"]==16
    torch.set_num_threads(4)
    dev = probe()
    for seed in C["seeds"]:
        controls(seed,dev)
