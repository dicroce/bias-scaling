"""Balanced grid and context interventions for Experiment 4C."""
import torch
import numpy as np
from .causes import ARMS,LIGHTS,metrics,predict,panel,render
from .manifest import C,ROOT
from .retention import write
from .train import setup,restore


def load(seed):
    states = setup(seed,ARMS)
    log,_,_ = restore(ROOT/f"cause-{seed}.pt",seed,states)
    assert len(log)==1000
    return {a:m.eval() for a,(m,_) in states.items()}


def take(b,idx):
    return {k:v[idx] for k,v in b.items()}


def grid(seed,dev):
    models = load(seed)
    rows = []
    e = np.random.default_rng(421).integers(4,size=1280)
    for a,m in models.items():
        for light in range(3):
            for paint in range(3):
                for j,kind in enumerate(LIGHTS):
                    x = render(dev,light,paint,j,a)
                    pred = predict(m,x)
                    rows.append(dict(seed=seed,arm=a,light_level=light,material=paint,emitter=kind,
                                     **metrics(pred,dev["labels"],light,paint)))
        print(seed,a,np.mean([r["joint"] for r in rows if r["arm"]==a]),flush=True)
    write(ROOT/f"grid-{seed}.csv",rows)
    rows = []
    for a in ("context","patch"):
        for light in range(3):
            for paint in range(3):
                for change in ("normal","background","cover"):
                    if a=="context" and change=="cover":
                        continue
                    x = render(dev,light,paint,e,"context" if change=="cover" else a,
                               background=.125 if change=="background" else 1.)
                    pred = predict(models[a],x)
                    rows.append(dict(seed=seed,arm=a,light_level=light,material=paint,change=change,
                                     darker=(pred[:,1]>light).mean(),
                                     lighter_paint=(pred[:,2]<paint).mean(),
                                     **metrics(pred,dev["labels"],light,paint)))
    write(ROOT/f"intervene-{seed}.csv",rows)


if __name__=="__main__":
    assert C["version"]==18
    torch.set_num_threads(4)
    dev = panel()
    for seed in C["seeds"]:
        grid(seed,dev)
