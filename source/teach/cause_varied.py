"""4C follow-up. Make the background unreliable during training."""
import time
import torch
import numpy as np
from .causes import base,render,loss,panel,factors,predict,metrics
from .manifest import ROOT,C
from .train import setup,save,restore,update
from .retention import write


def train(seed,dev):
    start = time.perf_counter()
    states = setup(seed,("context","patch"))
    path = ROOT/f"vary-{seed}.pt"
    log,curve,elapsed = restore(path,seed,states) if path.exists() else ([],[],0)
    rng = np.random.default_rng(421)
    e = rng.integers(4,size=1280)
    l,p = rng.integers(3,size=(2,1280))
    bg = np.exp2(-3*rng.integers(2,size=(1280,1,1,1))).astype("f")
    for i in range(len(log),C["steps"]):
        b = base("train",seed,i)
        light,paint,emission = factors(seed,i)
        y = np.stack([b["labels"],light,paint],1)
        rng = np.random.default_rng([seed,i,423])
        scale = np.exp2(-3*rng.integers(2,size=(32,1,1,1))).astype("f")
        losses = {a:update(s,render(b,light,paint,emission,a,scale),y,loss) for a,s in states.items()}
        log.append(dict(ids=b["ids"].tolist(),loss=losses))
        if (i+1)%100==0:
            for a,(m,_) in states.items():
                pred = predict(m,render(dev,l,p,e,a,bg))
                curve.append(dict(seed=seed,step=i+1,arm=a,**metrics(pred,dev["labels"],l,p)))
        if (i+1)%C["lesson"]==0:
            save(path,seed,states,log,curve,elapsed+time.perf_counter()-start)
    write(ROOT/f"varied-curve-{seed}.csv",curve)
    rows = []
    for a,(m,_) in states.items():
        for light in range(3):
            for paint in range(3):
                for factor in (1.,.125):
                    for cover in ([False,True] if a=="patch" else [False]):
                        x = render(dev,light,paint,e,"context" if cover else a,factor)
                        pred = predict(m,x)
                        rows.append(dict(seed=seed,arm=a,light_level=light,material=paint,
                                         background=factor,cover=int(cover),
                                         **metrics(pred,dev["labels"],light,paint)))
    write(ROOT/f"varied-{seed}.csv",rows)
    print(seed,"seconds",elapsed+time.perf_counter()-start,flush=True)


if __name__=="__main__":
    assert C["version"]==18
    torch.set_num_threads(4)
    dev = panel()
    for seed in C["seeds"]:
        train(seed,dev)
