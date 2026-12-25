"""4D. Score held-out scenes and unpracticed perturbation variants."""
import numpy as np
import torch
from .causes import panel,predict,metrics
from .diagnose import HIST,OUT,END,LESSONS,variants,initialize
from .manifest import C
from .train import restore
from .retention import write


def evaluation():
    b = panel()
    rng = np.random.default_rng(428)
    # All 9 light/material combinations within one example of equal frequency.
    pair = rng.permutation(np.arange(1280)%9)
    l,p = pair//3,pair%3
    e = rng.integers(4,size=len(l))
    x = variants(b,l,p,e)
    new = variants(b,l,p,e,True)
    x.update({"new_"+k:new[k] for k in LESSONS})
    return x,(b["labels"],l,p)


def evaluate(seed,dev):
    x,y = dev
    states = initialize(seed)
    rows = []
    for t,name in ((0,None),(END,"before"),(END+50,"teach")):
        if name:
            log,_,_ = restore(OUT/f"{name}-{seed}.pt",seed,states)
            assert len(log)==t
        for key,(model,_) in states.items():
            h,a = key.split("_")
            if not t and a!="teacher":
                continue
            model.eval()
            for cond,images in x.items():
                pred = predict(model,images)
                rows.append(dict(seed=seed,history=h,t=t,policy=a if t else "start",
                                 condition=cond,**metrics(pred,*y)))
        print(seed,t,flush=True)
    write(OUT/f"scores-{seed}.csv",rows)


if __name__=="__main__":
    assert C["version"]==18
    torch.set_num_threads(4)
    dev = evaluation()
    for seed in C["seeds"]:
        evaluate(seed,dev)
