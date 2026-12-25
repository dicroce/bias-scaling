"""Exploratory check of the first decision using all four possible lessons."""
import copy
import torch
from .diagnose import C,OUT,HIST,LESSONS,initialize,batch,practice,BLOCK
from .diagnose_eval import evaluation
from .causes import predict,metrics,loss
from .train import update
from .retention import write


def check(seed,dev):
    x,y = dev
    initial = initialize(seed)
    states = {(h,k):copy.deepcopy(initial[h+"_teacher"]) for h in HIST for k in LESSONS}
    for i in range(BLOCK):
        images,labels,_ = batch(seed,5000+i)
        pools = practice(images,seed,i)
        for (h,k),s in states.items():
            update(s,pools[k],labels,loss)
    rows = []
    for (h,k),(m,_) in states.items():
        for cond,images in x.items():
            rows.append(dict(seed=seed,history=h,lesson=k,condition=cond,
                             **metrics(predict(m.eval(),images),*y)))
    write(OUT/f"first-{seed}.csv",rows)
    print(seed,flush=True)


if __name__=="__main__":
    assert C["version"]==18
    torch.set_num_threads(4)
    dev = evaluation()
    for seed in C["seeds"]:
        check(seed,dev)
