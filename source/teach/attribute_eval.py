"""Evaluate the 1E students on a balanced design x color x material panel."""
import csv
import time
import numpy as np
import torch
from .manifest import C,ROOT
from .attributes import HEADS,WIDTHS,design,emission,render
from .attribute_train import ARMS
from .windows import splits
from .train import setup,restore
from .evaluate import tensor


def panel(ids,count,ev):
    images,targets = [],[]
    for i in ids:
        bodies,_,_,floor = design(i)
        for v in range(C["views"]):
            lamp = emission(i,[C["panel"],int(i),v],count)
            x = render(bodies,lamp[:,None,None],ev).reshape(2,12,32,32,3)
            if ev is None:
                assert np.all(x==x[:,:1])
                x = x[:,:1]
            images.append(x)
            targets.extend((j,color,material,floor) for j in range(2)
                           for color in range(4) for material in range(3))
    return tensor(np.concatenate(images).reshape(-1,32,32,3)),np.array(targets)


def observations(logits,targets,only):
    for k,(head,name) in enumerate(zip(logits.split(WIDTHS,1),HEADS)):
        if only and k:
            break
        keep = targets[:,0]==1 if k else slice(None)
        conf,pred = head[keep].softmax(1).max(1)
        correct = pred.numpy()==targets[keep,k]
        yield name,correct,conf.numpy().astype(float)


def metrics(correct,conf):
    bins = np.minimum(9,(conf*10).astype(int))
    counts = np.bincount(bins,minlength=10)
    hits = np.bincount(bins,correct,minlength=10)
    sums = np.bincount(bins,conf,minlength=10)
    wrong = (~correct)&(conf>=.9)
    return [correct.mean(),conf.mean(),wrong.mean(),(conf>=.9).mean(),
            np.abs(hits-sums).sum()/len(correct)],zip(counts,hits,sums)


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(4)
    start = time.perf_counter()
    models = {}
    for s in C["seeds"]:
        states = setup(s,ARMS)
        log,_,_ = restore(ROOT/f"attributes-{s}.pt",s,states)
        assert len(log)==C["steps"]
        for arm,(m,_) in states.items():
            models[s,arm] = m.eval()
    with (ROOT/"scores.csv").open("w",newline="") as f, (ROOT/"bins.csv").open("w",newline="") as b:
        scores,bins = csv.writer(f),csv.writer(b)
        keys = ["split","lights","ev","seed","arm","task"]
        scores.writerow(keys+["accuracy","confidence","wrong90","fraction90","ece"])
        bins.writerow(keys+["bin_lower","n","accuracy","confidence"])
        for split in ("dev","transfer"):
            conditions = [(8,ev) for ev in C["test_ev"]] if split=="dev" else [(8,0),(8,None)]
            if split=="dev":
                conditions += [(n,None) for n in (0,4,16)]
            for count,ev in conditions:
                ids = splits()[split]
                x,y = panel(ids,count,ev)
                for (seed,arm),model in models.items():
                    logits = torch.cat([model(z) for z in x.split(128)])
                    if ev is None:
                        logits = logits.repeat_interleave(12,dim=0)
                    for task,correct,conf in observations(logits,y,arm=="recognition"):
                        values,groups = metrics(correct,conf)
                        if ev is None and (task in ("color","material") or count==0):
                            assert np.isclose(values[0],1/WIDTHS[HEADS.index(task)])
                        key = [split,count,"off" if ev is None else ev,seed,arm,task]
                        scores.writerow(key+values)
                        for j,(n,h,c) in enumerate(groups):
                            if n:
                                bins.writerow(key+[j/10,n,h/n,c/n])
                del x,y
                print(split,count,ev,round(time.perf_counter()-start,2),flush=True)


if __name__=="__main__":
    evaluate()
