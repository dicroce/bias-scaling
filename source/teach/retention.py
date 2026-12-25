"""4A. Reconstruct Experiment 4, saving both sides of the optimizer intervention."""
import csv
import time
import numpy as np
import torch
from .manifest import C, ROOT
from .train import setup, update, save, restore
from .pair_train import probe, accuracy
from .pairing import views
from .recovery import ARMS

POINTS = (300,600,900,901,905,910,925,950,1000)


def reset(state):
    model, _ = state
    return model, torch.optim.AdamW(model.parameters(),lr=C["lr"],weight_decay=C["decay"])


def write(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(seed,dev,mode):
    start = time.perf_counter()
    with (ROOT.parent/"v15"/f"replay-{seed}.csv").open() as f:
        reference = {(int(r["step"]),r["arm"]):r for r in csv.DictReader(f)}
    with np.load(ROOT.parent/"v13"/f"order-{seed}.npz") as bank:
        order, levels, ids = (bank[k] for k in ("easy","levels","ids"))
    states = setup(seed,ARMS)
    path = ROOT/f"{mode}-{seed}.pt"
    if path.exists():
        log, rows, elapsed = restore(path,seed,states)
    elif mode=="reset":
        log, _, _ = restore(ROOT/f"keep-{seed}-900.pt",seed,states)
        assert len(log)==900
        states = {a:reset(s) for a,s in states.items()}
        rows, elapsed = [],0
    else:
        log, rows, elapsed = [],[],0
    scenes = {}
    for i in range(len(log),1000):
        j = order[i]
        idx = j//3 if i<900 else j-600
        if idx not in scenes:
            scenes[idx] = views("train",seed,idx)
        images,p = scenes[idx]
        assert np.array_equal(p["ids"],ids[j])
        shared = images[np.arange(32),levels[j]]
        losses = {}
        for a,state in states.items():
            dark = (a=="no_day" and i<300) or (a=="dark_only" and i<900)
            losses[a] = update(state,images[:,2] if dark else shared,p["labels"])
        log.append(losses)
        step = i+1
        if step in POINTS:
            for a,(model,_) in states.items():
                scores = accuracy(model,dev)
                if mode=="keep":
                    assert all(float(reference[step,a][k])==v for k,v in scores.items())
                rows.append(dict(seed=seed,mode=mode,arm=a,step=step,**scores))
            print(seed,mode,step,[round(r["0"]*100,1) for r in rows[-3:]],flush=True)
            save(ROOT/f"{mode}-{seed}-{step}.pt",seed,states,log,rows,elapsed+time.perf_counter()-start)
        if step%50==0:
            save(path,seed,states,log,rows,elapsed+time.perf_counter()-start)
    write(ROOT/f"{mode}-{seed}.csv",rows)
    print("seconds",elapsed+time.perf_counter()-start,flush=True)


if __name__=="__main__":
    assert C["version"]==16
    torch.set_num_threads(4)
    dev = probe()
    for seed in C["seeds"]:
        for mode in ("keep","reset"):
            run(seed,dev,mode)
