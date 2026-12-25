"""Replay Experiment 3 with matched histories to test daylight recovery."""
import csv
import json
import time
import numpy as np
import torch
from .manifest import C, ROOT
from .train import setup, update, save, restore
from .pair_train import probe, accuracy
from .pairing import views

ARMS = ("easy", "no_day", "dark_only")


def replay(seed, dev):
    start = time.perf_counter()
    src = ROOT.parent/"v13"
    ref = json.loads((src/f"student-{seed}.json").read_text())
    assert ref["config"] == dict(C,version=13)
    with np.load(src/f"order-{seed}.npz") as bank:
        order, levels, ids = (bank[k] for k in ("easy","levels","ids"))
    assert np.array_equal(order[900:],np.arange(900,1000))
    assert np.array_equal(order[:900]%3,np.repeat(np.arange(3),300))
    scenes = [views("train",seed,i) for i in range(400)]
    states = setup(seed,ARMS)
    path = ROOT/f"replay-{seed}.pt"
    log,rows,elapsed = restore(path,seed,states) if path.exists() else ([],[],0)
    for i in range(len(log),1000):
        j = order[i]
        images,p = scenes[j//3 if i<900 else j-600]
        assert np.array_equal(p["ids"],ids[j])
        shared = images[np.arange(32),levels[j]]
        losses = {}
        for a,state in states.items():
            dark = (a=="no_day" and i<300) or (a=="dark_only" and i<900)
            losses[a] = update(state,images[:,2] if dark else shared,p["labels"])
        log.append(losses)
        step = i+1
        if step in (300,600,900,901,905,910,925,950,1000):
            for a,(model,_) in states.items():
                scores = accuracy(model,dev)
                if a=="easy" and step in (300,600,900,1000):
                    original = next(r for r in ref["metrics"] if r["step"]==step and r["arm"]==a)
                    assert all(original[k]==v for k,v in scores.items())
                rows.append(dict(seed=seed,arm=a,step=step,**scores))
            print(seed,step,[round(r["0"]*100,1) for r in rows[-3:]],flush=True)
        if step%50==0:
            save(path,seed,states,log,rows,elapsed+time.perf_counter()-start)
    with (ROOT/f"replay-{seed}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("seconds",elapsed+time.perf_counter()-start,flush=True)


if __name__ == "__main__":
    assert C["version"]==15
    torch.set_num_threads(4)
    dev = probe()
    for seed in C["seeds"]:
        replay(seed,dev)
