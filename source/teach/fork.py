"""Experiment 4. Fork both texture histories using matched lesson draws."""
import argparse
import copy
import csv
import time
import numpy as np
import torch
from .manifest import C, ROOT, IDS
from .render import scene, surface, encode, X, Y
from .train import setup, update, save, restore
from .pair_train import probe, accuracy

LESSONS = ("ordinary", "exposure", "shadow", "conflict", "silhouette")
HISTORIES = ("typical", "random")


def draw(seed, i, prefix=False, only=None):
    data = scene("train", seed, i)
    assert np.isin(data[0]["ids"], IDS["train"]).all()
    return pools_for_scene(data,seed,i,prefix,only)


def pools_for_scene(data,seed,i,prefix=False,only=None):
    p, mask, alpha, bg = data
    def rgb(key):
        return bg*(1-alpha)+alpha*surface(p[key], p["tile_seed"])
    if only=="silhouette":
        return p, {only:np.repeat(mask[...,None],3,axis=-1)}
    if only=="conflict":
        return p, {only:encode(rgb("wrong"))}
    base = rgb("typical")
    if only=="ordinary":
        return p, {only:encode(base)}
    if only=="exposure":
        return p, {only:encode(base*np.exp2(p["stops"].astype("f"))[:,None,None,None])}
    if prefix:
        return p, dict(typical=encode(base), random=encode(rgb("random")))
    rng = np.random.default_rng([seed, i, 412])
    angle, offset = rng.uniform(0, 2*np.pi, (2,len(mask),1,1)).astype("f")
    side = (X-15.5)*np.cos(angle)+(Y-15.5)*np.sin(angle)+2*offset-2*np.pi
    shade = .125+.875*np.clip(.5+side/4, 0, 1)
    if only=="shadow":
        return p, {only:encode(base*shade[...,None])}
    pools = dict(ordinary=encode(base),
                 exposure=encode(base*np.exp2(p["stops"].astype("f"))[:,None,None,None]),
                 shadow=encode(base*shade[...,None]), conflict=encode(rgb("wrong")),
                 silhouette=np.repeat(mask[...,None],3,axis=-1))
    # Rotate the two extra slots in a batch of 32 for exact balance over 50 batches.
    slots = rng.permutation((np.arange(len(mask))+2*i) % len(LESSONS))
    pools["mixed"] = np.stack(list(pools.values()))[slots,np.arange(len(mask))]
    return p, pools


def branch(seed, step, history, state, batches, dev):
    states = {a:copy.deepcopy(state) for a in LESSONS}
    path = ROOT/f"{seed}-{step}-{history}.pt"
    log, rows, elapsed = restore(path, seed, states) if path.exists() else ([], [], 0)
    start = time.perf_counter()
    def measure(t):
        for a,(model,_) in states.items():
            scores = accuracy(model, dev)
            rows.append(dict(seed=seed, history=history, step=step, lesson=a, t=t, **scores))
    if not log:
        measure(0)
        assert len({r["0"] for r in rows}) == 1
    for i in range(len(log), len(batches)):
        p, pools = batches[i]
        losses = {a:update(s, pools[a if i < C["lesson"] else "mixed"], p["labels"])
                  for a,s in states.items()}
        log.append(dict(ids=p["ids"].tolist(), loss=losses))
        if (i+1) % C["lesson"] == 0:
            measure(i+1)
            save(path, seed, states, log, rows, elapsed+time.perf_counter()-start)
    return rows


def run(seed):
    start = time.perf_counter()
    dev = probe()
    states = setup(seed, HISTORIES)
    log, rows = [], []
    path = ROOT/f"prefix-{seed}.pt"
    if path.exists():
        log, _, _ = restore(path, seed, states)
    for step in C["forks"]:
        fork = ROOT/f"fork-{seed}-{step}.pt"
        if fork.exists():
            log, _, _ = restore(fork, seed, states)
        else:
            if path.exists():
                log, _, _ = restore(path, seed, states)
            for i in range(len(log),step):
                p, pools = draw(seed, i, True)
                losses = {h:update(s,pools[h],p["labels"]) for h,s in states.items()}
                log.append(dict(ids=p["ids"].tolist(), loss=losses))
                if len(log) % C["lesson"] == 0:
                    save(path, seed, states, log, [], time.perf_counter()-start)
            assert len(log) == step
            save(fork, seed, states, log, [], time.perf_counter()-start)
        batches = [draw(seed,step+i) for i in range(C["lesson"]+C["common"])]
        for h,state in states.items():
            result = branch(seed,step,h,state,batches,dev)
            rows.extend(result)
            print(seed,step,h,round(result[0]["0"]*100,1),
                  [round(r["0"]*100,1) for r in result[-5:]],flush=True)
    with (ROOT/f"fork-{seed}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("seconds",time.perf_counter()-start,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=C["seeds"],default=101)
    args = parser.parse_args()
    assert C["version"] == 14
    torch.set_num_threads(4)
    run(args.seed)
