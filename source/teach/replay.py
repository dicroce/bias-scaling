"""6. Exact image replay and matched controls for frozen B."""
import argparse
import hashlib
import json
import math
import time
import numpy as np
import torch
from .teacher import C,ROOT,LESSONS,setup,update,save,restore,draw,feedback,observe,choose,progress,policy
from .objectives import frozen
from .step_only import OUT,STEP

FRESH = (6501,6502,6503)
OLD = (101,202,303)
METHODS = ("live","replay","shuffle","step","uniform","progress","mixed","pair")
POOLS = (*LESSONS,"mixed","pair")


def load(path):
    return torch.load(path,map_location="cpu",weights_only=False)


def step_policy():
    j = json.loads((STEP/"B-selection.json").read_text())["best"]["episode"]
    net = policy()
    net.load_state_dict(load(STEP/f"B-policy-{j}.pt")["net"])
    return net.eval()


def donor(seed):
    group = FRESH if seed in FRESH else OLD
    return group[(group.index(seed)+1)%3]


def prefix(seed,h,start):
    states = setup(seed,["student"])
    if start==0:
        return states,math.log(8)
    d = load(ROOT.parent/"v14"/f"fork-{seed}-{start}.pt")
    assert d["seed"]==seed and d["step"]==start
    m,opt = states["student"]
    w,o = d["arms"][h]
    m.load_state_dict(w)
    opt.load_state_dict(o)
    return states,float(np.mean([e["loss"][h] for e in d["log"][-25:]]))


def pair_batch(x,seed,i):
    idx = np.random.default_rng([seed,i,641]).permutation(32)[:18+int(i%3!=0)]
    y = x["conflict"].copy()
    y[idx] = x["exposure"][idx]
    return y


def data(seed,i,k=None):
    p,x = draw(seed,i,only=k)
    if k is None or k=="pair":
        x["pair"] = pair_batch(x,seed,i)
    return p["labels"],p["ids"],x


def permutation(seed,start):
    blocks = np.arange(start//25,20)
    rng = np.random.default_rng([seed,start,642])
    while True:
        order = rng.permutation(blocks)
        if not np.array_equal(order,blocks):
            return order


def filename(h,start,seed,method):
    return OUT/f"{h}-{start}-{seed}-{method}.pt"


def schedule(seed,h,start,method):
    if method not in ("replay","shuffle"):
        return None
    d = load(filename(h,start,donor(seed),"live"))
    assert d["seed"]==donor(seed) and len(d["log"])==(500-start)//25
    order = permutation(seed,start) if method=="shuffle" else np.arange(start//25,20)
    return [d["log"][j-start//25] for j in order]


def run(seed,h,start,method,fb,net,cache=None):
    path = filename(h,start,seed,method)
    states,initial_loss = prefix(seed,h,start)
    s = states["student"]
    log,_,elapsed = restore(path,seed,states) if path.exists() else ([],[],0.)
    replay = schedule(seed,h,start,method)
    active = method in ("live","progress")
    clock = time.perf_counter
    tick = clock()
    before = log[-1]["after"] if log else (observe(s[0],fb) if active else [])
    overhead = clock()-tick
    elapsed += overhead
    for j in range(len(log),(500-start)//25):
        t = start//25+j
        tick = clock()
        source = t
        probs,state = None,None
        if replay is not None:
            source = replay[j]["source"]
            a = replay[j]["action"]
        elif method in ("live","step"):
            last = log[-1]["loss"] if log else initial_loss
            state = [t/20]+([last/math.log(8),*before[:5]] if active else [0.]*6)
            a,probs = choose("teacher",net,state,log,seed)
        elif method=="progress":
            a = progress(log)
        elif method=="uniform":
            a = int(np.random.default_rng([seed,t,643]).integers(5))
        else:
            a = POOLS.index(method)
        k = POOLS[a]
        decision = clock()-tick
        losses,ids = [],[]
        digest = hashlib.sha256()
        audit_time = 0.
        for i in range(source*25,source*25+25):
            y,ident,x = cache[i] if cache is not None else data(6601,i,k)
            losses.append(update(s,x[k],y))
            tic = clock()
            digest.update(x[k].tobytes())
            digest.update(y.tobytes())
            ids.extend(ident.tolist())
            audit_time += clock()-tic
        tic = clock()
        after = observe(s[0],fb) if active else []
        overhead += clock()-tic
        elapsed += clock()-tick-audit_time
        if replay is not None:
            assert digest.hexdigest()==replay[j]["digest"] and ids==replay[j]["ids"]
        gain = float(np.mean(after[5:])-np.mean(before[5:])) if active else None
        log.append(dict(t=t,source=int(source),action=a,lesson=k,state=state,prob=probs,
                        loss=float(np.mean(losses)),ids=ids,digest=digest.hexdigest(),
                        gain=gain,after=after,seconds=elapsed,feedback=overhead,decision=decision))
        overhead = 0.
        before = after
        if start==0:
            torch.save(s[0].state_dict(),path.with_suffix(f".{t+1}.pt"))
        save(path,seed,states,log,[],elapsed)
    print(h,start,seed,method,"".join(str(r["action"]) for r in log),round(elapsed,2),flush=True)


def execute(mode):
    fb = feedback(True)
    live = frozen("B")
    step = None if mode=="history" else step_policy()
    if mode=="fresh":
        for seed in FRESH:
            run(seed,"fresh",0,"live",fb,live)
        for i,seed in enumerate(FRESH):
            order = METHODS[1:]
            for m in order[i*2:]+order[:i*2]:
                run(seed,"fresh",0,m,fb,step)
    else:
        cache = {i:data(6602,i) for i in range(50,500)}
        methods = ("step",) if mode=="history-step" else tuple(k for k in METHODS if k!="step")
        for start in (50,200,400):
            for h in ("typical","random"):
                for m in methods:
                    for seed in OLD:
                        run(seed,h,start,m,fb,live if m=="live" else step,cache)


if __name__=="__main__":
    assert C["version"]==20
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["history","history-step","fresh"])
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    execute(parser.parse_args().mode)
