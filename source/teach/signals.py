"""Experiment 7. Same-step signals from the student or a different trajectory."""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .teacher import C,ROOT,LESSONS,setup,update,save,restore,draw,feedback,observe,choose,policy
from .objectives import frozen,reinforce,lighting,probe
from .replay import load,step_policy

OUT = ROOT.parent/"v23"
SEEDS = (6701,6702,6703)
METHODS = ("aligned","original","donor","swapped","step","mixed")


def expanded():
    net = policy()
    layer = nn.Linear(9,32)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:,:7].copy_(net[0].weight)
        layer.bias.copy_(net[0].bias)
    net[0] = layer
    return net


def distance(z):
    z = F.normalize(z,dim=-1)
    return float(torch.stack([(z[i]-z[j]).norm(dim=-1) for i,j in ((0,1),(0,2),(1,2))]).mean())


@torch.no_grad()
def signals(m,fb):
    x,y = fb
    body = m[:-1]
    batches = [body(v) for v in x.split(128)]
    guesses = torch.cat([m[-1](z) for z in batches]).argmax(1).view(8,len(y))
    scores = (guesses==y).float().mean(1).tolist()
    start = time.perf_counter()
    dist = distance(torch.cat(batches)[5*len(y):].reshape(3,len(y),-1))
    return scores,dist,time.perf_counter()-start


def grad_norm(m):
    return float(torch.cat([p.grad.flatten() for p in m[-1].parameters()]).norm())


def source(phase,index):
    if phase=="train":
        return "train",index+1 if index%2 else index-1
    if phase=="check":
        return "train",index
    return "eval",SEEDS[(SEEDS.index(index)+1)%len(SEEDS)]


def file(method,phase,index):
    return OUT/f"{method}-{phase}-{index}.pt"


def episode(method,phase,index,net,fb):
    seed = 6100+index if phase=="train" else 6201 if phase=="check" else index
    path = file(method,phase,index)
    states = setup(seed,["student"])
    s = states["student"]
    m = s[0]
    log,_,elapsed = restore(path,seed,states) if path.exists() else ([],[],0.)
    active = method not in ("step","mixed")
    donor = None
    if method in ("donor","swapped"):
        ref = load(file("aligned",*source(phase,index)))
        assert ref["seed"]!=seed and ref["step"]==20
        donor = ref["log"]
    now = time.perf_counter
    overhead = cost = 0.
    if log:
        before = log[-1]["after"]
        pair = log[-1]["next"]
    elif active:
        begin = now()
        if method=="aligned":
            before,d,cost = signals(m,fb)
            pair = [d,0.]
        else:
            before,pair = observe(m,fb),None
        overhead = now()-begin
        elapsed += overhead
    else:
        before,pair = [],None
    for t in range(len(log),20):
        begin = now()
        state = [t/20]+([log[-1]["loss"]/math.log(8) if log else 1.,*before[:5]] if active else [0.]*6)
        if donor is not None:
            state.extend(donor[t]["state"][-2:])
        elif pair is not None:
            state.extend(pair)
        if method=="mixed":
            a,p,k = 5,None,"mixed"
        else:
            a,p = choose("learn" if phase=="train" else "teacher",net,state,log,seed)
            k = LESSONS[a]
        decision = now()-begin
        ids,losses,norms = [],[],[]
        for i in range(t*25,t*25+25):
            plan,x = draw(seed,i,only=k)
            losses.append(update(s,x[k],plan["labels"]))
            if method=="aligned" and t<19:
                tic = now()
                norms.append(grad_norm(m))
                cost += now()-tic
            ids.extend(plan["ids"].tolist())
        tic = now()
        if method=="aligned" and t<19:
            after,d,extra = signals(m,fb)
            pair = [d,math.log1p(np.mean(norms))]
            cost += extra
        else:
            after = observe(m,fb) if active else []
            pair = None
        overhead += now()-tic
        elapsed += now()-begin
        gain = float(np.mean(after[5:])-np.mean(before[5:])) if active else None
        log.append(dict(step=t,action=a,lesson=k,state=state,prob=p,ids=ids,loss=float(np.mean(losses)),
                        before=before,after=after,gain=gain,seconds=elapsed,extra=cost,feedback=overhead,
                        decision=decision,next=pair))
        before = after
        overhead = cost = 0.
        if phase=="eval":
            torch.save(m.state_dict(),path.with_suffix(f".{t+1}.pt"))
        save(path,seed,states,log,[],elapsed)
    return m,log


@lru_cache(None)
def panels():
    return feedback(True),probe()


def train_pair(method,first):
    torch.set_num_threads(4)
    fb,dev = panels()
    net = expanded()
    opt = torch.optim.Adam(net.parameters(),lr=C["teacher_lr"])
    baseline = torch.zeros(20)
    checks = []
    if first>1:
        d = load(file(method,"policy",first-1))
        net.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        baseline,checks = d["baseline"],d["checks"]
    for j in (first,first+1):
        path = file(method,"policy",j)
        if path.exists():
            d = load(path)
            net.load_state_dict(d["net"])
            opt.load_state_dict(d["opt"])
            baseline,checks = d["baseline"],d["checks"]
            continue
        _,log = episode(method,"train",j,net,fb)
        baseline = reinforce(net,opt,log,baseline)
        if j%5==0:
            m,h = episode(method,"check",j,net,fb)
            values = lighting(m,dev)
            checks.append(dict(episode=j,score=float(np.mean(values)),values=values,
                               seconds=h[-1]["seconds"]))
            print(method,j,round(100*np.mean(values),2),"".join(str(r["action"]) for r in h),flush=True)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),baseline=baseline,checks=checks),tmp)
        tmp.replace(path)
    if first==29:
        best = max(checks,key=lambda r:r["score"])
        (OUT/f"{method}-selection.json").write_text(json.dumps(dict(checks=checks,best=best),indent=2))


def learn():
    with ProcessPoolExecutor(max_workers=2) as pool:
        for j in range(1,33,2):
            work = []
            if j<=29:
                work.append(pool.submit(train_pair,"aligned",j))
            if j>1:
                work.append(pool.submit(train_pair,"donor",j-2))
            for job in work:
                job.result()


def selected(method):
    if method=="original":
        return frozen("B")
    if method=="step":
        return step_policy()
    if method=="mixed":
        return None
    if method=="swapped":
        method = "aligned"
    j = json.loads((OUT/f"{method}-selection.json").read_text())["best"]["episode"]
    net = expanded()
    net.load_state_dict(load(file(method,"policy",j))["net"])
    return net.eval()


def screen():
    torch.set_num_threads(4)
    fb = feedback(True)
    nets = {k:selected(k) for k in METHODS}
    def run(k,s):
        _,log = episode(k,"eval",s,nets[k],fb)
        print(s,k,"".join(str(r["action"]) for r in log),round(log[-1]["seconds"],2),flush=True)
    for s in SEEDS:
        run("aligned",s)
    for i,s in enumerate(SEEDS):
        order = METHODS[1:]
        for k in order[2*i:]+order[:2*i]:
            run(k,s)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["learn","screen"])
    assert C["version"]==20
    OUT.mkdir(exist_ok=True)
    if parser.parse_args().mode=="learn":
        learn()
    else:
        screen()
