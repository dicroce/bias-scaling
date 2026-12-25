"""5A. Matched policy training and serial evaluation."""
import time
import math
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .teacher import (C, ROOT, LESSONS, N, policy, feedback, observe, choose,
                      setup, update, save, restore, draw, probe, accuracy)
from .rewards import OUT, METHODS, costs, reward


def lighting(m,dev):
    values = accuracy(m,dev)
    return [values[str(k)] for k in C["lighting"]]


def episode(path,kind,seed,net,fb,cost,dev=None,train=False,step_only=False):
    states = setup(seed,["student"])
    s = states["student"]
    active = len(kind)==1
    log,history,elapsed = restore(path,seed,states) if path.exists() else ([],[],0.)
    if not history and dev is not None:
        history.append(lighting(s[0],dev))
    now = time.perf_counter
    tick = now()
    before = log[-1]["after"] if log else (observe(s[0],fb) if active else [0.]*8)
    overhead = now()-tick
    elapsed += overhead
    for t in range(len(log),N):
        tick = now()
        state = [t/N,log[-1]["loss"]/math.log(8) if t else 1.,*before[:5]]
        if step_only:
            state = [t/N]+[0.]*6
        if active:
            a,p = choose("learn" if train else "teacher",net,state,log,seed)
            k = LESSONS[a]
        else:
            k,p = kind,None
            a = (*LESSONS,"mixed").index(k)
        decision = now()-tick
        ids,losses = [],[]
        for i in range(25*t,25*t+25):
            plan,images = draw(seed,i,only=k)
            losses.append(update(s,images[k],plan["labels"]))
            ids.extend(plan["ids"].tolist())
        tic = now()
        after = observe(s[0],fb) if active else before
        overhead += now()-tic
        elapsed += now()-tick
        gain = reward(kind,before[5:],after[5:],a,cost) if active else 0.
        log.append(dict(step=t,lesson=k,action=a,prob=p,state=state,ids=ids,
                        loss=float(np.mean(losses)),before=before,after=after,gain=gain,
                        seconds=elapsed,overhead=overhead,decision=decision))
        overhead = 0.
        before = after
        if dev is not None:
            history.append(lighting(s[0],dev))
        save(path,seed,states,log,history,elapsed)
    return log,history


def reinforce(net,opt,log,baseline):
    x = torch.tensor([r["state"] for r in log])
    y = torch.tensor([r["action"] for r in log])
    gains = torch.tensor([r["gain"] for r in log])
    returns = gains.flip(0).cumsum(0).flip(0)
    from .teacher import probabilities
    p = probabilities(net,x,True)
    assert np.allclose(p.detach().numpy(),[r["prob"] for r in log],atol=1e-6)
    loss = -(p[torch.arange(N),y].log()*(returns-baseline)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return .9*baseline+.1*returns


def learn(kind,*,step_only=False,folder=OUT):
    torch.set_num_threads(4)
    net = policy()
    opt = torch.optim.Adam(net.parameters(),lr=C["teacher_lr"])
    baseline = torch.zeros(N)
    fb = feedback(True)
    cost = costs()
    checks = []
    dev = probe()
    for j in range(1,31):
        path = folder/f"{kind}-policy-{j}.pt"
        if path.exists():
            d = torch.load(path,weights_only=False)
            assert d["cost"]==cost
            net.load_state_dict(d["net"])
            opt.load_state_dict(d["opt"])
            baseline,checks = d["baseline"],d["checks"]
            continue
        log,_ = episode(folder/f"{kind}-train-{j}.pt",kind,6100+j,net,fb,cost,train=True,step_only=step_only)
        baseline = reinforce(net,opt,log,baseline)
        if j%5==0:
            check,h = episode(folder/f"{kind}-check-{j}.pt",kind,6201,net,fb,cost,dev,step_only=step_only)
            val = sum(reward(kind,h[i],h[i+1],r["action"],cost) for i,r in enumerate(check))
            checks.append(dict(episode=j,value=val,final=h[-1],seconds=check[-1]["seconds"]))
            print(kind,j,[round(100*v,2) for v in h[-1]],"".join(str(r["action"]) for r in check),flush=True)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),checks=checks,
                        baseline=baseline,cost=cost),tmp)
        tmp.replace(path)
    best = max(checks,key=lambda r:r["value"])
    (folder/f"{kind}-selection.json").write_text(json.dumps(dict(checks=checks,best=best),indent=2))


def frozen(k):
    if len(k)>1:
        return None
    root = ROOT if k=="A" else OUT
    prefix = "" if k=="A" else k+"-"
    j = json.loads((root/f"{prefix}selection.json").read_text())["best"]["episode"]
    net = policy()
    net.load_state_dict(torch.load(root/f"{prefix}policy-{j}.pt",weights_only=False)["net"])
    return net.eval()


def screen():
    torch.set_num_threads(4)
    fb,dev,cost = feedback(True),probe(),costs()
    nets = {k:frozen(k) for k in METHODS}
    for i,seed in enumerate(C["seeds"]):
        for k in METHODS[3*i:]+METHODS[:3*i]:
            log,h = episode(OUT/f"{k}-eval-{seed}.pt",k,seed,nets[k],fb,cost,dev)
            print(seed,k,[round(100*v,2) for v in h[-1]],"".join(str(r["action"]) for r in log),flush=True)


if __name__=="__main__":
    assert C["version"]==20 and C["steps"]==N*25
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["learn","screen"])
    args = parser.parse_args()
    if args.mode=="learn":
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(learn,"BCDE"))
    else:
        screen()
