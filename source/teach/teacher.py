"""Experiment 5. Policy learning on fresh CNN students."""
import argparse
import json
import math
import time
import numpy as np
import torch
from torch import nn
from .manifest import C,IDS,ROOT
from .train import setup,update,restore,save
from .render import mask,surface,encode
from .evaluate import tensor,panel,evaluate
from .fork import LESSONS,draw,pools_for_scene
from .pair_train import probe,accuracy

N = 20


def feedback(multilight=False):
    ids = IDS["feedback"][:,:8].T.ravel()
    rng = np.random.default_rng(C["feedback"])
    n = len(ids)
    y = ids//200
    wrong = (y+rng.integers(1,8,n))%8
    p = dict(ids=ids,labels=y,wrong=wrong,typical=np.where(rng.random(n)<.9,y,wrong),
             tile_seed=rng.integers(2**62),stops=rng.uniform(-2,2,n))
    masks = np.stack([mask(i,v) for i,v in zip(ids,rng.uniform(-1,1,(n,4)))])
    alpha = masks[...,None].astype("f")/255
    bg = .003+.009*rng.random((n,1,1,3),dtype="f")+.003*rng.random(alpha.shape,dtype="f")
    _,pools = pools_for_scene((p,masks,alpha,bg),C["feedback"],0)
    raw = bg*(1-alpha)+alpha*surface(rng.integers(8,size=n),rng.integers(2**62))
    reward = np.concatenate([encode(raw*(2.**ev)) for ev in (C["lighting"] if multilight else [0])])
    return tensor(np.concatenate([pools[k] for k in LESSONS]+[reward])),torch.from_numpy(y)


@torch.no_grad()
def observe(model,data):
    x,y = data
    pred = torch.cat([model(b) for b in x.split(128)]).argmax(1).view(-1,len(y))
    return (pred==y).float().mean(1).tolist()


def policy():
    torch.manual_seed(C["policy"])
    return nn.Sequential(nn.Linear(7,32),nn.ReLU(),nn.Linear(32,5))


def progress(log):
    if len(log)<5:
        return len(log)
    last = np.zeros(5,int)
    gains = [None]*5
    for t,r in enumerate(log):
        a = r["action"]
        last[a] = t
        gains[a] = r["gain"] if gains[a] is None else .5*(gains[a]+r["gain"])
    if len(log)-last.min()>=10:
        return int(last.argmin())
    return int(np.argmax(gains))


def probabilities(net,x,explore):
    p = net(x).softmax(-1)
    return (1-C["epsilon"])*p+C["epsilon"]/5 if explore else p


def choose(method,net,state,log,seed):
    rng = np.random.default_rng([seed,len(log),5103])
    if method=="progress":
        return progress(log),None
    if method=="random":
        return int(rng.integers(5)),[.2]*5
    if method in (*LESSONS,"mixed"):
        return (*LESSONS,"mixed").index(method),None
    with torch.no_grad():
        p = probabilities(net,torch.tensor(state),method=="learn").double().numpy()
    p /= p.sum()
    a = rng.choice(5,p=p) if method=="learn" else p.argmax()
    return int(a),p.tolist()


def run(method,seed,fb,net=None,tag=None):
    name = tag or f"{method}-{seed}"
    path = ROOT/f"{name}.pt"
    states = setup(seed,["student"])
    s = states["student"]
    log,_,elapsed = restore(path,seed,states) if path.exists() else ([],[],0)
    clock = time.perf_counter
    active = method in ("teacher","initial","learn","progress")
    start = clock()
    scores = log[-1]["after"] if log else (observe(s[0],fb) if active else [0.]*6)
    feedback_time = clock()-start
    for t in range(len(log),N):
        state = [t/N,log[-1]["loss"]/math.log(8) if t else 1.,*scores[:5]]
        tic = clock()
        a,probs = choose(method,net,state,log,seed)
        decision = clock()-tic
        losses,ids = [],[]
        k = (*LESSONS,"mixed")[a]
        for i in range(25*t,25*t+25):
            plan,pools = draw(seed,i)
            losses.append(update(s,pools[k],plan["labels"]))
            ids.extend(plan["ids"].tolist())
        tic = clock()
        after = observe(s[0],fb) if active else scores
        feedback_time += clock()-tic
        elapsed += clock()-start
        log.append(dict(t=t,state=state,action=a,lesson=k,prob=probs,loss=float(np.mean(losses)),
                        before=scores,after=after,gain=after[-1]-scores[-1],ids=ids,
                        seconds=elapsed,feedback_time=feedback_time,decision=decision))
        scores = after
        if method!="learn" and not name.startswith("check"):
            torch.save(s[0].state_dict(),ROOT/f"{name}-block-{t+1}.pt")
        save(path,seed,states,log,[],elapsed)
        start = clock()
        feedback_time = 0.
    records = [{k:v for k,v in r.items() if k!="ids"} for r in log]
    (ROOT/f"{name}.json").write_text(json.dumps(records))
    print(name,round(elapsed,2),[r["action"] for r in log],round(scores[-1],3),flush=True)
    return s[0],log


def reinforce(net,opt,log,baseline):
    states = torch.tensor([r["state"] for r in log])
    actions = torch.tensor([r["action"] for r in log])
    gains = torch.tensor([r["gain"] for r in log])
    returns = gains.flip(0).cumsum(0).flip(0)
    assert abs(returns[0].item()-(log[-1]["after"][-1]-log[0]["before"][-1]))<1e-6
    probs = probabilities(net,states,True)
    assert np.allclose(probs.detach().numpy(),[r["prob"] for r in log],atol=1e-6)
    loss = -(probs[torch.arange(len(actions)),actions].log()*(returns-baseline)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return .9*baseline+.1*returns,float(loss.detach())


def learn(fb,end):
    net = policy()
    opt = torch.optim.Adam(net.parameters(),lr=C["teacher_lr"])
    baseline = torch.zeros(N)
    checks = []
    dev = probe()
    for j in range(1,end+1):
        path = ROOT/f"policy-{j}.pt"
        if path.exists():
            d = torch.load(path,weights_only=False)
            net.load_state_dict(d["net"])
            opt.load_state_dict(d["opt"])
            baseline,checks = d["baseline"],d["checks"]
            continue
        _,log = run("learn",6100+j,fb,net)
        tic = time.perf_counter()
        baseline,loss = reinforce(net,opt,log,baseline)
        seconds = time.perf_counter()-tic
        if j%5==0:
            m,history = run("teacher",C["check_seed"],fb,net,tag=f"check-{j}")
            score = accuracy(m,dev)["0"]
            checks.append(dict(episode=j,score=score,seconds=history[-1]["seconds"]))
            print(checks[-1],flush=True)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),baseline=baseline,
                        checks=checks,loss=loss,seconds=seconds),tmp)
        tmp.replace(path)
    if end==C["episodes"]:
        best = max(checks,key=lambda r:r["score"])
        (ROOT/"selection.json").write_text(json.dumps(dict(checks=checks,best=best),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["progress","pilot","learn","screen"])
    args = parser.parse_args()
    assert C["version"]==20 and C["steps"]==N*C["lesson"]==500
    torch.set_num_threads(4)
    fb = feedback()
    if args.mode=="progress":
        for s in C["seeds"]:
            run("progress",s,fb)
    elif args.mode=="screen":
        j = json.loads((ROOT/"selection.json").read_text())["best"]["episode"]
        learned = policy()
        learned.load_state_dict(torch.load(ROOT/f"policy-{j}.pt",weights_only=False)["net"])
        for s in C["seeds"]:
            for method in ("teacher","mixed","conflict","random","ordinary","initial"):
                run(method,s,fb,learned if method=="teacher" else policy())
    else:
        learn(fb,6 if args.mode=="pilot" else C["episodes"])
