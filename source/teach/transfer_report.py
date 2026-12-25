"""Experiment 8. Verify paired runs and export seed and outline results."""
import json
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from .transfer import C,OUT,SEEDS,METHODS,LESSONS,load,initialize,filename,choose,frozen
from .manifest import IDS,plan
from .pair_train import probe
from .evaluate import panel
from .retention import write


def audit(arch,method,seed,net,donor,records):
    d = load(filename(arch,seed,method))
    log = d["log"]
    assert d["seed"]==seed and d["step"]==len(log)==20 and d["config"]==C
    for t,r in enumerate(log):
        ids = np.concatenate([plan("train",seed,i)["ids"] for i in range(t*25,t*25+25)])
        assert np.array_equal(ids,r["ids"]) and np.isin(ids,IDS["train"]).all()
        if method=="replay":
            assert all(donor[t][k]==r[k] for k in ("action","digest","ids"))
        else:
            a,probs = choose("random" if method=="uniform" else method,net,r["state"],log[:t],seed)
            assert a==r["action"]
            if probs is not None:
                assert np.allclose(probs,r["prob"],atol=1e-6)
        if r["before"]:
            assert t==0 or r["before"]==log[t-1]["after"]
            assert r["state"][2:]==r["before"][:5]
            assert abs(r["gain"]-np.mean(np.subtract(r["after"][5:],r["before"][5:])))<1e-7
        records.append(dict(arch=arch,seed=seed,method=method,block=t,lesson=r["lesson"],
             loss=r["loss"],seconds=r["seconds"],feedback=r["feedback"],decision=r["decision"],
             gain=r["gain"],digest=r["digest"],**dict(zip(LESSONS,r["prob"] or [""]*5)),
             **{"input"+str(i):v for i,v in enumerate(r["state"] or [""]*7)}))
    return d


def development():
    xs,y = probe()
    data = list(panel())
    views = dict(day=xs[0],moderate=xs[-3],dark=xs[-6])
    for key in ("familiar","wrong","silhouette"):
        views[key] = torch.cat([x[key] for x,b in data])
    assert np.array_equal(np.concatenate([b["labels"] for x,b in data]),y.numpy())
    wrong = torch.from_numpy(np.concatenate([b["families"]["wrong"] for x,b in data]))
    return views,y,wrong


@torch.inference_mode()
def score(model,dev,full=False):
    views,y,wrong = dev
    hits = {}
    for k,x in views.items():
        if not full and k not in ("day","moderate","dark"):
            continue
        pred = torch.cat([model(b) for b in x.split(128)]).argmax(1)
        if k=="wrong":
            hits["shape"] = pred==y
            hits["texture"] = pred==wrong
            hits["other"] = (pred!=y)&(pred!=wrong)
        else:
            hits[k] = pred==y
    scores = {k:float(x.sum())/len(y) for k,x in hits.items()}
    lighting = [scores[k] for k in ("day","moderate","dark")]
    scores.update(mean=mean(lighting),worst=min(lighting))
    return scores,hits


def report():
    net = frozen("B")
    reference = json.loads(Path("evidence/5A/frozen.json").read_text())["B"]
    assert all(torch.equal(v,torch.tensor(reference[k])) for k,v in net.state_dict().items())
    dev = development()
    rows,actions,paired,curves,objects = [],[],[],[],[]
    for seed in SEEDS:
        donor = None
        for arch,methods in METHODS.items():
            model = initialize(arch,seed)["student"][0].eval()
            nparams = sum(p.numel() for p in model.parameters())
            runs = {k:audit(arch,k,seed,net,donor,actions) for k in methods}
            if arch=="cnn":
                donor = runs["live"]["log"]
                fixed = {k:[r["digest"] for r in runs[k]["log"]] for k in ("uniform","mixed")}
            else:
                for k,checks in fixed.items():
                    assert [r["digest"] for r in runs[k]["log"]]==checks
            budget = min(d["elapsed"] for d in runs.values())
            for k,d in runs.items():
                log = d["log"]
                n = sum(r["seconds"]<=budget for r in log)
                assert n>0
                info = dict(arch=arch,seed=seed,method=k)
                for t in sorted({4,8,12,16,20,n}):
                    state = load(filename(arch,seed,k).with_suffix(f".{t}.pt"))
                    model.load_state_dict(state)
                    res,hits = score(model,dev,t==20)
                    curves.append(dict(**info,step=t*25,seconds=log[t-1]["seconds"],
                                       **{m:res[m] for m in ("day","moderate","dark","mean","worst")}))
                    if t==n:
                        timed = res
                assert all(torch.equal(v,state[name]) for name,v in d["arms"]["student"][0].items())
                outline = {m:x.reshape(-1,8).sum(1).tolist() for m,x in hits.items()}
                for i,identity in enumerate(IDS["dev"].T.ravel()):
                    objects.append(dict(**info,identity=identity,**{m:v[i] for m,v in outline.items()}))
                rows.append(dict(**info,**res,seconds=d["elapsed"],budget=budget,matched_steps=25*n,
                                 matched_mean=timed["mean"],matched_worst=timed["worst"],
                                 feedback=sum(r["feedback"] for r in log),params=nparams,
                                 choices="".join(str(r["action"]) for r in log)))
                print(arch,seed,k,round(res["mean"]*100,2),flush=True)
            g = {r["method"]:r for r in rows if r["arch"]==arch and r["seed"]==seed}
            for k in methods[1:]:
                paired.append(dict(arch=arch,seed=seed,control=k,
                    **{m:round(100*(g["live"][m]-g[k][m]),4) for m in
                       ("mean","day","moderate","dark","worst","familiar","matched_mean")}))
    summary = []
    for arch,methods in METHODS.items():
        for k in methods:
            group = [r for r in rows if r["arch"]==arch and r["method"]==k]
            summary.append(dict(arch=arch,method=k,**{m:round(mean(r[m] for r in group)*
                  (1 if m in ("seconds","budget","matched_steps","feedback","params") else 100),4)
                  for m in list(rows[0])[3:-1]}))
    for name,values in (("summary",summary),("runs",rows),("paired",paired),("actions",actions),
                        ("curves",curves),("outlines",objects)):
        write(OUT/f"{name}.csv",values)


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    report()
