"""Experiment 6. Audit each trajectory, evaluate the common panel and pair scores."""
import argparse
import json
from statistics import mean
import numpy as np
import torch
from .replay import (OUT,STEP,C,ROOT,OLD,FRESH,METHODS,filename,load,donor,permutation,
                     setup,choose,progress,step_policy,frozen,policy)
from .teacher import LESSONS
from .pair_train import probe
from .evaluate import panel
from .manifest import IDS
from .retention import write


def audit_teacher():
    net = policy()
    records = []
    selection = json.loads((STEP/"B-selection.json").read_text())
    assert max(selection["checks"],key=lambda r:r["value"])==selection["best"]
    for j in range(1,31):
        for phase in (["train","check"] if j%5==0 else ["train"]):
            d = load(STEP/f"B-{phase}-{j}.pt")
            assert d["step"]==20
            ref = load(ROOT/(f"learn-{6100+j}.pt" if phase=="train" else "check-5.pt"))
            for i,r in enumerate(d["log"]):
                assert r["state"]==[i/20]+[0.]*6 and r["ids"]==ref["log"][i]["ids"]
                a,p = choose("learn" if phase=="train" else "teacher",net,r["state"],d["log"][:i],d["seed"])
                assert a==r["action"] and np.allclose(p,r["prob"])
                assert abs(r["gain"]-(np.mean(r["after"][5:])-np.mean(r["before"][5:])))<1e-7
                records.append(dict(phase=phase,episode=j,seed=d["seed"],block=i,lesson=r["lesson"],
                                    reward=r["gain"],seconds=r["seconds"],
                                    **dict(zip(LESSONS,p))))
            if phase=="train":
                net.load_state_dict(load(STEP/f"B-policy-{j}.pt")["net"])
            else:
                h = np.array(d["metrics"])
                assert abs((h[-1]-h[0]).mean()-selection["checks"][j//5-1]["value"])<1e-6
    write(OUT/"step-training.csv",records)
    (OUT/"step-policy.json").write_text(json.dumps({k:t.tolist() for k,t in step_policy().state_dict().items()}))


@torch.inference_mode()
def scores(m,dev):
    x,y = dev
    values = {}
    for k,z in x.items():
        hit = torch.cat([m(b) for b in z.split(128)]).argmax(1)==y
        values[k] = int(hit.sum())/len(y)
    acc = [values[k] for k in ("day","moderate","dark")]
    return dict(**values,mean=mean(acc),worst=min(acc))


def verify(log,h,start,seed,method,nets):
    assert len(log)==(500-start)//25
    assert sorted(r["source"] for r in log)==list(range(start//25,20))
    if method in ("replay","shuffle"):
        parent = load(filename(h,start,donor(seed),"live"))["log"]
        assert donor(seed)!=seed
        seq = np.arange(start//25,20) if method=="replay" else permutation(seed,start)
        assert [r["source"] for r in log]==list(seq)
        for r in log:
            src = parent[r["source"]-start//25]
            assert all(r[k]==src[k] for k in ("ids","digest","action"))
    for i,r in enumerate(log):
        assert r["t"]==i+start//25 and len(r["ids"])==800
        assert np.isin(r["ids"],IDS["train"]).all()
        if method in nets:
            if method=="step":
                assert r["state"]==[r["t"]/20]+[0.]*6
            a,p = choose("teacher",nets[method],r["state"],log[:i],seed)
            assert a==r["action"] and np.allclose(p,r["prob"])
        if method=="progress":
            assert progress(log[:i])==r["action"]


def evaluate(history):
    xs,y = probe()
    dev = (dict(day=xs[0],moderate=xs[-3],dark=xs[-6],
                familiar=torch.cat([b["familiar"] for b,_ in panel()])),y)
    rows,actions = [],[]
    nets = dict(live=frozen("B"),step=step_policy())
    cases = [(h,start,s) for start in (50,200,400) for h in ("typical","random")
             for s in OLD] if history else [("fresh",0,s) for s in FRESH]
    for h,start,seed in cases:
        m = setup(seed,["student"])["student"][0].eval()
        runs = {k:load(filename(h,start,seed,k)) for k in METHODS}
        budget = min(d["log"][-1]["seconds"] for d in runs.values())
        for k,d in runs.items():
            log = d["log"]
            assert d["seed"]==seed and d["config"]==C
            verify(log,h,start,seed,k,nets)
            info = dict(history=h,start=start,seed=seed,method=k)
            for r in log:
                actions.append(dict(**info,block=r["t"],source=r["source"],lesson=r["lesson"],
                    donor=donor(seed) if k in ("replay","shuffle") else "",
                    digest=r["digest"],loss=r["loss"],gain=r["gain"],seconds=r["seconds"],
                    **dict(zip(LESSONS,r["prob"] or [""]*5)),
                    **{"input"+str(i):v for i,v in enumerate(r["state"] or [""]*7)}))
            m.load_state_dict(d["arms"]["student"][0])
            result = scores(m,dev)
            if not history:
                n = sum(r["seconds"]<=budget for r in log)
                assert n>0
                m.load_state_dict(load(filename(h,start,seed,k).with_suffix(f".{n}.pt")))
                matched = scores(m,dev)
                result.update(seconds=log[-1]["seconds"],budget=budget,matched_steps=25*n,
                              matched_mean=matched["mean"],matched_worst=matched["worst"],
                              feedback=sum(r["feedback"] for r in log))
            rows.append(dict(**info,**result))
        print(h,start,seed,[round(r["mean"]*100,2) for r in rows[-8:]],flush=True)
    tag = "history" if history else "fresh"
    write(OUT/f"{tag}.csv",rows)
    write(OUT/f"{tag}-actions.csv",actions)
    table = []
    paired = []
    for h,start in dict.fromkeys((h,t) for h,t,_ in cases):
        group = [r for r in rows if r["history"]==h and r["start"]==start]
        for k in METHODS:
            r = [v for v in group if v["method"]==k]
            assert len(r)==3
            table.append(dict(history=h,start=start,method=k,
                **{key:round(mean(v[key] for v in r)*(1 if key in ("seconds","budget","matched_steps","feedback") else 100),4)
                   for key in list(r[0])[4:]}))
        for s in (OLD if history else FRESH):
            g = {r["method"]:r for r in group if r["seed"]==s}
            for a,b in [("live",k) for k in METHODS[1:]]+[("replay","shuffle"),("shuffle","uniform")]:
                paired.append(dict(history=h,start=start,seed=s,left=a,right=b,
                    **{key:round(100*(g[a][key]-g[b][key]),4) for key in
                       ("mean","worst","familiar","day","moderate","dark")}))
    write(OUT/f"{tag}-means.csv",table)
    write(OUT/f"{tag}-paired.csv",paired)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["fresh","history"])
    assert C["version"]==20
    torch.set_num_threads(4)
    if parser.parse_args().mode=="fresh":
        audit_teacher()
        evaluate(False)
    else:
        evaluate(True)
