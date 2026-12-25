"""7. Verify aligned and donor observations and summarize paired outcomes."""
import json
from statistics import mean
import numpy as np
import torch
from .signals import (C,ROOT,OUT,SEEDS,METHODS,expanded,selected,source,file,load,
                      choose,setup,probe,LESSONS,signals,feedback)
from .retention import write
from .replay_report import scores
from .evaluate import panel
from .manifest import plan


def audit(method,phase,j,net,records):
    d = load(file(method,phase,j))
    log,seed = d["log"],d["seed"]
    expected = (6100+j if phase=="train" else 6201 if phase=="check" else j)
    assert seed==expected and d["config"]==C and d["step"]==len(log)==20
    donor = None
    if method in ("donor","swapped"):
        donor = load(file("aligned",*source(phase,j)))
        assert donor["seed"]!=seed
    if phase!="eval":
        ref = load(ROOT.parent/"v21"/f"B-{phase}-{j}.pt")["log"]
    for i,r in enumerate(log):
        assert r["step"]==i
        if phase=="eval":
            ids = np.concatenate([plan("train",seed,t)["ids"] for t in range(i*25,i*25+25)])
            assert np.array_equal(ids,r["ids"])
        else:
            assert r["ids"]==ref[i]["ids"]
            if j==1:
                assert all(r[k]==ref[i][k] for k in ("action","loss","after"))
        if method not in ("mixed","step"):
            assert r["before"]==(log[i-1]["after"] if i else log[0]["before"])
            assert r["state"][2:7]==r["before"][:5]
            assert abs(r["gain"]-np.mean(np.subtract(r["after"][5:],r["before"][5:])))<1e-7
        if method=="aligned":
            assert 0<=r["state"][7]<=2 and r["state"][8]>=0
            if i:
                assert r["state"][-2:]==log[i-1]["next"]
            else:
                assert r["state"][8]==0
        if donor:
            assert r["state"][-2:]==donor["log"][i]["state"][-2:]
        if net is not None:
            a,p = choose("learn" if phase=="train" else "teacher",net,r["state"],log[:i],seed)
            assert a==r["action"] and np.allclose(p,r["prob"],atol=1e-6)
        else:
            assert r["lesson"]=="mixed"
        records.append(dict(method=method,phase=phase,index=j,seed=seed,
            donor=donor["seed"] if donor else "",block=i,lesson=r["lesson"],loss=r["loss"],
            gain=r["gain"],seconds=r["seconds"],feedback=r["feedback"],extra=r["extra"],
            decision=r["decision"],**dict(zip(LESSONS,r["prob"] or [""]*5)),
            **{"input"+str(q):v for q,v in enumerate(r["state"]+[""]*(9-len(r["state"])))},
            **{"score"+str(q):v for q,v in enumerate(r["after"] or [""]*8)}))
    return d


def training():
    records = []
    for method in ("aligned","donor"):
        net = expanded()
        checks = json.loads((OUT/f"{method}-selection.json").read_text())
        for j in range(1,31):
            audit(method,"train",j,net,records)
            net.load_state_dict(load(file(method,"policy",j))["net"])
            if j%5==0:
                audit(method,"check",j,net,records)
        assert max(checks["checks"],key=lambda r:r["score"])==checks["best"]
    write(OUT/"training.csv",records)
    print("Training and selection decisions verified",len(records))


def counterfactual(net,seed,log):
    other = load(file("aligned","eval",source("eval",seed)[1]))["log"]
    rows = []
    for i,r in enumerate(log):
        for name,indices in dict(distance=[7],gradient=[8],both=[7,8]).items():
            state = r["state"].copy()
            for k in indices:
                state[k] = other[i]["state"][k]
            a,p = choose("teacher",net,state,log[:i],seed)
            rows.append(dict(seed=seed,block=i,change=name,original=r["lesson"],
                       replacement=LESSONS[a],flipped=int(a!=r["action"]),
                       total_variation=float(np.abs(np.subtract(p,r["prob"])).sum()/2)))
    return rows


def evaluate():
    xs,y = probe()
    dev = dict(day=xs[0],moderate=xs[-3],dark=xs[-6],
               familiar=torch.cat([b["familiar"] for b,_ in panel()])),y
    nets = {k:selected(k) for k in METHODS}
    (OUT/"frozen.json").write_text(json.dumps({k:{n:v.tolist() for n,v in nets[k].state_dict().items()}
                                            for k in ("aligned","donor")},indent=2))
    actions,rows,paired,flips,weights = [],[],[],[],[]
    for seed in SEEDS:
        runs = {k:audit(k,"eval",seed,nets[k],actions) for k in METHODS}
        aligned = runs["aligned"]["log"]
        flips.extend(counterfactual(nets["aligned"],seed,aligned))
        for t in range(1,21):
            a,b = [load(file(k,"eval",seed).with_suffix(f".{t}.pt")) for k in ("aligned","swapped")]
            same = all(torch.equal(v,b[key]) for key,v in a.items())
            weights.append(dict(seed=seed,block=t,all_equal=same))
        budget = min(d["elapsed"] for d in runs.values())
        m = setup(seed,["student"])["student"][0].eval()
        for k,d in runs.items():
            log = d["log"]
            m.load_state_dict(d["arms"]["student"][0])
            result = scores(m,dev)
            n = sum(r["seconds"]<=budget for r in log)
            assert n>=1
            m.load_state_dict(load(file(k,"eval",seed).with_suffix(f".{n}.pt")))
            timed = scores(m,dev)
            rows.append(dict(method=k,seed=seed,**result,seconds=d["elapsed"],budget=budget,
                matched_steps=25*n,matched_mean=timed["mean"],matched_worst=timed["worst"],
                feedback=sum(r["feedback"] for r in log),signal_cost=sum(r["extra"] for r in log),
                decision=sum(r["decision"] for r in log),
                changed_blocks=sum(r["action"]!=z["action"] for r,z in zip(log,aligned)),
                choices="".join(str(r["action"]) for r in log)))
        g = {r["method"]:r for r in rows if r["seed"]==seed}
        for k in METHODS[1:]:
            paired.append(dict(seed=seed,control=k,**{metric:round(100*(g["aligned"][metric]-g[k][metric]),4)
                         for metric in ("mean","worst","day","moderate","dark","familiar","matched_mean")}))
        print(seed,[(k,round(g[k]["mean"]*100,2)) for k in METHODS],flush=True)
    summary = []
    for k in METHODS:
        g = [r for r in rows if r["method"]==k]
        summary.append(dict(method=k,**{a:round(mean(r[a] for r in g)*
            (100 if a in ("day","moderate","dark","mean","worst","familiar","matched_mean","matched_worst") else 1),5)
            for a in list(g[0])[2:-1]}))
    for name,values in (("summary",summary),("actions",actions),("screen",rows),("paired",paired),("swaps",flips),("weights",weights)):
        write(OUT/f"{name}.csv",values)


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    training()
    evaluate()
