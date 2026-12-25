"""Audit reward runs and export the paper's development tables."""
import csv
import json
import numpy as np
import torch
from .objectives import OUT,ROOT,C,METHODS,N,LESSONS,costs,reward,policy,frozen
from .teacher import choose
from .retention import write


def checkpoint(path):
    return torch.load(path,weights_only=False,map_location="cpu")


def reference(seed):
    prefix = "learn" if 6101<=seed<=6130 else "teacher"
    tag = f"{prefix}-{seed}" if seed!=6201 else "check-5"
    return checkpoint(ROOT/f"{tag}.pt")["log"]


def inspect(k,phase,j,seed,net,ref,cost,actions):
    d = checkpoint(OUT/f"{k}-{phase}-{j}.pt")
    log,dev = d["log"],d["metrics"]
    assert d["config"]==C and d["step"]==N and d["seed"]==seed
    assert len(dev)==(0 if phase=="train" else 21)
    for i,r in enumerate(log):
        assert r["ids"]==ref[i]["ids"] and r["step"]==i
        assert i==0 or r["before"]==log[i-1]["after"]
        if net is not None:
            a,p = choose("learn" if phase=="train" else "teacher",net,r["state"],log[:i],seed)
            assert a==r["action"] and np.allclose(p,r["prob"],atol=1e-6)
            assert r["gain"]==reward(k,r["before"][5:],r["after"][5:],a,cost)
            if k=="A" or (phase=="train" and j==1):
                assert a==ref[i]["action"] and r["loss"]==ref[i]["loss"]
                assert r["after"][:6]==ref[i]["after"]
        else:
            assert r["lesson"]==k
        actions.append(dict(method=k,phase=phase,run=j,seed=seed,block=i+1,
                     lesson=r["lesson"],loss=r["loss"],elapsed=r["seconds"],
                     reward=r["gain"] if net else "",
                     **{"p_"+name:v for name,v in zip(LESSONS,r["prob"] or [""]*5)},
                     **{"state_"+str(q):v if net else "" for q,v in enumerate(r["state"])},
                     **{"start_"+str(q):v if net else "" for q,v in enumerate(r["before"][5:])},
                     **{"end_"+str(q):v if net else "" for q,v in enumerate(r["after"][5:])}))
    return log,np.array(dev)


def audit_learning(cost):
    actions,checks,train = [],[],[]
    refs = {s:reference(s) for s in [*range(6101,6131),6201]}
    for k in "BCDE":
        net = policy()
        selection = json.loads((OUT/f"{k}-selection.json").read_text())
        assert max(selection["checks"],key=lambda v:v["value"])==selection["best"]
        for j in range(1,31):
            log,_ = inspect(k,"train",j,6100+j,net,refs[6100+j],cost,actions)
            net.load_state_dict(checkpoint(OUT/f"{k}-policy-{j}.pt")["net"])
            train.append(dict(method=k,episode=j,seconds=log[-1]["seconds"],
                         total=sum(r["gain"] for r in log),zero=sum(r["gain"]==0 for r in log),
                         **{name:sum(r["lesson"]==name for r in log) for name in LESSONS}))
            if j%5==0:
                log,h = inspect(k,"check",j,6201,net,refs[6201],cost,actions)
                value = sum(reward(k,h[i],h[i+1],r["action"],cost) for i,r in enumerate(log))
                assert abs(value-selection["checks"][j//5-1]["value"])<1e-7
                checks.append(dict(method=k,episode=j,value=value,selected=int(j==selection["best"]["episode"]),
                              day=h[-1,0],moderate=h[-1,1],dark=h[-1,2],seconds=log[-1]["seconds"],
                              choices="".join(str(r["action"]) for r in log)))
    write(OUT/"training.csv",train)
    write(OUT/"checks.csv",checks)
    write(OUT/"training-actions.csv",actions)
    print("Verified training and selection",len(actions),"decisions")


def outcomes(h):
    last = h[-1]
    return dict(day=last[0],moderate=last[1],dark=last[2],mean=last.mean(),worst=last.min(),
                drops=np.maximum(-np.diff(h,axis=0),0).mean(axis=1).sum())


def audit_screen(cost):
    rows,actions,curves,paired = [],[],[],[]
    nets = {k:frozen(k) for k in METHODS}
    (OUT/"frozen.json").write_text(json.dumps({k:{name:w.tolist() for name,w in net.state_dict().items()}
                                              for k,net in nets.items() if net},indent=2))
    for seed in C["seeds"]:
        ref = reference(seed)
        data = {k:inspect(k,"eval",seed,seed,nets[k],ref,cost,actions) for k in METHODS}
        budget = min(log[-1]["seconds"] for log,_ in data.values())
        for k,(log,h) in data.items():
            assert np.array_equal(h[0],data["A"][1][0])
            n = sum(r["seconds"]<=budget for r in log)
            for i,v in enumerate(h):
                curves.append(dict(method=k,seed=seed,step=i*25,day=v[0],moderate=v[1],dark=v[2],
                                   elapsed=log[i-1]["seconds"] if i else 0.))
            for control in ("A","mixed"):
                paired.append(dict(seed=seed,method=k,control=control,
                                   **{m:float(v-outcomes(data[control][1])[m])
                                      for m,v in outcomes(h).items()}))
            rows.append(dict(method=k,seed=seed,**outcomes(h),seconds=log[-1]["seconds"],
                        feedback=sum(r["overhead"] for r in log),decision=sum(r["decision"] for r in log),
                        budget=budget,matched_steps=25*n,matched_mean=h[n].mean(),matched_worst=h[n].min(),
                        mean_gain_per_second=(h[-1].mean()-h[0].mean())/log[-1]["seconds"],
                        choices="".join(str(r["action"]) for r in log)))
        assert np.array_equal(data["A"][1],data["conflict"][1])
    summary = []
    for k in METHODS:
        group = [r for r in rows if r["method"]==k]
        summary.append(dict(method=k,**{m:round(float(np.mean([r[m] for r in group]))*
                (1 if m in ("seconds","feedback","decision","budget","matched_steps") else 100),4)
                for m in list(rows[0])[2:-1]},sequences=len(set(r["choices"] for r in group))))
    write(OUT/"summary.csv",summary)
    write(OUT/"screen.csv",rows)
    write(OUT/"paired.csv",paired)
    write(OUT/"curves.csv",curves)
    write(OUT/"actions.csv",actions)
    print("Verified screen",len(actions),"decisions")


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    audit_learning(costs())
    audit_screen(costs())
