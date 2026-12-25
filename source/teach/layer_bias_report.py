"""8E. Reproduce 8D and restore selected biases at inference."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .layer_bias import C,OUT,SEEDS,controllers,frozen,features,controls,classify_layers,write
from .learned_bias import classify
from .ablation_report import LEVELS,panel

RESETS = {"reset1":(0,), "reset2":(1,), "reset3":(2,), "reset23":(1,2)}
METHODS = ("single","hybrid",*RESETS,"triple")


def load_weights(net,weights):
    net.load_state_dict({k:torch.tensor(v) for k,v in weights.items()})
    return net.eval()


@torch.inference_mode()
def score():
    previous = json.loads(Path("evidence/8D/weights.json").read_text())
    current = json.loads((OUT/"weights.json").read_text())
    with Path("evidence/8D/scores.csv").open() as f:
        ref = {(int(r["seed"]),int(r["ev"]),int(r["rep"])):int(r["hits"])
               for r in csv.DictReader(f) if r["method"]=="learned"}
    rows,stats = [],[]
    for ev in LEVELS:
        x,y = panel(ev)
        for seed in SEEDS:
            m,state = frozen(seed)
            single = load_weights(controllers(seed),previous[str(seed)])["learned"]
            nets = load_weights(controls(seed),current[str(seed)])
            pred = {k:[] for k in METHODS}
            values = {k:[] for k in nets}
            for b in x.split(128):
                z,s = features(m,b)
                pred["single"].append(classify(m,z,single(s)).argmax(1))
                for k,net in nets.items():
                    a = net(s)
                    values[k].append(a)
                    pred[k].append(classify_layers(m,z,a).argmax(1))
                for k,idx in RESETS.items():
                    a = values["triple"][-1].clone()
                    a[:,list(idx)] = 1.
                    pred[k].append(classify_layers(m,z,a).argmax(1))
            for k,parts in values.items():
                for rep,a in enumerate(torch.cat(parts).split(len(y))):
                    for j,v in enumerate(a.T,1):
                        stats.append(dict(seed=seed,ev=ev,rep=rep,method=k,layer=j,
                                          mean=v.mean().item(),minimum=v.min().item(),maximum=v.max().item()))
            for k,parts in pred.items():
                hits = (torch.cat(parts).reshape(-1,len(y))==y).sum(1).tolist()
                if k=="single":
                    assert hits==[ref[seed,ev,j] for j in range(4)]
                if ev==-16:
                    assert hits[0]==160
                for j,n in enumerate(hits):
                    rows.append(dict(seed=seed,ev=ev,method=k,rep=j,hits=n,total=len(y)))
            assert all(torch.equal(v,state[k]) for k,v in m.state_dict().items())
        print(ev,flush=True)
    write(OUT/"scores.csv",rows)
    write(OUT/"control.csv",stats)
    return rows


def report(rows, methods=METHODS, out=OUT):
    summary,paired = [],[]
    lookup = {(r["method"],r["seed"],r["ev"],r["rep"]):100*r["hits"]/r["total"] for r in rows}
    assert len(lookup)==len(rows)==len(methods)*len(LEVELS)*len(SEEDS)*4
    for condition,reps in (("clean",[0]),("noisy",[1,2,3])):
        for ev in (*LEVELS,"mean"):
            levels = (0,-3,-6) if ev=="mean" else (ev,)
            scores = {}
            for method in methods:
                values = np.array([np.mean([lookup[method,seed,e,j] for e in levels for j in reps])
                                   for seed in SEEDS])
                scores[method] = values
                summary.append(dict(condition=condition,ev=ev,method=method,
                                    **dict(zip(map(str,SEEDS),values)),mean=values.mean()))
            for k in methods[:-1]:
                diff = scores[methods[-1]]-scores[k]
                paired.append(dict(condition=condition,ev=ev,reference=k,
                                   **dict(zip(map(str,SEEDS),diff)),mean=diff.mean()))
    write(out/"summary.csv",summary)
    write(out/"paired.csv",paired)


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    report(score())
