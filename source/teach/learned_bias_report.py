"""8D. Evaluate only after controller fitting is complete."""
import csv
from pathlib import Path
import numpy as np
import torch
from .learned_bias import C,OUT,SEEDS,controllers,frozen,features,classify,write
from .ablation_report import panel,LEVELS
from .adaptive_bias import dynamic
from .bias_sweep import predict

METHODS = ("original","quarter","dynamic","constant","learned")


@torch.inference_mode()
def score():
    with Path("evidence/8C/scores.csv").open() as f:
        ref = {(int(r["seed"]),int(r["ev"]),r["method"],int(r["rep"])):int(r["hits"])
               for r in csv.DictReader(f)}
    scores,control = [],[]
    for ev in LEVELS:
        x,y = panel(ev)
        for seed in SEEDS:
            m,state = frozen(seed)
            before = controllers(seed).eval()
            nets = controllers(seed).eval()
            nets.load_state_dict(torch.load(OUT/f"control-{seed}.pt",weights_only=True))
            pred = {k:[] for k in METHODS}
            alphas = {k:[] for k in ("initial","learned","constant","dynamic")}
            for b in x.split(128):
                z,s = features(m,b)
                alphas["initial"].append(before["learned"](s).flatten())
                for k,net in nets.items():
                    a = net(s)
                    alphas[k].append(a.flatten())
                    pred[k].append(classify(m,z,a).argmax(1))
                logits,a = dynamic(m,b)
                alphas["dynamic"].append(a)
                pred["dynamic"].append(logits.argmax(1))
                pred["original"].append(m(b).argmax(1))
                pred["quarter"].append(predict(m,b,.25))
            for k,parts in alphas.items():
                for j,a in enumerate(torch.cat(parts).split(len(y))):
                    control.append(dict(seed=seed,ev=ev,method=k,rep=j,mean=a.mean().item(),
                                        minimum=a.min().item(),maximum=a.max().item()))
            for k,parts in pred.items():
                hits = (torch.cat(parts).reshape(-1,len(y))==y).sum(1).tolist()
                if k in ("original","quarter","dynamic"):
                    assert hits==[ref[seed,ev,k,j] for j in range(4)]
                if ev==-16:
                    assert hits[0]==len(y)//8
                for j,n in enumerate(hits):
                    scores.append(dict(seed=seed,ev=ev,method=k,rep=j,hits=n,total=len(y)))
            assert all(torch.equal(v,state[k]) for k,v in m.state_dict().items())
        print(ev,flush=True)
    write(OUT/"scores.csv",scores)
    write(OUT/"control.csv",control)
    return scores


def report(rows):
    summary,paired = [],[]
    for cond,reps in (("clean",[0]),("noisy",[1,2,3])):
        for ev in (*LEVELS,"mean"):
            levels = (0,-3,-6) if ev=="mean" else (ev,)
            scores = {}
            for method in METHODS:
                vals = []
                for seed in SEEDS:
                    subset = [r for r in rows if r["seed"]==seed and r["ev"] in levels
                              and r["method"]==method and r["rep"] in reps]
                    assert len(subset)==len(levels)*len(reps)
                    vals.append(100*sum(r["hits"] for r in subset)/sum(r["total"] for r in subset))
                scores[method] = np.array(vals)
                summary.append(dict(condition=cond,ev=ev,method=method,
                                    **dict(zip(map(str,SEEDS),vals)),mean=np.mean(vals)))
            for k in METHODS[:-1]:
                diff = scores["learned"]-scores[k]
                paired.append(dict(condition=cond,ev=ev,reference=k,
                                   **dict(zip(map(str,SEEDS),diff)),mean=diff.mean()))
    write(OUT/"summary.csv",summary)
    write(OUT/"paired.csv",paired)


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    report(score())
