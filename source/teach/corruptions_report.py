"""8G. Score the same development images under four synthetic impairments."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .corruptions import (C,OUT,SEEDS,FAMILIES,CASES,DAY,DARK,base,corrupt,controls,
                          models,features,classify,frozen,tensor,write)
from .layer_bias_report import load_weights

METHODS = ("original","lighting","static","adapted")
CONTRASTS = (("lighting","original"),("adapted","original"),("adapted","static"),
             ("static","original"),("adapted","lighting"))


@torch.inference_mode()
def score():
    old = json.loads(Path("evidence/8F/weights.json").read_text())
    new = json.loads((OUT/"weights.json").read_text())
    with Path("evidence/8F/scores.csv").open() as f:
        ref = {(int(r["seed"]),int(r["ev"])):int(r["hits"]) for r in csv.DictReader(f)
               if r["method"]=="channel" and r["rep"]=="0"}
    scenes = [base("dev",C["panel"],i) for i in range(40)]
    y = torch.from_numpy(np.concatenate([v for _,v in scenes]))
    rows = []
    for case in (DAY,DARK,*CASES):
        x = tensor(np.concatenate([corrupt(rgb,case,C["panel"],i)
                                   for i,(rgb,_) in enumerate(scenes)]))
        for seed in SEEDS:
            m,state = frozen(seed)
            nets = load_weights(models(seed),new[str(seed)])
            nets["lighting"] = load_weights(controls(seed),old[str(seed)])["channel"]
            preds = {k:[] for k in METHODS}
            for b in x.split(128):
                z,s = features(m,b)
                preds["original"].append(m(b).argmax(1))
                for k,net in nets.items():
                    preds[k].append(classify(m,z,net(s)).argmax(1))
            for k,parts in preds.items():
                hits = int((torch.cat(parts)==y).sum())
                if k=="lighting" and case in (DAY,DARK):
                    assert hits==ref[seed,0 if case==DAY else -6]
                rows.append(dict(seed=seed,family=case[0],severity=case[1]+1,method=k,
                                 hits=hits,total=len(y)))
            assert all(torch.equal(v,state[k]) for k,v in m.state_dict().items())
        print(case,flush=True)
    write(OUT/"scores.csv",rows)
    return rows


def report(rows):
    lookup = {(r["seed"],r["family"],r["severity"],r["method"]):100*r["hits"]/r["total"]
              for r in rows}
    assert len(lookup)==len(rows)==len(SEEDS)*len(METHODS)*(len(CASES)+2)
    groups = {"mean":CASES,"day":(DAY,),"dark":(DARK,)}
    groups.update({k:tuple(c for c in CASES if c[0]==k) for k in FAMILIES})
    groups.update({f"{k}{j+1}":((k,j),) for k,j in CASES})
    summary,paired = [],[]
    for label,cases in groups.items():
        values = {}
        for method in METHODS:
            v = np.array([np.mean([lookup[seed,k,j+1,method] for k,j in cases]) for seed in SEEDS])
            values[method] = v
            summary.append(dict(condition=label,method=method,**dict(zip(map(str,SEEDS),v)),mean=v.mean()))
        for a,b in CONTRASTS:
            d = values[a]-values[b]
            paired.append(dict(condition=label,method=a,reference=b,
                               **dict(zip(map(str,SEEDS),d)),mean=d.mean()))
    write(OUT/"summary.csv",summary)
    write(OUT/"paired.csv",paired)


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    report(score())
