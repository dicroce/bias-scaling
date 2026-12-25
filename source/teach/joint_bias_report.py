"""8G.2. Evaluate the joint controllers and both archived specialists."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .joint_bias import (C,OUT,SEEDS,KINDS,FAMILIES,CASES,LIGHTS,DIM,base,render,
                         frozen,tensor,features,controls,models,classify,write)
from .corruptions import models as impairment
from .layer_bias_report import load_weights

METHODS = ("original","lighting","adapted",*KINDS)


@torch.inference_mode()
def score():
    lighting = json.loads(Path("evidence/8F/weights.json").read_text())
    other = json.loads(Path("evidence/8G/weights.json").read_text())
    joint = json.loads((OUT/"weights.json").read_text())
    with Path("evidence/8G/scores.csv").open() as f:
        ref = {(int(r["seed"]),r["family"],int(r["severity"]),r["method"]):int(r["hits"])
               for r in csv.DictReader(f) if r["method"] in METHODS}
    with Path("evidence/8F/scores.csv").open() as f:
        ref.update({(int(r["seed"]),"dim",1,"lighting"):int(r["hits"]) for r in csv.DictReader(f)
                    if r["ev"]=="-3" and r["method"]=="channel" and r["rep"]=="0"})
    scenes = [base("dev",C["panel"],i) for i in range(40)]
    y = torch.from_numpy(np.concatenate([v for _,v in scenes]))
    rows = []
    for case in (*LIGHTS,*CASES):
        x = tensor(np.concatenate([render(rgb,case,C["panel"],i)
                                   for i,(rgb,_) in enumerate(scenes)]))
        for seed in SEEDS:
            m,state = frozen(seed)
            nets = load_weights(models(seed),joint[str(seed)])
            old = {"lighting":load_weights(controls(seed),lighting[str(seed)])["channel"],
                   "adapted":load_weights(impairment(seed),other[str(seed)])["adapted"]}
            preds = {k:[] for k in METHODS}
            for b in x.split(128):
                z,s = features(m,b)
                preds["original"].append(m(b).argmax(1))
                for k,net in old.items():
                    preds[k].append(classify(m,z,net(s)).argmax(1))
                for k,net in nets.items():
                    preds[k].append(classify(m,z,net(b,s)).argmax(1))
            for k,parts in preds.items():
                hits = int((torch.cat(parts)==y).sum())
                key = (seed,case[0],case[1]+1,k)
                if key in ref:
                    assert hits==ref.pop(key),key
                rows.append(dict(seed=seed,family=case[0],severity=case[1]+1,method=k,
                                 hits=hits,total=len(y)))
            assert all(torch.equal(v,state[k]) for k,v in m.state_dict().items())
        print(case,flush=True)
    assert not ref
    write(OUT/"scores.csv",rows)
    return rows


def report(rows):
    lookup = {(r["seed"],r["family"],r["severity"],r["method"]):100*r["hits"]/r["total"]
              for r in rows}
    assert len(lookup)==len(rows)==len(SEEDS)*len(METHODS)*15
    groups = {"mean":(*LIGHTS,*CASES),"light_mean":LIGHTS,"impaired":CASES}
    groups.update({k:((k,j),) for k,j in LIGHTS})
    groups.update({k:tuple(c for c in CASES if c[0]==k) for k in FAMILIES})
    groups.update({f"{k}{j+1}":((k,j),) for k,j in CASES})
    summary,paired = [],[]
    for label,cases in groups.items():
        values = {}
        for method in METHODS:
            v = np.array([np.mean([lookup[seed,k,j+1,method] for k,j in cases]) for seed in SEEDS])
            values[method] = v
            summary.append(dict(condition=label,method=method,**dict(zip(map(str,SEEDS),v)),mean=v.mean()))
        for a in KINDS:
            for b in ("original","lighting","adapted","scalar"):
                if a==b:
                    continue
                d = values[a]-values[b]
                paired.append(dict(condition=label,method=a,reference=b,
                                   **dict(zip(map(str,SEEDS),d)),mean=d.mean()))
    write(OUT/"summary.csv",summary)
    write(OUT/"paired.csv",paired)


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    report(score())
