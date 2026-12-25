"""8H. Exchange frozen controllers across all ordered pairs of 8C students."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .joint_bias import (C,OUT as LAST,SEEDS,KINDS,CASES,LIGHTS,base,render,models,
                         frozen,features,tensor,classify,write)
from .adaptive_bias import dynamic
from .learned_bias import controllers,classify as first
from .layer_bias import controls as layers,classify_layers
from .channel_bias import controls as channels
from .layer_bias_report import load_weights

OUT = LAST.parent/"v33"
PRIMARY = ("single","triple","channel")


def donors():
    bank = {}
    for label,make,key,name in (("8D",controllers,"learned","single"),
                                ("8E",layers,"triple","triple"),
                                ("8F",channels,"channel","channel"),
                                ("8G.2",models,None,None)):
        weights = json.loads(Path(f"evidence/{label}/weights.json").read_text())
        for seed in SEEDS:
            nets = load_weights(make(seed),weights[str(seed)]).requires_grad_(False)
            if key:
                bank[name,seed] = nets[key]
            else:
                bank.update({(k,seed):nets[k] for k in KINDS})
    return bank


def references():
    refs = {}
    for label,source,name in (("8C","original","original"),("8C","dynamic","rule"),
                              ("8D","learned","single"),("8E","triple","triple"),
                              ("8F","channel","channel")):
        with Path(f"evidence/{label}/scores.csv").open() as f:
            for r in csv.DictReader(f):
                if r["method"]==source and r["rep"]=="0" and int(r["ev"]) in (0,-3,-6):
                    refs[int(r["seed"]),LIGHTS[-int(r["ev"])//3],name] = int(r["hits"])
    with Path("evidence/8G.2/scores.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] in (*KINDS,"original","lighting"):
                k = (int(r["seed"]),(r["family"],int(r["severity"])-1),r["method"])
                if k[2]=="lighting":
                    if k[1] in LIGHTS:
                        assert refs[k[0],k[1],"channel"]==int(r["hits"])
                    continue
                assert refs.setdefault(k,int(r["hits"]))==int(r["hits"])
    return refs


def apply(m,x,z,s,kind,net):
    if kind=="single":
        return first(m,z,net(s))
    if kind=="triple":
        return classify_layers(m,z,net(s))
    return classify(m,z,net(s) if kind=="channel" else net(x,s))


@torch.inference_mode()
def score():
    bank,ref = donors(),references()
    initial = {k:[v.clone() for v in net.parameters()] for k,net in bank.items()}
    scenes = [base("dev",C["panel"],i) for i in range(40)]
    y = torch.from_numpy(np.concatenate([v for _,v in scenes]))
    rows = []
    for case in (*LIGHTS,*CASES):
        x = torch.cat([tensor(render(rgb,case,C["panel"],i)) for i,(rgb,_) in enumerate(scenes)])
        active = [k for k in bank if case in LIGHTS or k[0] in KINDS]
        for target in SEEDS:
            m,state = frozen(target)
            pred = {k:[] for k in active}
            pred["original",0] = []
            if case in LIGHTS:
                pred["rule",0] = []
            for b in x.split(128):
                z,s = features(m,b)
                pred["original",0].append(m(b).argmax(1))
                if case in LIGHTS:
                    pred["rule",0].append(dynamic(m,b)[0].argmax(1))
                for k in active:
                    pred[k].append(apply(m,b,z,s,k[0],bank[k]).argmax(1))
            for (name,source),parts in pred.items():
                hits = int((torch.cat(parts)==y).sum())
                if source in (0,target):
                    assert hits==ref.pop((target,case,name)),(target,case,name,hits)
                rows.append(dict(target=target,source=source,method=name,family=case[0],
                                 severity=case[1]+1,hits=hits,total=len(y)))
            assert all(torch.equal(v,state[k]) for k,v in m.state_dict().items())
        write(OUT/"scores.csv",rows)
        print(case,len(rows),flush=True)
    assert not ref
    for k,net in bank.items():
        assert all(torch.equal(p,q) for p,q in zip(net.parameters(),initial[k]))


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    score()
