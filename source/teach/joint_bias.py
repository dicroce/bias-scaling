"""8G.2. Train a single controller across lighting and daylight impairments."""
import hashlib
import json
import numpy as np
import torch
from torch import nn
from .corruptions import (C,ROOT,SEEDS,DAY,DARK,CASES,FAMILIES,base,corrupt,encode,
                          controls,features,frozen,tensor,classify,write)

OUT = ROOT.parent/"v32"
DIM = ("dim",0)
LIGHTS = (DAY,DIM,DARK)
CYCLE = (DAY,*CASES[:4],DIM,*CASES[4:8],DARK,*CASES[8:])
KINDS = ("scalar","hand","encoder")


def render(rgb,case,stream,i):
    return encode(rgb/8) if case==DIM else corrupt(rgb,case,stream,i)


def batch(seed,i):
    stream = seed+10000
    rgb,y = base("train",stream,i)
    cases = CYCLE[3*(i%5):3*(i%5)+3]
    return np.concatenate([render(rgb,c,stream,i) for c in cases]),np.tile(y,3)


def hand(x):
    gray = x.mean(1)
    d = torch.cat([gray.diff(dim=j).flatten(1) for j in (1,2)],1).abs()
    return 4*torch.stack([gray.flatten(1).std(1,unbiased=False),
                          (d>.1).float().mean(1),d.mean(1)],1)


class Joint(nn.Module):
    def __init__(self,seed,kind):
        super().__init__()
        self.kind = kind
        self.net = controls(seed)["channel"]
        extra = {"scalar":0,"hand":3,"encoder":8}[kind]
        if extra:
            old = self.net[0][0]
            layer = nn.Linear(1+extra,8)
            with torch.no_grad():
                layer.weight.zero_()
                layer.weight[:,:1].copy_(old.weight)
                layer.bias.copy_(old.bias)
            self.net[0][0] = layer
        if kind=="encoder":
            self.image = nn.Sequential(nn.Conv2d(3,4,3,2,1),nn.ReLU(),
                                       nn.Conv2d(4,8,3,2,1),nn.ReLU(),
                                       nn.AdaptiveAvgPool2d(1),nn.Flatten())

    def forward(self,x,s):
        if self.kind!="scalar":
            extra = hand(x) if self.kind=="hand" else self.image(x)
            s = torch.cat((s,extra),1)
        return self.net(s)


def models(seed):
    return nn.ModuleDict({k:Joint(seed,k) for k in KINDS})


def fit(seed):
    m,state = frozen(seed)
    nets = models(seed)
    opt = torch.optim.Adam(nets.parameters(),lr=.01)
    digest = hashlib.sha256()
    log = []
    for i in range(300):
        raw,y = batch(seed,i)
        digest.update(raw.tobytes())
        digest.update(y.tobytes())
        x = tensor(raw)
        z,s = features(m,x)
        opt.zero_grad(set_to_none=True)
        for name,net in nets.items():
            loss = nn.functional.cross_entropy(classify(m,z,net(x,s)),torch.from_numpy(y).long())
            loss.backward()
            if i==0 or (i+1)%25==0:
                log.append(dict(seed=seed,method=name,step=i+1,loss=loss.item(),
                                params=sum(p.numel() for p in net.parameters()),digest=digest.hexdigest()))
        opt.step()
    assert all(torch.equal(v,state[k]) and v.grad is None for k,v in m.named_parameters())
    assert all(torch.isfinite(p).all() for p in nets.parameters())
    print(seed,[r["loss"] for r in log[-3:]],flush=True)
    return log,{k:v.tolist() for k,v in nets.state_dict().items()}


if __name__=="__main__":
    assert C["version"]==20 and C["batch"]==32
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    rows,weights = [],{}
    for seed in SEEDS:
        log,weights[seed] = fit(seed)
        rows.extend(log)
    write(OUT/"training.csv",rows)
    (OUT/"weights.json").write_text(json.dumps(weights,indent=2)+"\n")
