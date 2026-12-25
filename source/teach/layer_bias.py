"""8E. Independent convolutional bias multipliers on frozen 8C CNNs."""
import csv
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from .learned_bias import (ROOT,C,SEEDS,controllers,frozen,batch,features,tensor,write)

OUT = ROOT.parent/"v29"


class LayerControl(nn.Module):
    def __init__(self,seed,adaptive=True):
        super().__init__()
        base = controllers(seed)["learned"]
        self.hidden = base[:2]
        self.first = base[2]
        self.deeper = nn.Linear(8,2) if adaptive else nn.Parameter(torch.zeros(2))

    def forward(self,s):
        h = self.hidden(s)
        deep = self.deeper(h) if isinstance(self.deeper,nn.Linear) else self.deeper.expand(len(h),2)
        return torch.cat((self.first(h),deep),1).sigmoid()


def controls(seed):
    return nn.ModuleDict(dict(triple=LayerControl(seed),hybrid=LayerControl(seed,False)))


def classify_layers(m,z,a):
    h = z
    for j,i in enumerate((0,4,8)):
        if i:
            h = nn.functional.conv2d(h,m[i].weight,padding=m[i].padding)
        h = h+a[:,j,None,None,None]*m[i].bias[None,:,None,None]
        h = m[i+3](m[i+2](m[i+1](h)))
    return m[14](m[13](m[12](h)))


def fit(seed, factory=controls, forward=classify_layers):
    with Path("evidence/8D/training.csv").open() as f:
        ref = {int(r["step"]):r["digest"] for r in csv.DictReader(f) if int(r["seed"])==seed}
    m,state = frozen(seed)
    nets = factory(seed)
    opt = torch.optim.Adam(nets.parameters(),lr=.01)
    digest = hashlib.sha256()
    log = []
    for i in range(300):
        x,y = batch(seed,i)
        digest.update(x.tobytes())
        digest.update(y.tobytes())
        z,s = features(m,tensor(x))
        opt.zero_grad(set_to_none=True)
        for name,net in nets.items():
            a = net(s)
            loss = nn.functional.cross_entropy(forward(m,z,a),torch.from_numpy(y).long())
            loss.backward()
            if i+1 in ref:
                assert digest.hexdigest()==ref[i+1]
                log.append(dict(seed=seed,method=name,step=i+1,loss=loss.item(),digest=ref[i+1]))
        opt.step()
    assert log[-1]["step"]==300
    assert all(torch.equal(v,state[k]) and v.grad is None for k,v in m.named_parameters())
    assert all(torch.isfinite(p).all() for p in nets.parameters())
    print(seed,log[-2]["loss"],log[-1]["loss"],flush=True)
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
