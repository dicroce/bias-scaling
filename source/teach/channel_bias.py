"""8F. Learn per-channel bias multipliers from the same scalar as 8E."""
import json
import torch
from torch import nn
from .layer_bias import C, ROOT, SEEDS, LayerControl, fit, write

OUT = ROOT.parent/"v30"
WIDTHS = (16,32,64)


def controls(seed):
    base = LayerControl(seed)
    head = nn.Linear(8,sum(WIDTHS))
    with torch.no_grad():
        for key in ("weight","bias"):
            rows = torch.cat([getattr(base.first,key),getattr(base.deeper,key)])
            getattr(head,key).copy_(rows.repeat_interleave(torch.tensor(WIDTHS),dim=0))
    channel = nn.Sequential(base.hidden,head,nn.Sigmoid())
    torch.manual_seed(seed+10000)
    wide = nn.Sequential(nn.Linear(1,204),nn.Tanh(),nn.Linear(204,3),nn.Sigmoid())
    return nn.ModuleDict(dict(channel=channel,wide=wide))


def classify(m,z,a):
    h = z
    parts = a.split(WIDTHS,dim=1) if a.shape[1]==sum(WIDTHS) else a.split(1,dim=1)
    for i,gain in zip((0,4,8),parts,strict=True):
        if i:
            h = nn.functional.conv2d(h,m[i].weight,padding=m[i].padding)
        h = h+(gain*m[i].bias)[:,:,None,None]
        h = m[i+3](m[i+2](m[i+1](h)))
    return m[14](m[13](m[12](h)))


def average(a,layers):
    parts = a.split(WIDTHS,dim=1)
    return torch.cat([v.mean(1,keepdim=True).expand_as(v) if j in layers else v
                      for j,v in enumerate(parts,1)],dim=1)


if __name__=="__main__":
    assert C["version"]==20 and tuple(C["channels"])==WIDTHS
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    rows,weights = [],{}
    for seed in SEEDS:
        log,weights[seed] = fit(seed,controls,classify)
        rows.extend(log)
    write(OUT/"training.csv",rows)
    (OUT/"weights.json").write_text(json.dumps(weights,indent=2)+"\n")
