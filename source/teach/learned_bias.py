"""8D. Fit only the bias multiplier on frozen original 8C students."""
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .adaptive_bias import C, ROOT, OUT as SOURCE, SEEDS, build, write
from .render import scene, surface, encode
from .evaluate import tensor
from .manifest import IDS

OUT = ROOT.parent/"v28"


class Constant(nn.Module):
    def __init__(self):
        super().__init__()
        self.logit = nn.Parameter(torch.zeros(1))

    def forward(self,s):
        return self.logit.sigmoid().expand_as(s)


def controllers(seed):
    torch.manual_seed(seed+10000)
    return nn.ModuleDict(dict(learned=nn.Sequential(nn.Linear(1,8),nn.Tanh(),
                               nn.Linear(8,1),nn.Sigmoid()),constant=Constant()))


def frozen(seed):
    path = SOURCE/f"cnn-{seed}.pt"
    with Path("evidence/8C/training.csv").open() as f:
        expected = next(r["checkpoint"] for r in csv.DictReader(f)
                        if r["arch"]=="cnn" and int(r["seed"])==seed)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    state = torch.load(path,weights_only=True)
    m = build("cnn",seed).eval().requires_grad_(False)
    m.load_state_dict(state)
    return m,state


def batch(seed,i):
    p,_,a,bg = scene("train",seed+10000,i)
    assert np.isin(p["ids"],IDS["train"]).all()
    rgb = bg*(1-a)+a*surface(p["random"],p["tile_seed"])
    x = np.concatenate([encode(rgb*2.**ev) for ev in (0,-3,-6)])
    return x,np.tile(p["labels"],3)


def features(m,x):
    z = nn.functional.conv2d(x,m[0].weight,padding=m[0].padding)
    g = z.reshape(len(x),m[1].num_groups,-1)
    s = (g-g.mean(-1,keepdim=True)).square().mean((1,2)).sqrt()
    return z,s.clamp_min(1e-6).log2()[:,None]


def classify(m,z,alpha):
    h = z+alpha.reshape(-1,1,1,1)*m[0].bias[None,:,None,None]
    for i in range(1,len(m)):
        h = m[i](h)
    return h


def fit(seed):
    m,state = frozen(seed)
    nets = controllers(seed)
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
            alpha = net(s)
            loss = nn.functional.cross_entropy(classify(m,z,alpha),torch.from_numpy(y).long())
            loss.backward()
            if i==0 or (i+1)%25==0:
                vals = alpha.detach().reshape(3,-1).mean(1).tolist()
                log.append(dict(seed=seed,method=name,step=i+1,loss=loss.item(),
                                day=vals[0],minus3=vals[1],minus6=vals[2],digest=digest.hexdigest()))
        opt.step()
    assert all(torch.equal(v,state[k]) and v.grad is None for k,v in m.named_parameters())
    assert all(torch.isfinite(p).all() for p in nets.parameters())
    torch.save(nets.state_dict(),OUT/f"control-{seed}.pt")
    print(seed,log[-2],flush=True)
    return log


if __name__=="__main__":
    assert C["version"]==20 and C["batch"]==32
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    write(OUT/"training.csv",[r for seed in SEEDS for r in fit(seed)])
