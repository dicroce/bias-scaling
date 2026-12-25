"""8G. Compare lighting transfer with training on daylight corruptions."""
import hashlib
import json
import numpy as np
import torch
from torch import nn
from .channel_bias import C,ROOT,SEEDS,controls,classify,write
from .learned_bias import features,frozen,tensor,scene,surface,encode,IDS

OUT = ROOT.parent/"v31"
FAMILIES = ("fog","blur","noise","occlusion")
CASES = tuple((k,j) for k in FAMILIES for j in range(3))
DAY,DARK = ("day",0),("dark",0)
CYCLE = (DAY,*CASES[:4],DAY,*CASES[4:8],DAY,*CASES[8:])


def base(split,seed,i):
    p,_,a,bg = scene(split,seed,i)
    assert np.isin(p["ids"],IDS[split]).all()
    return bg*(1-a)+a*surface(p["random"],p["tile_seed"]),p["labels"]


def corrupt(rgb,case,seed,i):
    k,j = case
    if case==DAY:
        return encode(rgb)
    if case==DARK:
        return encode(rgb/64)
    rng = np.random.default_rng([seed,i,8100,FAMILIES.index(k)])
    if k=="fog":
        f = (.15,.35,.60)[j]
        return encode((1-f)*rgb+.75*f)
    if k=="blur":
        n = (5,9,15)[j]
        r = n//2
        vertical = rng.integers(2,size=len(rgb)).astype(bool)
        out = np.empty_like(rgb)
        for axis,mask in ((1,vertical),(2,~vertical)):
            if not mask.any():
                continue
            a = rgb[mask].swapaxes(1,axis)
            pad = np.pad(a,((0,0),(r,r),(0,0),(0,0)),mode="edge")
            out[mask] = (sum(pad[:,t:t+a.shape[1]] for t in range(n))/n).swapaxes(1,axis)
        return encode(out)
    x = encode(rgb)
    if k=="noise":
        noise = rng.normal(size=x.shape)*(15,35,60)[j]
        return np.rint(x+noise).clip(0,255).astype("uint8")
    assert k=="occlusion"
    r = (4,6,8)[j]
    for image,(u,v) in zip(x,rng.integers(8,24,size=(len(x),2))):
        image[u-r:u+r,v-r:v+r] = 128
    return x


def batch(seed,i):
    stream = seed+10000
    rgb,y = base("train",stream,i)
    cases = CYCLE[3*(i%5):3*(i%5)+3]
    return np.concatenate([corrupt(rgb,c,stream,i) for c in cases]),np.tile(y,3)


class Static(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(112))

    def forward(self,s):
        return self.logits.sigmoid().expand(len(s),-1)


def models(seed):
    return nn.ModuleDict(dict(adapted=controls(seed)["channel"],static=Static()))


def fit(seed):
    m,state = frozen(seed)
    nets = models(seed)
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
            loss = nn.functional.cross_entropy(classify(m,z,net(s)),torch.from_numpy(y).long())
            loss.backward()
            if i==0 or (i+1)%25==0:
                log.append(dict(seed=seed,method=name,step=i+1,loss=loss.item(),digest=digest.hexdigest()))
        opt.step()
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
