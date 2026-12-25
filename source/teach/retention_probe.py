"""Frozen-feature daylight readouts and paired activation measurements."""
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .manifest import C, ROOT, IDS
from .train import setup, restore
from .evaluate import tensor
from .render import scene, encode, surface
from .pair_train import probe
from .retention import ARMS, write


def daylight(seed, gain=1.):
    images, labels = [], []
    for i in range(100):
        p, _, alpha, bg = scene("train",seed,2000+i)
        assert np.isin(p["ids"],IDS["train"]).all()
        images.append(encode((bg*(1-alpha)+alpha*surface(p["random"],p["tile_seed"]))*gain))
        labels.append(p["labels"])
    return tensor(np.concatenate(images)),torch.from_numpy(np.concatenate(labels)).long()


@torch.no_grad()
def activations(model, x):
    layers = [[] for _ in range(4)]
    for batch in x.split(128):
        for i in range(3):
            batch = model[4*i:4*i+4](batch)
            layers[i].append(F.adaptive_avg_pool2d(batch,4).flatten(1))
        layers[3].append(model[12:14](batch))
    return [torch.cat(parts) for parts in layers]


def similarity(x,y):
    # Rows correspond to the same images. Center each feature across images.
    x,y = x-x.mean(0),y-y.mean(0)
    a,b = x@x.T,y@y.T
    cka = (a*b).sum()/(a.norm()*b.norm())
    return float(cka),F.cosine_similarity(x,y,dim=1)


def readout(train,dev,seed,standardize=True):
    x,y = train
    z,labels = dev
    mean,sd = x.mean(0),x.std(0).clamp_min(1e-5)
    if standardize:
        x,z = (x-mean)/sd,(z-mean)/sd
    torch.manual_seed(seed+3000)
    head = nn.Linear(x.shape[1],8)
    opt = torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.01)
    scores = {}
    for i in range(101):
        if i in (0,1,5,10,25,50,100):
            with torch.no_grad():
                scores[i] = float((head(z).argmax(1)==labels).float().mean())
        if i==100:
            break
        sl = slice(32*i,32*i+32)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(head(x[sl]),y[sl]).backward()
        opt.step()
    return scores


def analyze(seed,dev):
    start = time.perf_counter()
    x,y = daylight(seed)
    z,labels = dev
    records, reps, objects = [],[],[]
    states = setup(seed,ARMS)
    refs = {}
    for step in (0,300,600,900,901,905,910,925,950,1000):
        if step:
            restore(ROOT/f"keep-{seed}-{step}.pt",seed,states)
        for arm,(model,_) in states.items():
            if step==0 and arm!="easy":
                continue
            model.eval().requires_grad_(False)
            layers = activations(model,z)
            if step<=900:
                train = torch.cat([model[:-1](b) for b in x.split(128)])
                scores = readout((train,y),(layers[-1],labels),seed)
                for n,v in scores.items():
                    records.append(dict(seed=seed,arm=arm if step else "untrained",
                                        step=step,updates=n,accuracy=v))
            if not step:
                continue
            for ref in (300,600,900):
                if step==ref:
                    refs[arm,ref] = layers
                if step<=ref:
                    continue
                for j,(u,v) in enumerate(zip(refs[arm,ref],layers)):
                    cka,cos = similarity(u,v)
                    info = dict(seed=seed,arm=arm,reference=ref,step=step,layer=j+1)
                    reps.append(dict(**info,cka=cka,cosine=float(cos.mean())))
                    if arm=="easy" and step in (600,900,905,1000):
                        for identity,c in zip(IDS["dev"].T.ravel(),cos.reshape(-1,8).mean(1)):
                            objects.append(dict(**info,identity=int(identity),cosine=float(c)))
    write(ROOT/f"heads-{seed}.csv",records)
    write(ROOT/f"layers-{seed}.csv",reps)
    write(ROOT/f"objects-{seed}.csv",objects)
    print(seed,"seconds",time.perf_counter()-start,flush=True)


if __name__=="__main__":
    assert C["version"]==16
    torch.set_num_threads(4)
    xs,y = probe()
    for seed in C["seeds"]:
        analyze(seed,(xs[0],y))
