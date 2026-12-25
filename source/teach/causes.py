"""4C. Separate reflected brightness into ambient light and material."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from .manifest import C,ROOT,IDS
from .render import scene,surface,encode
from .train import setup,save,restore,update
from .evaluate import tensor
from .retention import write

ARMS = ("isolated","context","patch")
LIGHTS = ("off","headlights","windows","streetlamp")


def base(split,seed,i):
    p,_,a,bg = scene(split,seed,i)
    assert np.isin(p["ids"],IDS[split]).all()
    rng = np.random.default_rng([seed,i,419])
    n = len(a)
    lamps = np.zeros((n,4,32,32,1),"f")
    for j,(x,y) in enumerate(rng.integers(-2,3,(n,2))):
        for k in (10,20):
            lamps[j,1,18+y:20+y,k+x:k+x+2] = .65
        lamps[j,2,10+y:23+y:4,10+x:23+x:4] = .65
        lamps[j,3,5+y:8+y,25+x:28+x] = .65
    return dict(body=a*surface(p["random"],p["tile_seed"]),bg=bg*(1-a),
                lamps=lamps,ids=p["ids"],labels=p["labels"])


def render(b,light,paint,emission,arm,background=1.):
    def gain(x):
        return np.exp2(-3*np.asarray(x,dtype="f")).reshape(-1,1,1,1)
    ambient = gain(light)
    reflected = b["body"]*gain(paint)*ambient
    if arm=="isolated":
        reflected = np.repeat(reflected,3,axis=3)
    else:
        reflected = reflected+b["bg"]*ambient*background
    if arm=="patch":
        reflected[:,:4,:4] = .4*ambient
    lamps = b["lamps"][np.arange(len(reflected)),emission]
    return encode(reflected+lamps)


def factors(seed,i):
    rng = np.random.default_rng([seed,i,420])
    return rng.integers(3,size=32),rng.integers(3,size=32),rng.integers(4,size=32)


def loss(pred,target):
    return sum(F.cross_entropy(out,y) for out,y in zip(pred.split([8,3,3],1),target.T))


def panel():
    parts = [base("dev",C["panel"],i) for i in range(40)]
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def predict(model,images):
    out = torch.cat([model(batch) for batch in tensor(images).split(128)])
    return np.stack([v.argmax(1).numpy() for v in out.split([8,3,3],1)],1)


def metrics(pred,shape,light,paint):
    a,b,c = pred.T
    return dict(shape=(a==shape).mean(),light=(b==light).mean(),paint=(c==paint).mean(),
                joint=((b==light)&(c==paint)).mean())


def train(seed,dev):
    start = time.perf_counter()
    states = setup(seed,ARMS)
    path = ROOT/f"cause-{seed}.pt"
    log,rows,elapsed = restore(path,seed,states) if path.exists() else ([],[],0)
    rng = np.random.default_rng(424)
    l,p,e = (rng.integers(n,size=1280) for n in (3,3,4))
    check = {a:render(dev,l,p,e,a) for a in ARMS}
    for i in range(len(log),C["steps"]):
        b = base("train",seed,i)
        light,paint,emission = factors(seed,i)
        y = np.stack([b["labels"],light,paint],1)
        losses = {a:update(s,render(b,light,paint,emission,a),y,loss) for a,s in states.items()}
        log.append(dict(ids=b["ids"].tolist(),loss=losses))
        if (i+1)%100==0:
            for a,(model,_) in states.items():
                rows.append(dict(seed=seed,step=i+1,arm=a,
                    **metrics(predict(model,check[a]),dev["labels"],l,p)))
            print(seed,i+1,[(round(r["shape"],3),round(r["joint"],3)) for r in rows[-3:]],flush=True)
        if (i+1)%C["lesson"]==0:
            save(path,seed,states,log,rows,elapsed+time.perf_counter()-start)
    write(ROOT/f"curve-{seed}.csv",rows)
    print("seconds",elapsed+time.perf_counter()-start,flush=True)


if __name__=="__main__":
    assert C["version"]==18
    torch.set_num_threads(4)
    dev = panel()
    for seed in C["seeds"]:
        train(seed,dev)
