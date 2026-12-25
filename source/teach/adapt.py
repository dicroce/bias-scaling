"""4B. Fixed dark reference, disjoint unlabeled calibration and held-out queries."""
import time
import numpy as np
import torch
from .manifest import C, ROOT, IDS
from .retention import ARMS, write
from .retention_probe import daylight
from .train import setup, restore
from .render import scene, surface, encode
from .evaluate import tensor

OUT = ROOT.parent/"v17"
SIZES = (1,2,5,10,25,50,100,250,500,1000,3200)
WINDOWS = (10,50,100,250)


def bank(split,seed,start,count):
    data,labels = [],[]
    for i in range(start,start+count):
        p,_,alpha,bg = scene(split,seed,i)
        assert np.isin(p["ids"],IDS[split]).all()
        data.append(bg*(1-alpha)+alpha*surface(p["random"],p["tile_seed"]))
        labels.append(p["labels"])
    return np.concatenate(data),np.concatenate(labels)


def features(m,x):
    return torch.cat([m[:-1](b) for b in x.split(128)])


def score(m,z,y):
    return (m[-1](z).argmax(-1)==y).float()


def adjust(z,mean,sd,target,scale=True):
    center,spread = target
    return (z-mean)*(spread/sd.clamp_min(1e-5) if scale else 1.)+center


def rolling(z,history,n,target):
    # Query i sees history[:i], excluding the simultaneous observation.
    end = torch.arange(len(z))
    start = (end-n).clamp_min(0)
    count = (end-start)[:,None]
    def total(x):
        prefix = torch.cat([torch.zeros_like(x[:1]),x.double().cumsum(0)])
        return prefix[end]-prefix[start]
    mu = total(history)/count.clamp_min(1)
    var = (total(history.double().square())-count*mu.square())/(count-1).clamp_min(1)
    mapped = adjust(z,mu.float(),var.clamp_min(0).sqrt().float(),target)
    return torch.where(count<2,z,mapped)


def brightness(x):
    # Median of per-image 95th percentiles in linear RGB, one channel (gray images).
    v = x[:,0].flatten(1)
    v = torch.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
    return v.kthvalue(973,dim=1).values


def normalize(x,ref):
    gain = ref/brightness(x).clamp_min(1e-6)
    linear = torch.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
    return tensor(encode((linear*gain[:,None,None,None]).permute(0,2,3,1).numpy()))


def static(seed,models,dark,train,dev):
    x,y = dev
    z,y = tensor(encode(x)),torch.from_numpy(y)
    src = tensor(encode(train[0]))
    baseline = normalize(z,brightness(dark).median())
    rows = []
    for arm,m in models.items():
        u,v,w = (features(m,b) for b in (dark,src,z))
        target = u.mean(0),u.std(0)
        for method,inp in (("original",w),("brightness",features(m,baseline))):
            rows.append(dict(seed=seed,arm=arm,method=method,n=0,trial=0,acc=score(m,inp,y).mean().item()))
        rng = np.random.default_rng([seed,417])
        for trial in range(32):
            order = rng.permutation(len(v))
            for n in SIZES:
                sample = v[order[:n]]
                mu = sample.mean(0)
                sd = sample.std(0) if n>1 else torch.ones_like(mu)
                for scale in ([False,True] if n>1 else [False]):
                    pred = adjust(w,mu,sd,target,scale)
                    rows.append(dict(seed=seed,arm=arm,method="both" if scale else "mean",
                                     n=n,trial=trial,acc=score(m,pred,y).mean().item()))
    write(OUT/f"static-{seed}.csv",rows)


def shifted(classes, random, focus, rng):
    # Retain a random quarter of the original observations. Draw every
    # replacement without reuse. Change dominant class at the turnaround.
    out = random.copy()
    mask = rng.random(len(out)) < .75
    for half, k in enumerate((focus,(focus+4)%8)):
        slots = mask & (np.arange(len(out))//(len(out)//2)==half)
        pool = np.setdiff1d(np.flatnonzero(classes==k),out[~mask])
        out[slots] = rng.choice(pool,slots.sum(),replace=False)
    assert len(np.unique(out))==len(out)
    return out


def stream(seed,m,dark,train,dev):
    x,y = dev
    pool,classes = train
    u = features(m,dark)
    target = u.mean(0),u.std(0)
    ref = brightness(dark).median()
    rng = np.random.default_rng([seed,418])
    t = np.arange(len(y))
    ev = -6*(1-np.abs(2*t/(len(y)-1)-1))
    gain = np.exp2(ev).astype("f")[:,None,None,None]
    rows = []
    for trial in range(16):
        idx = rng.permutation(len(y))
        query = tensor(encode(x[idx]*gain))
        labels = torch.from_numpy(y[idx])
        z = features(m,query)
        outcomes = {"original":score(m,z,labels),"brightness":score(m,features(m,normalize(query,ref)),labels)}
        random = rng.permutation(len(pool))[:len(y)]
        focus = trial%8
        skew = shifted(classes,random,focus,rng)
        for mix,indices in (("uniform",random),("skew",skew)):
            h = features(m,tensor(encode(pool[indices]*gain)))
            for n in WINDOWS:
                outcomes[f"{mix}_{n}"] = score(m,rolling(z,h,n,target),labels)
        for block in range(10):
            sl = slice(128*block,128*(block+1))
            rows.append(dict(seed=seed,trial=trial,block=block,ev=float(ev[sl].mean()),focus=focus,
                             **{k:v[sl].mean().item() for k,v in outcomes.items()}))
    write(OUT/f"stream-{seed}.csv",rows)


@torch.inference_mode()
def run(seed,dev):
    start = time.perf_counter()
    states = setup(seed,ARMS)
    log,_,_ = restore(ROOT/f"keep-{seed}-900.pt",seed,states)
    assert len(log)==900
    models = {a:m.eval() for a,(m,_) in states.items()}
    dark,_ = daylight(seed,1/64)
    train = bank("train",seed,3000,100)
    static(seed,models,dark,train,dev)
    print(seed,"static",time.perf_counter()-start,flush=True)
    extra = bank("train",seed,3100,100)
    stream(seed,models["easy"],dark,tuple(np.concatenate(b) for b in zip(train,extra)),dev)
    print(seed,"total",time.perf_counter()-start,flush=True)


if __name__=="__main__":
    assert C["version"]==16
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    dev = bank("dev",C["panel"],0,40)
    for seed in C["seeds"]:
        run(seed,dev)
