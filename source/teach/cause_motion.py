"""Dusk and tunnel. Separate the observation mix from the balanced queries."""
import numpy as np
import torch
from .causes import base,panel,render,predict,metrics
from .cause_eval import take,load
from .manifest import ROOT,C
from .retention import write
from .retention_probe import daylight
from .adapt import features,rolling,score,brightness,normalize
from .evaluate import tensor
from .student import student

MIX = {"uniform":None,"city":2,"forest":5,"road":1}


def path(kind):
    t = np.arange(1280)
    if kind=="sunset":
        return (2-2*np.abs(2*t/1279-1)).astype("f")
    return ((t>=320)&(t<960)).astype("f")*2


def previous(seed):
    m = student()
    m[-1] = torch.nn.Linear(64,8)
    d = torch.load(ROOT.parent/"v16"/f"keep-{seed}-900.pt",weights_only=False,map_location="cpu")
    assert d["seed"]==seed and d["step"]==900
    m.load_state_dict(d["arms"]["easy"][0])
    return m.eval().to(memory_format=torch.channels_last)


def mix_indices(y,rng):
    ids = rng.permutation(len(y))[:1280]
    replace = rng.random(len(ids))<.75
    for name,k in MIX.items():
        idx = ids.copy()
        if k is not None:
            candidates = np.setdiff1d(np.flatnonzero(y==k),ids[~replace])
            idx[replace] = rng.choice(candidates,replace.sum(),replace=False)
        assert len(np.unique(idx))==1280
        yield name,idx


@torch.inference_mode()
def run(seed,dev):
    models = load(seed)
    old = previous(seed)
    dark,_ = daylight(seed,1/64)
    u = features(old,dark)
    target = u.mean(0),u.std(0)
    ref = brightness(dark).median()
    parts = [base("train",seed,i) for i in range(3000,3400)]
    pool = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    rng = np.random.default_rng([seed,422])
    rows = []
    for trial in range(6):
        b = take(dev,rng.permutation(1280))
        labels = torch.from_numpy(b["labels"])
        paint,emit = rng.integers(3,size=1280),rng.integers(4,size=1280)
        hp,he = rng.integers(3,size=1280),rng.integers(4,size=1280)
        mixes = list(mix_indices(pool["labels"],rng))
        for kind in ("sunset","tunnel"):
            light = path(kind)
            x = render(b,light,paint,emit,"context")
            q = tensor(x)
            z = features(old,q)
            outcomes = {"old":score(old,z,labels),"brightness":score(old,features(old,normalize(q,ref)),labels)}
            for name,idx in mixes:
                h = features(old,tensor(render(take(pool,idx),light,hp,he,"context")))
                outcomes[name] = score(old,rolling(z,h,50,target),labels)
            predictions = {a:predict(models[a],x if a=="context" else render(b,light,paint,emit,a))
                           for a in ("context","patch")}
            for start in range(0,1280,32):
                sl = slice(start,start+32)
                row = dict(seed=seed,trial=trial,kind=kind,start=start,
                           **{k:float(v[sl].mean()) for k,v in outcomes.items()})
                for a,pred in predictions.items():
                    mm = metrics(pred[sl],b["labels"][sl],np.rint(light[sl]),paint[sl])
                    row.update({a+"_"+k:v for k,v in mm.items()})
                    for name,k in MIX.items():
                        if k is not None:
                            mask = b["labels"][sl]==k
                            row[a+"_"+name+"_n"] = int(mask.sum())
                            row[a+"_"+name+"_hits"] = int(((pred[sl,1]==np.rint(light[sl])) &
                                                            (pred[sl,2]==paint[sl]) & mask).sum())
                rows.append(row)
        print(seed,trial,flush=True)
    write(ROOT/f"motion-{seed}.csv",rows)


if __name__=="__main__":
    assert C["version"]==18
    torch.set_num_threads(4)
    dev = panel()
    for seed in C["seeds"]:
        run(seed,dev)
