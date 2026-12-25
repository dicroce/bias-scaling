"""4D. Diagnose perturbation-induced errors and teach matched lessons."""
import copy
import time
import numpy as np
import torch
from .causes import base,factors,render,loss,predict
from .manifest import C,ROOT
from .train import setup,restore,update,save
from .retention import write

OUT = ROOT.parent/"v19"
HIST = ("cause","vary")
LESSONS = ("dim","bright","cover","lights")
POLICIES = ("teacher","swap","mixed","random","replay")
BLOCK = 25
END = 150


def variants(b,l,p,e,novel=False):
    clean = render(b,l,p,e,"patch")
    cover = render(b,l,p,e,"context")
    if novel:
        cover[:,:4,:2] = clean[:,:4,:2]
    extra = np.rot90(b["lamps"][:,2],1 if novel else 2,axes=(1,2))
    extra = np.roll(extra,6 if novel else -6,axis=1)
    lit = dict(b,lamps=b["lamps"]+extra[:,None])
    return dict(clean=clean,dim=render(b,l,p,e,"patch",.25 if novel else .125),
                bright=render(b,l,p,e,"patch",4. if novel else 8.),
                cover=cover,lights=render(lit,l,p,e,"patch"))


def batch(seed,i):
    b = base("train",seed,i)
    l,p,e = factors(seed,i)
    return variants(b,l,p,e),np.stack([b["labels"],l,p],1),b["ids"]


def practice(images,seed,i):
    idx = np.random.default_rng([seed,i,425]).permutation(32)
    mixed = images["clean"].copy()
    out = {}
    for k,name in enumerate(LESSONS):
        v = images["clean"].copy()
        v[idx[:16]] = images[name][idx[:16]]
        out[name] = v
        slots = idx[4*k:4*k+4]
        mixed[slots] = v[slots]
    out["mixed"] = mixed
    return out


def panel(seed):
    rows = [batch(seed,6000+i) for i in range(8)]
    x = np.concatenate([r[0][k] for k in ("clean",*LESSONS) for r in rows])
    y = np.concatenate([r[1] for r in rows])
    return x,y


def diagnose(m,probe):
    x,y = probe
    pred = predict(m,x).reshape(5,len(y),3)
    hit = (pred[:,:,1:]==y[None,:,1:]).all(2)
    harm = (hit[0] & ~hit[1:]).mean(1)
    return LESSONS[int(harm.argmax())],dict(zip(LESSONS,harm)),float(hit[0].mean())


def initialize(seed):
    states = {}
    for h in HIST:
        d = torch.load(ROOT/f"{h}-{seed}.pt",weights_only=False,map_location="cpu")
        assert d["config"]==C and d["seed"]==seed and d["step"]==1000
        m,opt = setup(seed,["patch"])["patch"]
        w,o = d["arms"]["patch"]
        m.load_state_dict(w)
        opt.load_state_dict(o)
        for a in POLICIES:
            states[h+"_"+a] = copy.deepcopy((m,opt))
    return states


def order_for_replay(seq,seed):
    rng = np.random.default_rng([seed,426])
    order = rng.permutation(len(seq))
    return [seq[j] for j in order]


def train(seed):
    start = time.perf_counter()
    states = initialize(seed)
    path = OUT/f"teach-{seed}.pt"
    log,rows,elapsed = restore(path,seed,states) if path.exists() else ([],[],0)
    probe = panel(seed)
    blocks = []
    for i in range(END+50):
        x,y,ids = batch(seed,5000+i)
        blocks.append((practice(x,seed,i),y,ids))
    random = np.random.default_rng([seed,427]).choice(LESSONS,6)
    for t in range(len(log),END,BLOCK):
        choices = {}
        for h in HIST:
            tick = time.perf_counter()
            name,harm,clean = diagnose(states[h+"_teacher"][0],probe)
            choices[h] = name
            rows.append(dict(seed=seed,history=h,t=t,choice=name,clean=clean,
                             seconds=time.perf_counter()-tick,**harm))
        print(seed,t,choices,flush=True)
        for i in range(t,t+BLOCK):
            x,y,ids = blocks[i]
            losses = {}
            for h,other in zip(HIST,HIST[::-1]):
                for a,k in dict(teacher=choices[h],swap=choices[other],mixed="mixed",
                                random=random[t//BLOCK]).items():
                    key = h+"_"+a
                    losses[key] = update(states[key],x[k],y,loss)
            log.append(dict(ids=ids.tolist(),loss=losses,random=str(random[t//BLOCK])))
        if len(log)<END:
            save(path,seed,states,log,rows,elapsed+time.perf_counter()-start)
    if len(log)==END and "cause_replay" not in log[0]["loss"]:
        for h in HIST:
            seq = order_for_replay([r["choice"] for r in rows if r["history"]==h],seed)
            key = h+"_replay"
            for i,(x,y,_) in enumerate(blocks[:END]):
                k = seq[i//BLOCK]
                log[i]["loss"][key] = update(states[key],x[k],y,loss)
                log[i][key] = k
        save(OUT/f"before-{seed}.pt",seed,states,log,rows,elapsed+time.perf_counter()-start)
        save(path,seed,states,log,rows,elapsed+time.perf_counter()-start)
    for i in range(len(log),END+50):
        x,y,ids = blocks[i]
        log.append(dict(ids=ids.tolist(),loss={k:update(s,x["mixed"],y,loss) for k,s in states.items()}))
        if (i+1)%BLOCK==0:
            save(path,seed,states,log,rows,elapsed+time.perf_counter()-start)
    for r in rows:
        r["random"] = log[r["t"]]["random"]
        r["replay"] = log[r["t"]][r["history"]+"_replay"]
    write(OUT/f"choices-{seed}.csv",rows)
    print(seed,"seconds",elapsed+time.perf_counter()-start,flush=True)


if __name__=="__main__":
    assert C["version"]==18
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    for seed in C["seeds"]:
        train(seed)
