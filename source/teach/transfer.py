"""8. Apply frozen Teacher B to the original and residual students."""
import hashlib
import math
import random
import time
import numpy as np
import torch
from torch import nn
from .manifest import C,ROOT
from .teacher import LESSONS,choose,observe,feedback,draw
from .objectives import frozen
from .train import update,save,restore
from .student import student
from .replay import load

OUT = ROOT.parent/"v24"
SEEDS = (6801,6802,6803)
METHODS = {"cnn":("live","mixed","uniform","progress"),
           "resnet":("live","mixed","uniform","progress","replay")}


class ContiguousNorm(nn.GroupNorm):
    """Avoid a Windows CPU crash on strided channels-last activations."""
    def forward(self,x):
        return super().forward(x.contiguous())


class Stage(nn.Module):
    def __init__(self,n,width):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n,width,3,stride=2,padding=1,bias=False),
                                  ContiguousNorm(4,width),nn.ReLU(),
                                  nn.Conv2d(width,width,3,padding=1,bias=False),
                                  ContiguousNorm(4,width))
        self.skip = nn.Conv2d(n,width,1,stride=2,bias=False)

    def forward(self,x):
        x = x.contiguous()
        return torch.relu(self.body(x)+self.skip(x))


def residual():
    widths = [3,*C["channels"]]
    return nn.Sequential(*(Stage(n,w) for n,w in zip(widths,widths[1:])),
                         nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(widths[-1],8))


def initialize(arch,seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = {"cnn":student,"resnet":residual}[arch]()
    if arch=="cnn":
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(),lr=C["lr"],weight_decay=C["decay"])
    return {"student":(model,opt)}


def filename(arch,seed,method):
    return OUT/f"{arch}-{seed}-{method}.pt"


def run(arch,seed,method,net,fb):
    path = filename(arch,seed,method)
    states = initialize(arch,seed)
    s = states["student"]
    log,_,elapsed = restore(path,seed,states) if path.exists() else ([],[],0.)
    donor = None
    if method=="replay":
        donor = load(filename("cnn",seed,"live"))["log"]
        assert arch=="resnet" and len(donor)==20
    active = method in ("live","progress")
    clock = time.perf_counter
    tick = clock()
    before = log[-1]["after"] if log else (observe(s[0],fb) if active else [])
    overhead = clock()-tick
    elapsed += overhead
    for t in range(len(log),20):
        tick = clock()
        state = [t/20,log[-1]["loss"]/math.log(8) if t else 1.,*before[:5]] if active else None
        if donor is not None:
            a,prob = donor[t]["action"],None
        else:
            a,prob = choose("random" if method=="uniform" else method,net,state,log,seed)
        lesson = (*LESSONS,"mixed")[a]
        decision = clock()-tick
        ids,losses = [],[]
        digest = hashlib.sha256()
        audit = 0.
        for i in range(t*25,t*25+25):
            p,images = draw(seed,i,only=lesson)
            x,y = images[lesson],p["labels"]
            losses.append(update(s,x,y))
            tic = clock()
            ids.extend(p["ids"].tolist())
            digest.update(x.tobytes())
            digest.update(y.tobytes())
            audit += clock()-tic
        tic = clock()
        after = observe(s[0],fb) if active else []
        overhead += clock()-tic
        elapsed += clock()-tick-audit
        if donor is not None:
            assert donor[t]["digest"]==digest.hexdigest() and donor[t]["ids"]==ids
        gain = float(np.mean(after[5:])-np.mean(before[5:])) if active else None
        log.append(dict(block=t,lesson=lesson,action=a,prob=prob,state=state,before=before,
                        after=after,loss=float(np.mean(losses)),ids=ids,digest=digest.hexdigest(),
                        gain=gain,feedback=overhead,decision=decision,seconds=elapsed))
        before,overhead = after,0.
        torch.save(s[0].state_dict(),path.with_suffix(f".{t+1}.pt"))
        save(path,seed,states,log,[],elapsed)
    print(arch,seed,method,round(elapsed,2),"".join(str(r["action"]) for r in log),flush=True)


if __name__=="__main__":
    assert C["version"]==20 and C["steps"]==500 and C["lesson"]==25
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    fb = feedback(True)
    net = frozen("B").requires_grad_(False)
    orig = {k:v.clone() for k,v in net.state_dict().items()}
    for i,seed in enumerate(SEEDS):
        for arch,methods in METHODS.items():
            shift = (2*i)%len(methods)
            for method in methods[shift:]+methods[:shift]:
                run(arch,seed,method,net,fb)
    assert all(torch.equal(v,orig[k]) for k,v in net.state_dict().items())
