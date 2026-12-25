"""Experiment 1E.2. Same images, different targets for invisible attributes."""
import argparse
from functools import partial
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .attributes import draw as original_draw, WIDTHS, HEADS
from .attribute_train import loss as original_loss, probes
from .manifest import C,ROOT
from .train import setup,run

ARMS = ("factual","omit","uniform","unknown")


def initialize(seed,arms=ARMS):
    states = setup(seed,arms)
    # Keep the 12 old outputs exactly paired. Only the abstaining model gets
    # two extra rows. Zero initialization gives neither row a feature preference.
    m,_ = states["unknown"]
    old = m[-1]
    new = nn.Linear(old.in_features,14)
    with torch.no_grad():
        new.weight.zero_()
        new.bias.zero_()
        new.weight[:12].copy_(old.weight)
        new.bias[:12].copy_(old.bias)
    m[-1] = new
    states["unknown"] = m,torch.optim.AdamW(m.parameters(),lr=C["lr"],weight_decay=C["decay"])
    return states


def heads(logits):
    parts = list(logits[:,:12].split(WIDTHS,1))
    if logits.size(1)==14:
        for k in (1,2):
            parts[k] = torch.cat([parts[k],logits[:,11+k:12+k]],1)
    return parts


def draw(split,seed,index):
    b = original_draw(split,seed,index)
    labels = np.column_stack((b["labels"],b["hidden"]))
    return dict(ids=b["ids"],labels=labels,**{k:b["mixed"] for k in ARMS})


def objective(logits,y,arm):
    if arm=="factual":
        return original_loss(logits,y[:,:4].contiguous())
    parts = heads(logits)
    pos = y[:,0]==1
    hidden = y[pos,4].bool()
    terms = [F.cross_entropy(parts[0],y[:,0])]
    for k in (1,2):
        z,target = parts[k][pos],y[pos,k]
        if arm=="unknown":
            terms.append(F.cross_entropy(z,target.masked_fill(hidden,WIDTHS[k])))
        else:
            factual = F.cross_entropy(z,target,reduction="none")
            replacement = -z.log_softmax(1).mean(1) if arm=="uniform" else torch.zeros_like(factual)
            # Fixed denominator preserves each visible example's loss weight.
            terms.append(torch.where(hidden,replacement,factual).mean())
    terms.append(F.cross_entropy(parts[3][pos],y[pos,3]))
    return torch.stack(terms).mean()


@torch.inference_mode()
def score(model,batches):
    x,y = batches
    parts = heads(model(x))
    return {name:float((p.argmax(1)[y[:,k]>=0]==y[y[:,k]>=0,k]).float().mean())
            for k,(name,p) in enumerate(zip(HEADS,parts))}


def train(seed,resume):
    log,metrics,seconds = run(ROOT/f"uncertainty-{seed}.pt",seed,ARMS,probes(),C["steps"],resume,
        draw=draw,score=score,objectives={a:partial(objective,arm=a) for a in ARMS},initialize=initialize)
    reference = torch.load(ROOT.parent/"v8"/f"attributes-{seed}.pt",weights_only=False,map_location="cpu")
    assert all(a["ids"]==b["ids"] for a,b in zip(log,reference["log"],strict=True))
    err = max(abs(a["loss"]["factual"]-b["loss"]["mixed"]) for a,b in zip(log,reference["log"]))
    print("Maximum loss difference",err)
    (ROOT/f"uncertainty-{seed}.json").write_text(json.dumps(dict(seed=seed,config=C,metrics=metrics,
                                                   seconds=seconds,max_loss_difference=err),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=C["seeds"],default=101)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train(args.seed,args.resume)
