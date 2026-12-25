"""Four matched students, with separate timing of the feature penalty."""
import argparse
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image,ImageDraw
from .manifest import C,ROOT
from .pairing import ARMS, bank, views
from .train import setup,save,restore
from .evaluate import tensor


def distance(features, mismatch=False):
    # Each quartet is A-light1, A-light2, B-light1, B-light2.
    z = F.normalize(features,dim=1).reshape(-1,2,2,features.size(1))
    second = z[:,:,1]
    if mismatch:
        second = second.flip(1)
    return (z[:,:,0]-second).square().sum(-1).mean()


def probe():
    data = [views("dev",C["panel"],i) for i in range(40)]
    labels = torch.from_numpy(np.concatenate([p["labels"] for _,p in data])).long()
    return {ev:tensor(np.concatenate([x[:,j] for x,_ in data]))
            for j,ev in enumerate(C["lighting"])},labels


@torch.inference_mode()
def accuracy(model,batches):
    xs,y = batches
    model.eval()
    scores = {str(ev):float((torch.cat([model(x) for x in inputs.split(128)]).argmax(1)==y).float().mean())
              for ev,inputs in xs.items()}
    model.train()
    return scores


def sheet():
    images,p = views("train",101,0)
    examples = images[np.argsort(p["labels"])[::4]]
    out = Image.new("RGB",(848,400),"#182331")
    pen = ImageDraw.Draw(out)
    for j,ev in enumerate(C["lighting"]):
        pen.text((6,100*j+40),f"{ev} EV",fill="white")
        row = np.hstack(examples[:,j])
        out.paste(Image.fromarray(row).resize((768,96),Image.Resampling.NEAREST),(70,100*j))
    out.save(ROOT/"sheet.png")


def train(seed,resume):
    start = time.perf_counter()
    images,ids,free,groups,stats = bank(seed)
    print(stats,flush=True)
    batches = probe()
    prep = time.perf_counter()-start
    path = ROOT/f"pairs-{seed}.pt"
    states = setup(seed,ARMS)
    if resume:
        log,metrics,elapsed = restore(path,seed,states)
    elif C["version"]==11 and not path.exists():
        old = torch.load(ROOT.parent/"v10"/path.name,map_location="cpu",weights_only=False)
        assert old["config"]==dict(C,version=10,steps=500,lesson=25)
        assert old["step"]==500 and old["seed"]==seed
        old["config"] = C
        torch.save(old,path)
        log,metrics,elapsed = restore(path,seed,states)
    else:
        if path.exists():
            raise FileExistsError("Use --resume")
        log,metrics,elapsed = [],[],0
    start = time.perf_counter()
    for i in range(len(log),C["steps"]):
        step = i+1
        targets = torch.from_numpy(ids[groups[i]//4]//200).long()
        shared = tensor(images[groups[i]])
        shuffled = tensor(images[free[i]])
        entry = dict(step=step,arms={})
        # Rotate execution order to spread timing effects across arms.
        for name in ARMS[i%4:]+ARMS[:i%4]:
            m,opt = states[name]
            x = shuffled if name=="shuffled" else shared
            t = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            z = m[:-1](x)
            ce = F.cross_entropy(m[-1](z),targets)
            extra = 0.
            penalty = None
            loss = ce
            if name in ("true","mismatch"):
                tick = time.perf_counter()
                penalty = distance(z,name=="mismatch")
                loss = ce+C["weight"]*penalty
                extra = time.perf_counter()-tick
            loss.backward()
            opt.step()
            entry["arms"][name] = dict(seconds=time.perf_counter()-t,extra=extra,
                ce=ce.item(),distance=None if penalty is None else penalty.item())
        log.append(entry)
        if step%100==0:
            scores = {a:accuracy(m,batches) for a,(m,_) in states.items()}
            metrics.append(dict(step=step,scores=scores))
            print(step,scores,flush=True)
        if step%C["lesson"]==0:
            save(path,seed,states,log,metrics,elapsed+time.perf_counter()-start)
    times = {a:{k:sum(e["arms"][a][k] for e in log) for k in ("seconds","extra")} for a in ARMS}
    result = dict(config=C,seed=seed,audit=stats,seconds=elapsed+time.perf_counter()-start,
                  preparation=prep,timing=times,metrics=metrics)
    (ROOT/f"pairs-{seed}.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=C["seeds"],default=101)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--inspect",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.inspect:
        sheet()
        print(bank(args.seed)[-1])
    else:
        train(args.seed,args.resume)
