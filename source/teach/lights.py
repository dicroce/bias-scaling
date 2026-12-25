import argparse
import json
import numpy as np
from PIL import Image, ImageDraw
import torch
from .manifest import C, ROOT
from .lamps import ARMS, batch
from .evaluate import tensor
from .train import setup, run, restore

KEYS = ("fixed","both","dim","dim_both","lights","novel","single","scattered",
        "neither","swap","dim_swap","shadow","conflict","shadow_conflict")
PROBES = ("fixed","lights","dim_both")
CHOICES = ("swap","dim_swap","conflict","shadow_conflict")


def inspect():
    keys = ("fixed","both","dim_both","lights","novel","scattered","neither","swap","shadow")
    sheet = Image.new("RGB",(880,len(keys)*96),"#292929")
    pen = ImageDraw.Draw(sheet)
    for i in range(2):
        b = batch("dev",C["panel"],i)
        if not i:
            np.savez_compressed(ROOT/"sample.npz",**b)
            np.savez_compressed(ROOT/"clean.npz",**batch("dev",C["panel"],i,True))
        for j,k in enumerate(keys):
            pen.text((6,96*j+40),k,fill="white")
            row = Image.fromarray(np.hstack(b[k][::8])).resize((384,96),Image.Resampling.NEAREST)
            sheet.paste(row,(112+i*384,96*j))
    sheet.save(ROOT/"sheet.png")


def panel(keys,clean=False):
    for i in range(160*C["views"]//C["batch"]):
        b = batch("dev",C["panel"],i,clean)
        yield {k:tensor(b[k]) for k in keys},b["labels"],b["wrong"]


@torch.inference_mode()
def score(model,batches):
    hits = {}
    total = 0
    model.eval()
    for xs,y,wrong in batches:
        total += len(y)
        for key,x in xs.items():
            pred = model(x).argmax(1).numpy()
            correct = pred==y
            hits[key] = hits.get(key,0)+int(correct.sum())
            if key in CHOICES:
                for suffix,mask in [("_cue",pred==wrong),("_other",~correct & (pred!=wrong))]:
                    hits[key+suffix] = hits.get(key+suffix,0)+int(mask.sum())
    model.train()
    return {k:v/total for k,v in hits.items()}


def train(seed,resume,arms=ARMS,prefix="lights",draw=batch):
    path = ROOT/f"{prefix}-{seed}.pt"
    _,metrics,seconds = run(path,seed,arms,list(panel(PROBES)),C["steps"],resume,
                            draw=draw,score=score)
    states = setup(seed,arms)
    restore(path,seed,states)
    result = dict(config=C,seed=seed,metrics=metrics,seconds=seconds)
    for clean in (False,True):
        batches = list(panel(KEYS,clean))
        result["clean" if clean else "noisy"] = {k:score(m,batches) for k,(m,_) in states.items()}
        del batches
    for k in arms:
        for probe in PROBES:
            assert result["noisy"][k][probe] == metrics[-1]["scores"][k][probe]
    (ROOT/f"{prefix}-{seed}.json").write_text(json.dumps(result,indent=2))
    print(seconds, result["noisy"][arms[-1]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["train","inspect"])
    parser.add_argument("--seed",type=int,choices=C["seeds"],default=101)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--practice",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "inspect":
        inspect()
    elif args.practice:
        from functools import partial
        train(args.seed,args.resume,("only","mixed"),"practice",partial(batch,practice=True))
    else:
        train(args.seed,args.resume)
