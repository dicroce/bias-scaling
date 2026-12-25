"""Study 1C. Measure paired classification by design and fraction lit."""
import argparse
import csv
import json
import numpy as np
import torch
from PIL import Image, ImageDraw
from .manifest import C, ROOT
from .windows import splits, pair, design, draw, ARMS, KINDS
from .train import run, setup, restore
from .evaluate import tensor


def inspect():
    ids = splits()
    (ROOT/"designs.json").write_text(json.dumps({k:v.tolist() for k,v in ids.items()}))
    sheet = Image.new("RGB",(938,8*104),"#192231")
    pen = ImageDraw.Draw(sheet)
    for j,i in enumerate(ids["dev"][:3]):
        for row,(light,pct) in enumerate([("day",50),("dusk",50)]+[("night",p) for p in C["levels"]]):
            x,_,_ = pair(i,[C["panel"],int(i),0],"random",pct,C["ambient"][light])
            if j==0:
                pen.text((8,row*104+40),f"{light} {pct}%",fill="white")
            for col,im in enumerate(x[::-1]):
                sheet.paste(Image.fromarray(im).resize((96,96),Image.Resampling.NEAREST),
                            (94+280*j+100*col,row*104))
            pen.text((294+j*280,40+row*104),KINDS[i%3],fill="white")
    sheet.save(ROOT/"sheet.png")
    for split in ("train","dev","transfer"):
        for i in ids[split]:
            _,pixels,_,_,_ = design(i)
            for pts in pixels:
                assert pts.min()>=1 and pts.max()<31
                # Distinct windows must have at least one intervening dark pixel.
                occupied = {}
                for j,window in enumerate(pts):
                    for x,y in window:
                        for dx in (-1,0,1):
                            for dy in (-1,0,1):
                                assert occupied.get((x+dx,y+dy),j)==j
                        occupied[x,y] = j
    print("Window spacing verified")


def examples(split,mode,level,light,views):
    for i in splits()[split]:
        for v in range(views):
            yield pair(i,[C["panel"],int(i),v],mode,level,C["ambient"][light])


def panel():
    return {f"{light}_{pct}": tensor(np.concatenate([x for x,_,_ in examples(
        "dev","random",pct,light,2)])) for light,pct in [("day",100),("night",100),("night",25)]}


@torch.inference_mode()
def score(model,batches):
    model.eval()
    result = {}
    for key,images in batches.items():
        label = torch.arange(len(images))%2
        result[key] = (model(images).argmax(1)==label).float().mean().item()
    model.train()
    return result


def train(seed,resume):
    path = ROOT/f"window-{seed}.pt"
    _,metrics,seconds = run(path,seed,ARMS,panel(),C["steps"],resume,draw=draw,score=score)
    (ROOT/f"window-{seed}.json").write_text(json.dumps(dict(seed=seed,config=C,metrics=metrics,
                                                          seconds=seconds),indent=2))


@torch.inference_mode()
def evaluate(seeds):
    models = {}
    for seed in seeds:
        states = setup(seed,ARMS)
        log,_,_ = restore(ROOT/f"window-{seed}.pt",seed,states)
        assert len(log)==C["steps"]
        for arm,(m,_) in states.items():
            models[seed,arm] = m.eval()
    views = C["views"]
    with (ROOT/"design_scores.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["split","mode","level","light","seed","arm","pair","negative","lit","total","hit","false_alarm"])
        for split in ("dev","transfer"):
            ids = splits()[split]
            for mode in ("random","floors","matched"):
                for pct in C["levels"]:
                    for light in C["ambient"]:
                        records = list(examples(split,mode,pct,light,views))
                        images = tensor(np.concatenate([r[0] for r in records]))
                        for (seed,arm),model in models.items():
                            preds = torch.cat([model(chunk).argmax(1) for chunk in images.split(128)])
                            means = preds.reshape(len(ids),views,2).float().mean(1).numpy()
                            for j,(fa,hit) in enumerate(means):
                                i = int(ids[j])
                                if light=="night" and (pct==0 or i%3==0):
                                    assert fa==hit
                                w.writerow([split,mode,pct,light,seed,arm,i,KINDS[i%3],
                                            *records[j*views][1:],hit,fa])
                    print(split,mode,pct,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["inspect","train","evaluate"])
    parser.add_argument("--seed",type=int,choices=C["seeds"])
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action=="inspect":
        inspect()
    elif args.action=="train":
        train(args.seed or 101,args.resume)
    else:
        evaluate([args.seed] if args.seed else C["seeds"])
