"""Evaluate frozen 1C checkpoints, averaging rearrangements and views by design."""
import csv
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from .arrangement import variants, LAYOUTS, EXTRA, LEVEL
from .manifest import ROOT, C
from .windows import ARMS, KINDS, splits
from .train import setup, restore
from .evaluate import tensor

OUT = ROOT/"arrangement"


def reference():
    with Path("evidence/1c/design_scores.csv").open() as f:
        return {(r["split"],int(r["pair"]),int(r["seed"]),r["arm"]):
                [float(r["false_alarm"]),float(r["hit"])] for r in csv.DictReader(f)
                if r["mode"]=="random" and int(r["level"])==LEVEL and r["light"]=="night"}


def sheet():
    im = Image.new("RGB",(840,510),"#182331")
    pen = ImageDraw.Draw(im)
    for col,i in enumerate(splits()["dev"][:3]):
        x = 115+col*243
        pen.text((x,12),"Building",fill="white")
        pen.text((x+117,12),KINDS[i%3].title(),fill="white")
        for j,(key,imgs) in enumerate(variants(i,0).items()):
            if key==EXTRA:
                continue
            y = 36+118*j
            if col==0:
                pen.text((8,y+48),["Original","Shifted rows","Irregular","Scattered"][j],fill="white")
            for offset,img in enumerate(imgs[0,::-1]):
                im.paste(Image.fromarray(img).resize((110,110),Image.Resampling.NEAREST),(x+117*offset,y))
    im.save(OUT/"sheet.png")


@torch.inference_mode()
def evaluate():
    start = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    sheet()
    models = {}
    for seed in C["seeds"]:
        states = setup(seed,ARMS)
        log,_,_ = restore(ROOT/f"window-{seed}.pt",seed,states)
        assert len(log)==C["steps"]
        for arm,(m,_) in states.items():
            models[seed,arm] = m.eval()
    ref = reference()
    checked = 0
    audit = {}
    with (OUT/"pairs.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["split","pair","negative","seed","arm","layout","draw","hit","false_alarm","balanced","flip_rate"])
        for split in ("dev","transfer"):
            ids = splits()[split]
            for offset in range(0,len(ids),10):
                group = ids[offset:offset+10]
                records = [variants(i,v) for i in group for v in range(C["views"])]
                originals = {}
                for layout in (*LAYOUTS,EXTRA):
                    imgs = np.stack([r[layout] for r in records])
                    draws = imgs.shape[1]
                    diff = (imgs != np.stack([r["original"] for r in records])).any(axis=(3,4,5))
                    counts = audit.setdefault(split+"_"+layout,[0,0])
                    counts[0] += int(diff.sum())
                    counts[1] += diff.size
                    x = tensor(imgs.reshape(-1,32,32,3))
                    for (seed,arm),model in models.items():
                        pred = torch.cat([model(chunk).argmax(1) for chunk in x.split(128)])
                        labels = pred.reshape(len(group),C["views"],draws,2)
                        if layout=="original":
                            originals[seed,arm] = labels
                        flips = (labels!=originals[seed,arm]).float().mean((1,3)).numpy()
                        scores = labels.float().mean(1).numpy()
                        for i,choices,changed in zip(group,scores,flips):
                            for draw,(fa,hit) in enumerate(choices):
                                if layout=="original":
                                    assert [fa,hit]==ref[split,i,seed,arm]
                                    checked += 1
                                if i%3==0:
                                    assert fa==hit
                                w.writerow([split,i,KINDS[i%3],seed,arm,layout,draw,hit,fa,(1+hit-fa)/2,changed[draw]])
            print(split,checked,flush=True)
    assert checked==len(ref)
    stats = dict(replayed_pairs=checked,changed_and_total=audit,seconds=time.perf_counter()-start)
    print(stats)
    (OUT/"audit.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    torch.set_num_threads(4)
    evaluate()
