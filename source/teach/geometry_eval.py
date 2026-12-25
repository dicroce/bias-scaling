"""Score both orientations of every scene with frozen 1D.2 models."""
import csv
import json
import time
import numpy as np
import torch
from .geometry_train import layouts, OUT, C, LAYOUTS
from .geometry import ARMS, template, example, paint
from .windows import splits
from .evaluate import tensor
from .train import setup, restore

BOTH = ("original","rows","irregular","scatter","building_only","regular_sign")


def stimuli(i,v,level):
    if level!=C["primary"]:
        return {"original":[paint(*example(i,[C["panel"],int(i),v],level))]}
    trials = [layouts(i,v,level,r) for r in range(C["draws"])]
    result = {k:[d[k] for d in trials] if k in ("rows","irregular","scatter","building_only")
              else [trials[0][k]] for k in LAYOUTS}
    result["sign_only"] = [np.stack([d["scatter"][0],d["original"][1]]) for d in trials]
    return result


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(4)
    start = time.perf_counter()
    models = {}
    for seed in C["seeds"]:
        states = setup(seed,ARMS)
        log,_,_ = restore(OUT/f"geometry-{seed}.pt",seed,states)
        assert len(log)==C["steps"]
        for arm,(m,_) in states.items():
            models[seed,arm] = m.eval()
    changed = {}
    with (OUT/"scores.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["split","design","spacing","side","lit_pct","layout","orientation","seed","arm","hit","false_alarm","balanced"])
        for split in ("dev","transfer"):
            for i in splits()[split]:
                _,side,_,spacing = template(i)
                frames,groups = [],[]
                for level in C["levels"]:
                    views = [stimuli(i,v,level) for v in range(C["views"])]
                    for key in views[0]:
                        images = np.concatenate([r[key] for r in views])
                        if key in ("scatter","rows","irregular"):
                            counters = changed.setdefault(split+"_"+key,[0,0])
                            og = np.repeat(np.concatenate([r["original"] for r in views]),C["draws"],axis=0)
                            counters[0] += int((images!=og).any(axis=(2,3,4)).sum())
                            counters[1] += 2*len(images)
                        for direction in (["tall","wide"] if key in BOTH or key=="sign_only" else ["opposite"]):
                            imgs = images if direction!="wide" else images.transpose(0,1,3,2,4)
                            groups.append((level,key,direction,len(imgs)))
                            frames.append(imgs)
                x = tensor(np.concatenate(frames).reshape(-1,32,32,3))
                for (seed,arm),model in models.items():
                    pred = torch.cat([model(chunk).argmax(1) for chunk in x.split(128)]).numpy().reshape(-1,2)
                    pos = 0
                    for level,key,direction,n in groups:
                        fa,hit = pred[pos:pos+n].mean(0)
                        pos += n
                        if key=="regular_sign":
                            assert fa==hit
                        w.writerow([split,i,spacing,side,level,key,direction,seed,arm,hit,fa,(1+hit-fa)/2])
                    assert pos==len(pred)
            print(split,flush=True)
    audit = dict(seconds=time.perf_counter()-start,changed_and_total=changed)
    print(audit)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))


if __name__=="__main__":
    evaluate()
