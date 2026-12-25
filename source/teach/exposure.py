"""Experiment 1A. All exposure variants share the linear scene."""
import argparse
import csv
import json
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw
import torch
from .manifest import C, ROOT
from .render import scene, encode, surface, boundary
from .evaluate import tensor
from .train import run, setup, restore

ARMS = ("fixed", "moderate", "expanded", "capped")


def linear(p, alpha, bg, key):
    return bg*(1-alpha) + alpha*surface(p[key], p["tile_seed"])


def draw(split, seed, index):
    p, m, alpha, bg = scene(split, seed, index)
    rgb = linear(p, alpha, bg, "typical")
    limit = C["stops"]
    wide = limit + (p["stops"]-limit)*(limit-C["minimum"])/(2*limit)
    gains = (np.zeros_like(wide), p["stops"], wide, np.maximum(-limit, wide))
    for arm, ev in zip(ARMS, gains):
        p[arm] = encode(rgb*np.exp2(ev.astype("f"))[:, None, None, None])
        if not p[arm].any(axis=(1,2,3)).all():
            raise ValueError(f"Blank matched set {seed} {index} {arm}")
    return p


def panels(stops):
    for i in range(160*C["views"]//C["batch"]):
        p, m, alpha, bg = scene("dev", C["panel"], i)
        rgb = linear(p, alpha, bg, "random")
        images = {ev:encode(rgb * (2.**ev)) for ev in stops}
        images["wrong"] = encode(linear(p, alpha, bg, "wrong"))
        yield p, m, images


def inspect():
    stops = C["curve"] + [-14]
    stats = defaultdict(list)
    classes = defaultdict(lambda: defaultdict(set))
    sheet = Image.new("RGB", (840, len(stops)*96), "#282828")
    pen = ImageDraw.Draw(sheet)
    for i,(p, m, images) in enumerate(panels(stops)):
        contrasts = boundary(dict(images, masks=m), stops)
        for j, ev in enumerate(stops):
            x = images[ev]
            if i in (0,1):
                row = Image.fromarray(np.hstack(x[::8])).resize((384,96), Image.Resampling.NEAREST)
                sheet.paste(row,(72+384*i,96*j))
                pen.text((10,96*j+40), f"{ev:+} EV", fill="white")
            for img,label,c in zip(x,p["labels"],contrasts[j]):
                classes[ev][img.tobytes()].add(int(label))
                stats[ev].append((c,(img==0).mean(),(img==255).mean(),not img.any()))
    sheet.save(ROOT/"exposure.png")
    with (ROOT/"audit.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["EV","mean_boundary","zero_fraction","saturated_fraction","blank_fraction","cross_class_patterns"])
        for ev in stops:
            w.writerow([ev,*np.mean(stats[ev],axis=0),sum(len(v)>1 for v in classes[ev].values())])


def cache(stops):
    return [({k:tensor(v) for k,v in imgs.items()}, torch.from_numpy(p["labels"]),
             torch.from_numpy(p["wrong"])) for p,_,imgs in panels(stops)]


@torch.inference_mode()
def score(model, batches):
    model.eval()
    hits = defaultdict(int)
    total = 0
    for images,y,wrong in batches:
        total += len(y)
        for k,x in images.items():
            pred = model(x).argmax(1)
            if k == "wrong":
                hits["texture"] += (pred==wrong).sum().item()
                k = "shape"
            hits[str(k)] += (pred==y).sum().item()
    hits["other"] = total-hits["texture"]-hits["shape"]
    model.train()
    return {k:v/total for k,v in hits.items()}


def train(seed, resume):
    path = ROOT/f"exposure-{seed}.pt"
    batches = cache([0,C["primary"]])
    _, metrics, elapsed = run(path, seed, ARMS, batches, C["steps"], resume, draw=draw, score=score)
    states = setup(seed, ARMS)
    restore(path, seed, states)
    batches = cache(C["curve"])
    final = {arm:score(model,batches) for arm,(model,_) in states.items()}
    for arm in ARMS:
        for k,v in metrics[-1]["scores"][arm].items():
            assert final[arm][k] == v
    result = dict(seed=seed, config=C, seconds=elapsed, metrics=metrics, final=final)
    (ROOT/f"exposure-{seed}.json").write_text(json.dumps(result, indent=2))
    print(seed, elapsed, final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["inspect","train"])
    parser.add_argument("--seed", type=int, choices=C["seeds"], default=101)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "inspect":
        inspect()
    else:
        train(args.seed, args.resume)
