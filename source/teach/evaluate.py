import numpy as np
import torch
from .manifest import C
from .render import render


def tensor(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float()/255


def panel():
    for i in range(160*C["views"]//C["batch"]):
        b = render("dev", C["panel"], i)
        yield {k: tensor(b[k]) for k in ("familiar","random","wrong","silhouette","background")}, b


@torch.no_grad()
def evaluate(model, batches, control=None):
    was_training = model.training
    model.eval()
    scores = {}
    keys = [control] if control else ["familiar", "random", "wrong", "silhouette"]
    for xs, b in batches:
        for k in keys:
            pred = model(xs[k]).argmax(1).numpy()
            hit = pred == b["labels"]
            scores.setdefault("shape" if k == "wrong" else k, []).extend(hit)
            if k == "wrong":
                tex = pred == b["families"]["wrong"]
                scores.setdefault("texture", []).extend(tex)
                scores.setdefault("other", []).extend(~(tex | hit))
    model.train(was_training)
    return {k: float(np.mean(v)) for k,v in scores.items()}

