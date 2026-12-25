"""Locked development scores and checks on normalized penultimate features."""
from itertools import combinations
import csv
import json
from statistics import mean
import torch
from torch.nn.functional import normalize
from .pair_train import probe
from .pairing import ARMS
from .manifest import ROOT, C
from .evaluate import evaluate,panel
from .train import setup, restore


@torch.inference_mode()
def results(model,neutral,lighting):
    model.eval()
    xs,y = lighting
    metrics = evaluate(model,neutral)
    features = []
    for ev,x in xs.items():
        z = torch.cat([model[:-1](b) for b in x.split(128)])
        metrics[str(ev)] = (model[-1](z).argmax(1)==y).double().mean().item()
        features.append(normalize(z,dim=1))
    assert abs(metrics["random"]-metrics["0"])<1e-7
    # The dev schedule runs through all eight classes for each of 20 identities.
    labels = y.reshape(20,8,8)
    assert (labels==torch.arange(8)[None,:,None]).all()
    same,peer,other = [],[],[]
    for a,b in combinations(features,2):
        for origin,target in ((a,b),(b,a)):
            origin = origin.reshape(20,8,8,-1)
            target = target.reshape_as(origin)
            for bucket,alt in ((same,target),(peer,target.roll(1,0)),(other,target.roll(1,1))):
                bucket.append((origin-alt).square().sum(-1).mean().item())
    metrics.update(same_scene=mean(same),same_class=mean(peer),different_class=mean(other))
    return metrics


def report():
    torch.set_num_threads(4)
    neutral,lighting = list(panel()),probe()
    rows = []
    with (ROOT/"curve.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","step","arm",*C["lighting"]])
        for s in C["seeds"]:
            states = setup(s,ARMS)
            log,history,_ = restore(ROOT/f"pairs-{s}.pt",s,states)
            assert len(log)==C["steps"]
            info = json.loads((ROOT/f"pairs-{s}.json").read_text())
            for item in history:
                for arm in ARMS:
                    w.writerow([s,item["step"],arm,*[item["scores"][arm][str(ev)] for ev in C["lighting"]]])
            for arm,(model,_) in states.items():
                metrics = results(model,neutral,lighting)
                for k,v in history[-1]["scores"][arm].items():
                    assert abs(v-metrics[k])<1e-6
                penalties = [entry["arms"][arm]["distance"] for entry in log]
                time = info["timing"][arm]
                rows.append(dict(seed=s,arm=arm,**metrics,update_seconds=time["seconds"],
                                 penalty_forward_seconds=time["extra"],
                                 mean_penalty=C["weight"]*mean(v or 0. for v in penalties)))
    with (ROOT/"results.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        for arm in ARMS:
            data = [r for r in rows if r["arm"]==arm]
            avg = {k:mean(r[k] for r in data) for k in list(rows[0])[2:]}
            w.writerow(dict(seed="mean",arm=arm,**avg))
            print(arm, {k:round(v,4) for k,v in avg.items()})


if __name__=="__main__":
    report()
