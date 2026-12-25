"""Experiment 5 development screen. No teacher receives these measurements."""
import json
import numpy as np
import torch
from .teacher import ROOT,C,setup,LESSONS,N,policy
from .retention import write
from .evaluate import panel,evaluate
from .pair_train import probe,accuracy
from .manifest import IDS

METHODS = ("teacher","initial","progress","random","mixed","ordinary","conflict")


def history(name):
    return json.loads((ROOT/f"{name}.json").read_text())


def audit(name,seed):
    data = torch.load(ROOT/f"{name}.pt",weights_only=False,map_location="cpu")
    assert data["config"]==C and data["step"]==N and data["seed"]==seed
    ids = np.asarray([r["ids"] for r in data["log"]])
    assert ids.shape==(20,800) and np.isin(ids,IDS["train"]).all()
    assert (np.sort(ids.reshape(-1,32)//200,axis=1)==np.repeat(np.arange(8),4)).all()
    return ids


@torch.no_grad()
def neutral(m,dev):
    xs,y = dev
    return float((torch.cat([m(x) for x in xs[0].split(128)]).argmax(1)==y).float().mean())


def screen():
    dev = probe()
    full = list(panel())
    rows,curves,times = [],[],[]
    for seed in C["seeds"]:
        logs = {k:history(f"{k}-{seed}") for k in METHODS}
        budget = min(log[-1]["seconds"] for log in logs.values())
        model = setup(seed,["student"])["student"][0].eval()
        expected = audit(f"teacher-{seed}",seed)
        for k,log in logs.items():
            name = f"{k}-{seed}"
            assert np.array_equal(expected,audit(name,seed))
            block = sum(r["seconds"]<=budget for r in log)
            for t in range(1,N+1):
                model.load_state_dict(torch.load(ROOT/f"{name}-block-{t}.pt",weights_only=True))
                v = neutral(model,dev)
                curves.append(dict(seed=seed,method=k,step=25*t,seconds=log[t-1]["seconds"],accuracy=v))
                if t==block:
                    times.append(dict(seed=seed,method=k,budget=budget,step=25*t,
                                      seconds=log[t-1]["seconds"],accuracy=v))
            result = evaluate(model,full)
            exposure = accuracy(model,dev)
            assert abs(result["random"]-v)<1e-6
            rows.append(dict(seed=seed,method=k,seconds=log[-1]["seconds"],
                             feedback=sum(r["feedback_time"] for r in log),
                             decisions=sum(r["decision"] for r in log),
                             **result,moderate=exposure["-3"],dark=exposure["-6"],
                             worst=min(exposure.values())))
            model.eval()
            print(seed,k,round(100*v,2),block,flush=True)
    write(ROOT/"results.csv",rows)
    write(ROOT/"curves.csv",curves)
    write(ROOT/"time.csv",times)


def training():
    selection = json.loads((ROOT/"selection.json").read_text())
    rows = []
    for j in range(1,31):
        name = f"learn-{6100+j}"
        log = history(name)
        audit(name,6100+j)
        d = torch.load(ROOT/f"policy-{j}.pt",weights_only=False)
        assert abs(sum(r["gain"] for r in log)-log[-1]["after"][-1]+log[0]["before"][-1])<1e-6
        rows.append(dict(episode=j,seconds=log[-1]["seconds"],optimization=d["seconds"],
                         initial=log[0]["before"][-1],final=log[-1]["after"][-1],
                         **{k:sum(r["lesson"]==k for r in log) for k in LESSONS}))
    write(ROOT/"training.csv",rows)
    assert max(selection["checks"],key=lambda r:r["score"])==selection["best"]


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    training()
    screen()
