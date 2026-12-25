"""5A reward definitions and independent cost calibration."""
import time
import json
import torch
import numpy as np
from .teacher import C,ROOT,LESSONS,setup,feedback,observe,draw,update
from .retention import write

OUT = ROOT.parent/"v21"
METHODS = ("A","B","C","D","E","mixed","conflict","exposure")


def reward(kind,x,y,action,cost):
    x,y = np.array(x),np.array(y)
    delta = y-x
    if kind=="A":
        return float(delta[0])
    if kind=="B":
        return float(delta.mean())
    if kind=="C":
        return float(y.min()-x.min())
    if kind=="D":
        return float(delta.mean()-.25*np.maximum(-delta,0).mean())
    if kind=="E":
        return float(delta.mean()/cost[action])
    raise ValueError(kind)


def calibrate():
    fb = feedback(True)
    results = []
    for r in range(8):
        seed = 6400+r
        states = setup(seed,LESSONS)
        for name in np.random.default_rng(seed).permutation(LESSONS).tolist():
            m = states[name]
            start = time.perf_counter()
            for i in range(25):
                p,x = draw(seed,i,only=name)
                update(m,x[name],p["labels"])
            observe(m[0],fb)
            elapsed = time.perf_counter()-start
            if r:
                results.append(dict(trial=r,lesson=name,seconds=elapsed))
    medians = np.array([np.median([r["seconds"] for r in results if r["lesson"]==k]) for k in LESSONS])
    result = dict(zip(LESSONS,(medians/medians.mean()).tolist()))
    print(result)
    write(OUT/"calibration.csv",results)
    (OUT/"cost.json").write_text(json.dumps(result,indent=2))


def costs():
    d = json.loads((OUT/"cost.json").read_text())
    return [d[k] for k in LESSONS]


if __name__=="__main__":
    assert C["version"]==20
    OUT.mkdir(exist_ok=True)
    if (OUT/"cost.json").exists():
        raise FileExistsError("Calibration is frozen")
    torch.set_num_threads(4)
    calibrate()
