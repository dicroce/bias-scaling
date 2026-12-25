"""Summaries paired within physical design and trained model."""
import csv
from collections import defaultdict
import numpy as np
from .arrangement_eval import OUT, ARMS, KINDS, C, splits
from .arrangement import LAYOUTS, EXTRA, DRAWS


def report():
    data = defaultdict(list)
    with (OUT/"pairs.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["split"],r["arm"],int(r["pair"]),int(r["seed"]),r["layout"]
            data[key].append([float(r[k]) for k in ("hit","false_alarm","balanced","flip_rate")])
    rng = np.random.default_rng(174)
    with (OUT/"summary.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["split","arm","negative","seed","layout","hit","false_alarm","balanced",
                    "flip_rate","change_pp","design_low_pp","design_high_pp"])
        for split in ("dev","transfer"):
            ids = splits()[split]
            for kind in ("all",*KINDS):
                group = ids if kind=="all" else ids[ids%3==KINDS.index(kind)]
                # Resample whole pairs within negative type, keeping seeds and views together.
                strata = [np.flatnonzero(group%3==k) for k in np.unique(group%3)]
                idx = np.hstack([rng.choice(g,(5000,len(g))) for g in strata])
                for arm in ARMS:
                    for layout in (*LAYOUTS,EXTRA):
                        records = [[data[split,arm,i,s,layout] for s in C["seeds"]] for i in group]
                        raw = np.asarray(records)
                        assert raw.shape==(len(group),3,1 if layout in ("original",EXTRA) else DRAWS,4)
                        vals = raw.mean(2)
                        if layout=="original":
                            base = vals
                        delta = 100*(vals[:,:,2]-base[:,:,2])
                        for j,seed in enumerate(C["seeds"]):
                            w.writerow([split,arm,kind,seed,layout,*vals[:,j].mean(0),delta[:,j].mean(),"",""])
                        bounds = np.percentile(delta.mean(1)[idx].mean(1),[2.5,97.5])
                        w.writerow([split,arm,kind,"mean",layout,*vals.mean((0,1)),delta.mean(),*bounds])
                        if kind=="all" or (arm=="varied" and split=="dev"):
                            print(split,kind,arm,layout,*np.round(vals.mean((0,1))*100,2),
                                  "delta",round(delta.mean(),2),np.round(bounds,2))


if __name__=="__main__":
    report()
