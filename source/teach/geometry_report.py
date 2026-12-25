"""Summarize by design before averaging paired student seeds."""
import csv
from collections import defaultdict
import numpy as np
from .manifest import C, ROOT


def report():
    cells = defaultdict(list)
    with (ROOT/"scores.csv").open() as f:
        for row in csv.DictReader(f):
            k = (row["split"],int(row["lit_pct"]),row["layout"],row["arm"],int(row["design"]),int(row["seed"]))
            cells[k].append([float(row[c]) for c in ("hit","false_alarm","balanced")])
    rng = np.random.default_rng(1823)
    with (ROOT/"summary.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["split","lit_pct","layout","arm","seed","hit","false_alarm","balanced","change_pp","low_pp","high_pp"])
        for split in ("dev","transfer"):
            ids = sorted({k[4] for k in cells if k[0]==split})
            assert len(ids)==C["pairs"][split]
            idx = rng.integers(len(ids),size=(5000,len(ids)))
            for pct in C["levels"]:
                for layout in sorted({k[2] for k in cells if k[1]==pct}):
                    for arm in ("shortcut","matched"):
                        def get(key):
                            data = np.array([[cells[split,pct,key,arm,i,s] for s in C["seeds"]] for i in ids])
                            assert data.shape==(len(ids),3,1 if key in ("shortcut","reversed") else 2,3)
                            return data.mean(2)
                        scores = get(layout)
                        delta = (scores-get("original"))[:,:,2]*100
                        for j,seed in enumerate(C["seeds"]):
                            w.writerow([split,pct,layout,arm,seed,*scores[:,j].mean(0),delta[:,j].mean(),"",""])
                        avg = scores.mean((0,1))
                        bounds = np.percentile(delta.mean(1)[idx].mean(1),[2.5,97.5])
                        w.writerow([split,pct,layout,arm,"mean",*avg,delta.mean(),*bounds])
                        if split=="dev" or layout=="original":
                            print(split,pct,layout,arm,*np.round(100*avg,2),round(delta.mean(),2),np.round(bounds,2))


if __name__=="__main__":
    report()
