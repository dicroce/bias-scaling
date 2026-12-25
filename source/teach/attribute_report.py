"""Mean metrics across paired training seeds, with no pooling of calibration bins."""
from collections import defaultdict
import csv
import numpy as np
from .manifest import ROOT,C


def report():
    groups = defaultdict(list)
    with (ROOT/"scores.csv").open() as f:
        reader = csv.DictReader(f)
        keys,values = reader.fieldnames[:6],reader.fieldnames[6:]
        keys.remove("seed")
        for r in reader:
            groups[tuple(r[k] for k in keys)].append([float(r[k]) for k in values])
    assert len(groups)==11*9
    with (ROOT/"summary.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(keys+values)
        for k,rows in groups.items():
            assert len(rows)==len(C["seeds"])
            scores = np.mean(rows,axis=0)
            w.writerow([*k,*scores])
            if k[1]=="8" and (k[2] in ("0","off") or k[3]=="mixed"):
                print(*k,*np.round(scores*100,2))


if __name__=="__main__":
    report()
