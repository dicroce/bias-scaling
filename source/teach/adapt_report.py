"""Aggregate each calibration size and each segment of the moving-light test."""
import csv
from collections import defaultdict
import numpy as np
from .adapt import OUT, C, write


def read(kind):
    for seed in C["seeds"]:
        with (OUT/f"{kind}-{seed}.csv").open() as f:
            for r in csv.DictReader(f):
                assert int(r["seed"])==seed
                yield r


def report():
    groups = defaultdict(list)
    for r in read("static"):
        groups[r["arm"],r["method"],int(r["n"])].append(100*float(r["acc"]))
    rows = []
    for (a,m,n),values in groups.items():
        assert len(values)==(96 if n else 3)
        rows.append(dict(arm=a,method=m,n=n,mean=round(np.mean(values),3),
                         p10=round(np.percentile(values,10),3),p90=round(np.percentile(values,90),3)))
    write(OUT/"sizes.csv",rows)
    data = list(read("stream"))
    keys = list(data[0])[5:]
    rows = []
    for block in [*range(10),"all"]:
        group = [r for r in data if block=="all" or int(r["block"])==block]
        assert len(group)==(480 if block=="all" else 48)
        rows.append(dict(block=block,ev=round(float(group[0]["ev"]),2) if block!="all" else "",
                         **{k:round(100*np.mean([float(r[k]) for r in group]),3) for k in keys}))
    write(OUT/"trajectory.csv",rows)


if __name__=="__main__":
    report()
