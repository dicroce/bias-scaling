"""Summarize per-design hits and false alarms with equal design and seed weights."""
import csv
from collections import defaultdict
from statistics import mean
from .manifest import C, ROOT


def report():
    groups = defaultdict(list)
    with (ROOT/"design_scores.csv").open() as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ("split","mode","level","light","arm"))
            for seed in (row["seed"],"mean"):
                for kind in (row["negative"],"all"):
                    groups[(*key,seed,kind)].append(row)
    assert len(groups)==2*3*6*3*2*4*4
    with (ROOT/"summary.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["split","mode","level","light","arm","seed","negative","fraction","hit","false_alarm","balanced"])
        for key,rows in groups.items():
            split,mode,level,light,arm,seed,kind = key
            expected = C["pairs"][split]//(1 if kind=="all" else 3)
            if seed=="mean":
                expected *= len(C["seeds"])
            assert len(rows)==len(set((r["pair"],r["seed"]) for r in rows))==expected
            fraction = mean(int(r["lit"])/int(r["total"]) for r in rows)
            hit,fa = (mean(float(r[k]) for r in rows) for k in ("hit","false_alarm"))
            acc = (1+hit-fa)/2
            if light=="night" and (kind=="scaffold" or level=="0"):
                assert abs(acc-.5)<1e-9
            w.writerow([*key,fraction,hit,fa,acc])
            if split=="dev" and seed=="mean" and kind=="all" and light=="night":
                print(mode,level,arm,*[round(100*v,2) for v in (fraction,hit,fa,acc)])


if __name__=="__main__":
    report()
