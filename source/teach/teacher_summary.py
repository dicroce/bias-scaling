"""Summarize screening estimates in percentage points, preserving seed pairing."""
import csv
from statistics import mean
from .teacher_report import METHODS,ROOT,C
from .retention import write


def read(name):
    with (ROOT/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def summarize():
    results,curves,times = map(read,("results","curves","time"))
    rows = []
    def avg(data,key,scale=100):
        return round(scale*mean(float(r[key]) for r in data if r["method"]==method),4)
    for method in METHODS:
        row = dict(method=method)
        for metric in ("random","familiar","shape","texture","other","silhouette","moderate","dark","worst"):
            row[metric] = avg(results,metric)
        for metric in ("seconds","feedback","decisions"):
            row[metric] = avg(results,metric,1)
        row["time_matched"] = avg(times,"accuracy")
        row["mean_blocks_accuracy"] = avg(curves,"accuracy")
        rows.append(row)
    write(ROOT/"summary.csv",rows)
    best = max((r for r in rows if r["method"] in ("conflict","mixed","ordinary")),key=lambda r:r["random"])["method"]
    paired = []
    for seed in C["seeds"]:
        g = {r["method"]:r for r in results if int(r["seed"])==seed}
        for k in METHODS[1:]:
            paired.append(dict(seed=seed,comparison=k,static_winner=int(k==best),
                               **{m:round(100*(float(g["teacher"][m])-float(g[k][m])),4)
                                  for m in ("random","familiar","dark")}))
    write(ROOT/"paired.csv",paired)


if __name__=="__main__":
    assert C["version"]==20
    summarize()
