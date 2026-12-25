"""Average seed-level measurements, preserving the training history."""
import csv
from collections import defaultdict
from statistics import mean
from .manifest import C, ROOT
from .retention import write


def summarize(name, keys, fields, scale=100):
    groups = defaultdict(list)
    for seed in C["seeds"]:
        with (ROOT/f"{name}-{seed}.csv").open() as f:
            for r in csv.DictReader(f):
                assert int(r["seed"])==seed
                groups[tuple(r[k] for k in keys)].append(r)
    rows = []
    for key,group in groups.items():
        assert [int(r["seed"]) for r in group]==C["seeds"]
        values = {k:round(scale*mean(float(r[k]) for r in group),4) for k in fields}
        rows.append(dict(**dict(zip(keys,key)),**values))
    write(ROOT/f"{name}.csv",rows)


if __name__=="__main__":
    assert C["version"]==16
    for name in ("keep","reset"):
        summarize(name,["step","arm"],["0","-3","-6"])
    summarize("heads",["step","arm","updates"],["accuracy"])
    summarize("controls",["arm"],["original","aligned","raw_5","raw_25","raw_100"])
    summarize("layers",["arm","reference","step","layer"],["cka","cosine"],1)
