"""Verify old controls, then export paired observations and aggregate scores."""
import csv
import json
from statistics import mean
from pathlib import Path
from .manifest import ROOT, C
from .exposure import ARMS


def check(seed):
    result = json.loads((ROOT/f"exposure-{seed}.json").read_text())
    assert result["config"] == C and result["seed"] == seed
    assert [m["step"] for m in result["metrics"]] == list(range(100,1001,100))
    with Path("evidence/darkness.csv").open() as f:
        ref = {"typical":"fixed","typical_ev":"moderate"}
        matches = 0
        for row in csv.DictReader(f):
            if int(row["seed"]) == seed and row["arm"] in ref:
                assert result["final"][ref[row["arm"]]][row["stops"]] == float(row["accuracy"])
                matches += 1
        assert matches == 14
    print(seed, round(result["seconds"],2), {k:v["-4"] for k,v in result["final"].items()})
    return result


def report():
    results = [check(s) for s in C["seeds"]]
    keys = list(results[0]["final"]["fixed"])
    with (ROOT/"scores.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","arm",*keys])
        for r in results:
            for arm in ARMS:
                w.writerow([r["seed"],arm,*[r["final"][arm][k] for k in keys]])
        print(keys)
        for arm in ARMS:
            vals = [mean(r["final"][arm][k] for r in results) for k in keys]
            print(arm, *[round(v*100,2) for v in vals])
            w.writerow(["mean",arm,*vals])
    with (ROOT/"learning.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","arm","step","neutral","minus4","shape","texture","other"])
        for r in results:
            for m in r["metrics"]:
                for arm,d in m["scores"].items():
                    w.writerow([r["seed"],arm,m["step"],*[d[k] for k in ("0","-4","shape","texture","other")]])


if __name__ == "__main__":
    report()
