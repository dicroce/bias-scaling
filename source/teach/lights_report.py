"""Aggregate three development seeds without treating views as independent runs."""
import csv
import json
from statistics import mean
from .manifest import C, ROOT
from .lamps import ARMS
from .lights import CHOICES


def verify(result,arms):
    assert result["config"] == C
    assert [m["step"] for m in result["metrics"]] == list(range(100,1001,100))
    for arm in arms:
        assert result["clean"][arm]["neither"] == .125
        for mode in ("clean","noisy"):
            d = result[mode][arm]
            for key in CHOICES:
                assert abs(d[key]+d[key+"_cue"]+d[key+"_other"]-1)<1e-9


def report(prefix="lights",arms=ARMS):
    results = []
    for seed in C["seeds"]:
        r = json.loads((ROOT/f"{prefix}-{seed}.json").read_text())
        assert r["seed"] == seed
        verify(r,arms)
        results.append(r)
    print([round(r["seconds"],2) for r in results])
    keys = list(results[0]["noisy"][arms[0]])
    with (ROOT/f"{prefix}-scores.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["noise","seed","training",*keys])
        for mode in ("noisy","clean"):
            for arm in arms:
                for r in results:
                    w.writerow([mode,r["seed"],arm,*[r[mode][arm][k] for k in keys]])
                avg = [mean(r[mode][arm][k] for r in results) for k in keys]
                w.writerow([mode,"mean",arm,*avg])
                if mode=="noisy":
                    print(arm, *[round(x*100,2) for x in avg])
    print(*keys)
    with (ROOT/f"{prefix}-learning.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","step","training","fixed","lights","dim_both"])
        for r in results:
            for m in r["metrics"]:
                for arm in arms:
                    d = m["scores"][arm]
                    w.writerow([r["seed"],m["step"],arm,d["fixed"],d["lights"],d["dim_both"]])


if __name__ == "__main__":
    report()
    if (ROOT/"practice-101.json").exists():
        report("practice",("only","mixed"))
