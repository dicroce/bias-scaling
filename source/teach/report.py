import csv
import json
import numpy as np
from .manifest import ROOT, C
from .render import ARMS


def report():
    rows = []
    for seed in C["seeds"]:
        path = ROOT/f"experiment1-{seed}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if data["config"] != C or data["steps"] != C["steps"]:
            raise ValueError(f"Incompatible or partial run {path}")
        for entry in data["metrics"]:
            for arm, scores in entry["scores"].items():
                rows.append(dict(seed=seed, step=entry["step"], arm=arm, **scores))
    if not rows:
        raise ValueError("No completed experiments")
    with (ROOT/"metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    keys = list(rows[0])[3:]
    print("arm", *keys)
    for arm in ARMS:
        final = [r for r in rows if r["arm"] == arm and r["step"] == C["steps"]]
        print(arm, *[f"{np.mean([r[k] for r in final])*100:.2f}" for k in keys])

