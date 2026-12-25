"""Exact enumeration of the empirical paired-seed bootstrap for five seeds."""
import csv
from itertools import product
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def contrast(record,reference):
    with (ROOT/"evidence"/record/"paired.csv").open() as f:
        r, = [r for r in csv.DictReader(f) if r["condition"]=="clean"
              and r["ev"]=="mean" and r["reference"]==reference]
    values = np.array([float(r[str(i)]) for i in range(7001,7006)])
    assert np.isclose(values.mean(),float(r["mean"]))
    means = np.array(list(product(values,repeat=5))).mean(1)
    lo,hi = np.quantile(means,[.025,.975],method="inverted_cdf")
    return dict(record=record,reference=reference,mean=values.mean(),lower=lo,upper=hi)


if __name__=="__main__":
    rows = [contrast(*pair) for pair in [("8D","dynamic"),("8E","single"),
                                         ("8F","triple"),("8F","wide")]]
    with (ROOT/"manuscript"/"seed_intervals.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
