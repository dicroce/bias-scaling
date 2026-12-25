"""Summarize the matched fork and recovery runs without pooling repeated views."""
from pathlib import Path
import csv
import numpy as np


def read(version, name):
    rows = []
    for seed in (101,202,303):
        with Path(f"runs/v{version}/{name}-{seed}.csv").open() as f:
            data = list(csv.DictReader(f))
        assert all(int(r["seed"])==seed for r in data)
        rows.extend(data)
    return rows


def write(name, rows):
    with Path(name).open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report():
    data = read(14,"fork")
    summary = []
    for h in ("typical","random"):
        for step in (50,200,400):
            for t in (25,50,75):
                gains = {}
                for a in ("ordinary","exposure","shadow","conflict","silhouette"):
                    def scores(k):
                        group = [r for r in data if r["history"]==h and int(r["step"])==step
                                 and int(r["t"])==k and r["lesson"]==a]
                        assert [int(r["seed"]) for r in group]==[101,202,303]
                        return np.array([float(r["0"])*100 for r in group])
                    base = scores(0)
                    gains[a] = scores(t)-base
                means = {k:round(v.mean(),2) for k,v in gains.items()}
                summary.append(dict(history=h,step=step,t=t,base=round(base.mean(),2),**means))
                print(h,step,t,round(float(base.mean()),2),*[float(x) for x in means.values()],
                      "conflict vs ordinary",np.round(gains["conflict"]-gains["ordinary"],2))
    write("runs/v14/gains.csv",summary)
    data = read(15,"replay")
    summary = []
    for step in sorted({int(r["step"]) for r in data}):
        values = {}
        for a in ("easy","no_day","dark_only"):
            group = [r for r in data if r["arm"]==a and int(r["step"])==step]
            assert [int(r["seed"]) for r in group]==[101,202,303]
            values[a] = np.array([float(r["0"])*100 for r in group])
        means = {k:round(v.mean(),2) for k,v in values.items()}
        summary.append(dict(step=step,**means))
        print(step,*[float(x) for x in means.values()],np.round(values["easy"]-values["no_day"],2))
    write("runs/v15/recovery.csv",summary)


if __name__=="__main__":
    report()
