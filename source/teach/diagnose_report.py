"""Descriptive paired comparisons on the equal-weight perturbation grid."""
import csv
from statistics import mean
from .diagnose import OUT,HIST,LESSONS,POLICIES,C
from .retention import write


def read(name,n):
    rows = []
    for seed in C["seeds"]:
        with (OUT/f"{name}-{seed}.csv").open() as f:
            part = list(csv.DictReader(f))
        assert len(part)==n and all(int(r["seed"])==seed for r in part)
        rows.extend(part)
    return rows


def summarize(g):
    def avg(conditions,key="joint"):
        vals = [float(r[key]) for r in g if r["condition"] in conditions]
        assert len(vals)*9==len(conditions)*len(g)
        return round(100*mean(vals),3)
    new = ["new_"+k for k in LESSONS]
    return dict(clean=avg(["clean"]),practiced=avg(LESSONS),transfer=avg(new),shape=avg(new,"shape"),
                **{k:avg([k]) for k in new})


def report():
    data = read("scores",198)
    choices = read("choices",12)
    first = read("first",72)
    rows,paired,checks = [],[],[]
    for h in (*HIST,"all"):
        for t in ("0","150","200"):
            for a in (POLICIES if t!="0" else ("start",)):
                g = [r for r in data if r["t"]==t and r["policy"]==a and (h=="all" or r["history"]==h)]
                rows.append(dict(history=h,t=t,policy=a,**summarize(g)))
                if h!="all":
                    for seed in C["seeds"]:
                        paired.append(dict(seed=seed,history=h,t=t,policy=a,
                                      **summarize([r for r in g if int(r["seed"])==seed])))
        if h=="all":
            continue
        for seed in C["seeds"]:
            g = [r for r in choices if r["history"]==h and int(r["seed"])==seed]
            assert sorted(r["choice"] for r in g)==sorted(r["replay"] for r in g)
            for r in g:
                assert max(LESSONS,key=lambda k:float(r[k]))==r["choice"]
            for k in LESSONS:
                branch = [r for r in first if r["history"]==h and int(r["seed"])==seed and r["lesson"]==k]
                checks.append(dict(seed=seed,history=h,lesson=k,chosen=int(k==g[0]["choice"]),
                                   bright=round(100*float(next(r["joint"] for r in branch if r["condition"]=="bright")),3),
                                   **summarize(branch)))
    write(OUT/"summary.csv",rows)
    write(OUT/"paired.csv",paired)
    write(OUT/"counterfactual.csv",checks)


if __name__=="__main__":
    assert C["version"]==18
    report()
