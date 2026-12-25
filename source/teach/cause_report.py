"""4C descriptive summaries. Per-seed CSVs retain the original fractions."""
import csv
from statistics import mean
from .causes import ARMS,LIGHTS
from .manifest import ROOT,C
from .retention import write

FIELDS = ("shape","light","paint","joint")


def read(name,n):
    rows = []
    for seed in C["seeds"]:
        with (ROOT/f"{name}-{seed}.csv").open() as f:
            part = list(csv.DictReader(f))
        assert len(part)==n and all(int(r["seed"])==seed for r in part)
        rows.extend(part)
    return rows


def average(rows,fields):
    return {k:round(100*mean(float(r[k]) for r in rows),3) for k in fields}


def report():
    data = read("grid",108)
    table = []
    for a in ARMS:
        for e in ("all",*LIGHTS):
            g = [r for r in data if r["arm"]==a and (e=="all" or r["emitter"]==e)]
            table.append(dict(arm=a,emitter=e,**average(g,FIELDS)))
    write(ROOT/"grid.csv",table)
    data = read("intervene",45)
    table = []
    for a in ARMS[1:]:
        for c in ("normal","background","cover"):
            g = [r for r in data if r["arm"]==a and r["change"]==c]
            if g:
                for region in ("all","ambiguous"):
                    s = [r for r in g if region=="all" or
                         (int(r["light_level"])<2 and int(r["material"])>0)]
                    table.append(dict(arm=a,change=c,region=region,
                                      **average(s,(*FIELDS,"darker","lighter_paint"))))
    write(ROOT/"intervene.csv",table)
    data = read("motion",480)
    table = []
    fields = list(data[0])[4:10]+[a+"_"+k for a in ARMS[1:] for k in FIELDS]
    for kind in ("sunset","tunnel"):
        rows = [r for r in data if r["kind"]==kind]
        for t in [-1,*range(0,1280,32)]:
            g = [r for r in rows if t==-1 or int(r["start"])==t]
            assert len(g)==(720 if t==-1 else 18)
            result = dict(kind=kind,start=t,**average(g,fields))
            for a in ARMS[1:]:
                for mix in ("city","forest","road"):
                    prefix = a+"_"+mix
                    rate = sum(int(r[prefix+"_hits"]) for r in g)/sum(int(r[prefix+"_n"]) for r in g)
                    result[prefix] = round(.75*100*rate+.25*result[a+"_joint"],3)
            table.append(result)
    write(ROOT/"motion.csv",table)
    data = read("varied",54)
    table = []
    for a in ARMS[1:]:
        for cover in ("0","1"):
            for factor in ("1.0","0.125"):
                g = [r for r in data if r["arm"]==a and r["cover"]==cover and r["background"]==factor]
                if g:
                    for region in ("all","ambiguous"):
                        s = [r for r in g if region=="all" or
                             (int(r["light_level"])<2 and int(r["material"])>0)]
                        table.append(dict(arm=a,cover=cover,background=factor,region=region,
                                          **average(s,FIELDS)))
    write(ROOT/"varied.csv",table)


if __name__=="__main__":
    assert C["version"]==18
    report()
