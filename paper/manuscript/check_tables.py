"""Cross-check manuscript table values against archived results."""
import re
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
paper = (root/"PAPER.md").read_text(encoding="utf8")
tables = [[line.strip("|").split("|") for line in block.splitlines()[2:]]
          for block in paper.split("\n\n") if block.startswith("|")]


def check(row,values):
    actual = [float(x.strip().replace("\u2212","-")) for x in row[-len(values):]]
    assert all(abs(x-y)<.0051 for x,y in zip(actual,values,strict=True)),(row,values)


def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))


splits,architecture,*tables = tables
recovery,adaptation,differences,transfer,*tables = tables
held = json.loads((root/"evidence/validation/results.json").read_text())
synthetic = held["synthetic"]


def method_values(panel, key):
    row = held[panel]["methods"][key]
    return [*row["mean"],row["overall"]]


for panel,group in zip(("synthetic","photo"),(recovery[:4],recovery[4:]),strict=True):
    for row,key in zip(group,("original","rule","gain","clipped"),strict=True):
        check(row,method_values(panel,key))
for row,key in zip(adaptation,("original","single","triple","wide","static","channel","tuned"),strict=True):
    check(row,method_values("synthetic",key))
for row,key in zip(differences,("static","wide","tuned"),strict=True):
    d = synthetic["contrasts"]["channel-"+key]
    check(row,[d["mean"][3],d["interval"][0][3],d["interval"][1][3],d["mean"][0]])
for row,key in zip(transfer,("single","triple","channel"),strict=True):
    a = synthetic["methods"][key]["overall"]
    d = synthetic["transfers"][key]
    check(row,[a,d["overall"],d["overall"]-a,d["mean"][2]])
for row,n in zip(splits,(120,30,20,30),strict=True):
    check(row,[n,8*n])
for row,(size,bias,controlled) in zip(architecture,[
    ("32 × 32 × 3","—","—"),("32 × 32 × 16","16","16"),("16 × 16 × 16","—","—"),
    ("16 × 16 × 32","32","32"),("8 × 8 × 32","—","—"),("8 × 8 × 64","64","64"),
    ("4 × 4 × 64","—","—"),("64","—","—"),("8","8","0")],strict=True):
    assert [v.strip() for v in row[1:]]==[size,bias,controlled]

normalization, paired, daylight, *tables = tables
for panel, rows in zip(("synthetic","photo"),(normalization[:2],normalization[2:]),strict=True):
    record = json.loads((root/f"evidence/posthoc/{panel}.json").read_text())
    for key in ("original","rule","clipped","gain"):
        assert all(abs(a-b)<1e-9 for a,b in zip(record["scores"][key]["mean"],
                   method_values(panel,key),strict=True))
    for row,key in zip(rows,("encoded","linear"),strict=True):
        check(row,record["scores"][key]["mean"])
    if panel == "synthetic":
        gap=record["comparisons"]["linear-channel"]
        assert len(paired)==4
        for j,row in enumerate(paired):
            check(row,[gap["mean"][j],gap["interval"][0][j],gap["interval"][1][j],gap["wins"][j]])

log=(root/"evidence/posthoc/daylight.txt").read_text().splitlines()
def refit(label,offset=0):
    index=next(i for i,line in enumerate(log) if line.startswith(label))
    return list(map(float,re.search(r"day +([0-9.]+) +1/8 +[0-9.]+ +1/64 +([0-9.]+)",log[index+offset]).groups()))
check(daylight[0], [*method_values("synthetic","original")[0:3:2],*refit("original + linear norm")])
for row,label in zip(daylight[1:],["archived 3-exposure: static","daylight-only fit: static",
        "archived 3-exposure: channel","daylight-only fit: channel","daylight-only fine-tune"],strict=True):
    assert "+ linear norm" in log[next(i for i,t in enumerate(log) if t.startswith(label))+1]
    check(row,[*refit(label),*refit(label,1)])

methods = [("8D",k) for k in ("original","quarter","constant","dynamic","learned")]
methods += [("8F",k) for k in ("triple","wide","channel")]
for row,(exp,k) in zip(tables[0],methods,strict=True):
    data = read("evidence/"+exp+"/summary.csv")
    check(row,[float(next(r["mean"] for r in data if r["method"]==k and r["ev"]==ev
                         and r["condition"]=="clean")) for ev in ["0","-3","-6","mean"]])
data = read("evidence/8H/summary.csv")
for row,k in zip(tables[1],["single","triple","channel"],strict=True):
    d = {r["condition"]:r for r in data if r["method"]==k}
    check(row,[float(d["light_mean"][j]) for j in ("native","transfer","vs_native")]
          +[float(d["dark"]["transfer"])])
data = read("evidence/8G/summary.csv")
for row,k in zip(tables[2],["fog","blur","noise","occlusion","mean","day"],strict=True):
    check(row,[float(r["mean"]) for r in data if r["condition"]==k])
for row,d in zip(tables[4],read("manuscript/seed_intervals.csv"),strict=True):
    check(row,[float(d[j]) for j in ("mean","lower","upper")])
print("Checked development, locked validation and post hoc tables against their records.")
