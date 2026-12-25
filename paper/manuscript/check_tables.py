"""Cross-check manuscript table values against archived results."""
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
print("All numerical tables matched archived means and interval file.")
