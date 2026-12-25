"""Bound exact-pixel identifiability with the scene and lamp pattern known."""
import csv
from collections import defaultdict,Counter
import numpy as np
from .attributes import design,emission,render
from .manifest import C,ROOT
from .windows import splits


def audit():
    with (ROOT/"ambiguity.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["ev","task","oracle_accuracy","ambiguous_fraction"])
        for ev in C["test_ev"]:
            totals = np.zeros((2,2))
            for i in splits()["dev"]:
                body = design(i)[0][1]
                for v in range(C["views"]):
                    lamp = emission(i,[C["panel"],int(i),v],8)[1]
                    imgs = render(body,lamp,ev)
                    groups = defaultdict(list)
                    for c,m in np.ndindex(4,3):
                        groups[imgs[c,m].tobytes()].append((c,m))
                    for pairs in groups.values():
                        for j,labels in enumerate(zip(*pairs)):
                            freq = Counter(labels)
                            totals[j] += [max(freq.values()),len(labels) if len(freq)>1 else 0]
            totals /= len(splits()["dev"])*C["views"]*12
            print(ev,totals.round(4))
            for task,values in zip(("color","material"),totals):
                w.writerow(["off" if ev is None else ev,task,*values])


if __name__=="__main__":
    audit()
