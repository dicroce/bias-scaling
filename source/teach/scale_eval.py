"""Score held-out pitches, averaging views and orientations inside each design."""
import csv
import time
import numpy as np
import torch
from .manifest import ROOT, C
from .scale import ARMS,panel
from .train import setup,restore
from .windows import splits
from .evaluate import tensor


def tests():
    return dict(anchors=C["anchors"],intermediate=C["held"],outside=C["outside"])


@torch.inference_mode()
def evaluate():
    start = time.perf_counter()
    torch.set_num_threads(4)
    models = {}
    for s in C["seeds"]:
        states = setup(s,ARMS)
        log,_,_ = restore(ROOT/f"scale-{s}.pt",s,states)
        assert len(log)==C["steps"]
        for arm,(m,_) in states.items():
            models[s,arm] = m.eval()
    with (ROOT/"scores.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["split","design","lit","group","pitch","seed","arm","hit","false_alarm","balanced"])
        for split in ("dev","transfer"):
            ids = splits()[split]
            for lit in C["levels"]:
                for group,pitches in tests().items():
                    for pitch in pitches:
                        x = panel(split,pitch,lit)
                        inputs = tensor(x.reshape(-1,32,32,3))
                        for (s,arm),model in models.items():
                            pred = torch.cat([model(part).argmax(1) for part in inputs.split(128)])
                            scores = pred.reshape(len(ids),C["views"],2,2).float().mean((1,2)).numpy()
                            for i,(fa,hit) in zip(ids,scores):
                                w.writerow([split,i,lit,group,pitch,s,arm,hit,fa,(1+hit-fa)/2])
                print(split,lit,round(time.perf_counter()-start,2),flush=True)


def report():
    import collections
    cells = collections.defaultdict(list)
    with (ROOT/"scores.csv").open() as f:
        for r in csv.DictReader(f):
            for pitch in (r["pitch"],r["group"]):
                cells[r["split"],int(r["lit"]),pitch,r["arm"],int(r["seed"])].append(
                    [float(r[k]) for k in ("hit","false_alarm","balanced")])
    with (ROOT/"summary.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["split","lit","pitch","arm","seed","hit","false_alarm","balanced"])
        for split in ("dev","transfer"):
            for lit in C["levels"]:
                for pitch in [*map(str,sorted(sum(tests().values(),[]))),*tests()]:
                    row = []
                    for arm in ARMS:
                        scores = []
                        for seed in C["seeds"]:
                            records = cells[split,lit,pitch,arm,seed]
                            assert len(records)==C["pairs"][split]*len(tests().get(pitch,[0]))
                            avg = np.mean(records,0)
                            scores.append(avg)
                            w.writerow([split,lit,pitch,arm,seed,*avg])
                        result = np.mean(scores,0)
                        w.writerow([split,lit,pitch,arm,"mean",*result])
                        row.append(round(float(result[2])*100,2))
                    if split=="dev" or pitch in tests():
                        print(split,lit,pitch,*row)


if __name__=="__main__":
    evaluate()
    report()
