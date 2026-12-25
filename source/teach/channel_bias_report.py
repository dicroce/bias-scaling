"""8F. Verify 8E, compare capacity and average selected channel outputs."""
import csv
import json
from pathlib import Path
import torch
from .channel_bias import C,OUT,SEEDS,WIDTHS,controls,classify,average
from .layer_bias import controls as reference, classify_layers, frozen,features,write
from .layer_bias_report import load_weights,report,LEVELS,panel

POOLS = {"avg1":(1,), "avg23":(2,3), "avg_all":(1,2,3)}
METHODS = ("triple","wide",*POOLS,"channel")


@torch.inference_mode()
def score():
    previous = json.loads(Path("evidence/8E/weights.json").read_text())
    current = json.loads((OUT/"weights.json").read_text())
    with Path("evidence/8E/scores.csv").open() as f:
        ref = {(int(r["seed"]),int(r["ev"]),int(r["rep"])):int(r["hits"])
               for r in csv.DictReader(f) if r["method"]=="triple"}
    rows,stats = [],[]
    for ev in LEVELS:
        x,y = panel(ev)
        for seed in SEEDS:
            m,state = frozen(seed)
            triple = load_weights(reference(seed),previous[str(seed)])["triple"]
            nets = load_weights(controls(seed),current[str(seed)])
            pred = {k:[] for k in METHODS}
            values = []
            for b in x.split(128):
                z,s = features(m,b)
                pred["triple"].append(classify_layers(m,z,triple(s)).argmax(1))
                a = nets["channel"](s)
                values.append(a)
                gains = {"wide":nets["wide"](s),"channel":a}
                gains.update({k:average(a,layers) for k,layers in POOLS.items()})
                for k,g in gains.items():
                    pred[k].append(classify(m,z,g).argmax(1))
            for rep,a in enumerate(torch.cat(values).split(len(y))):
                for layer,v in enumerate(a.split(WIDTHS,dim=1),1):
                    stats.append(dict(seed=seed,ev=ev,rep=rep,layer=layer,mean=v.mean().item(),
                                      sd=v.std(1,unbiased=False).mean().item(),
                                      low=v.amin(1).mean().item(),high=v.amax(1).mean().item()))
            for k,parts in pred.items():
                hits = (torch.cat(parts).reshape(-1,len(y))==y).sum(1).tolist()
                if k=="triple":
                    assert hits==[ref[seed,ev,j] for j in range(4)]
                if ev==-16:
                    assert hits[0]==160
                for j,n in enumerate(hits):
                    rows.append(dict(seed=seed,ev=ev,method=k,rep=j,hits=n,total=len(y)))
            assert all(torch.equal(v,state[k]) for k,v in m.state_dict().items())
        print(ev,flush=True)
    write(OUT/"scores.csv",rows)
    write(OUT/"control.csv",stats)
    return rows


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    report(score(),METHODS,OUT)
