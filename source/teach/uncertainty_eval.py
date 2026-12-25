"""Factorial evaluation with separate abstention and factual probability scores."""
import csv
import time
from collections import defaultdict
import torch
import numpy as np
from .uncertainty import ARMS,initialize,heads
from .attributes import HEADS,WIDTHS
from .attribute_eval import panel,metrics
from .manifest import C,ROOT
from .windows import splits
from .train import restore

KEYS = ["split","lights","ev","seed","arm","task"]
VALUES = ["accuracy","confidence","wrong90","fraction90","ece","brier","abstain",
          "correct_nonabstaining_share","answer_accuracy","unknown_probability","action_accuracy"]


def measure(z,target,width,hidden):
    prob = z.double().softmax(1)
    action = prob.argmax(1)
    abstain = action==width
    unknown = prob[:,width:].sum(1)
    # Conditional factual scoring assumption: missing evidence implies the
    # balanced prior. Raw abstention decisions are scored separately below.
    factual = prob[:,:width]+unknown[:,None]/width
    confidence,guess = factual.max(1)
    truth = torch.as_tensor(target,dtype=torch.long)
    correct = guess==truth
    brier = (factual-torch.nn.functional.one_hot(truth,width)).square().sum(1).mean()
    scores,groups = metrics(correct.numpy(),confidence.numpy())
    answered = ~abstain
    right = (action==truth)&answered
    selective = float(right.sum()/answered.sum()) if answered.any() else None
    action_ok = abstain if hidden else right
    scores.extend([float(brier),float(abstain.double().mean()),float(right.double().mean()),
                   selective,float(unknown.mean()),float(action_ok.double().mean())])
    return scores,groups


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(4)
    start = time.perf_counter()
    models = {}
    for seed in C["seeds"]:
        states = initialize(seed)
        log,_,_ = restore(ROOT/f"uncertainty-{seed}.pt",seed,states)
        assert len(log)==C["steps"]
        for arm,(m,_) in states.items():
            models[seed,arm] = m.eval()
    with (ROOT/"scores.csv").open("w",newline="") as f,(ROOT/"bins.csv").open("w",newline="") as g:
        out,bins = csv.writer(f),csv.writer(g)
        out.writerow(KEYS+VALUES)
        bins.writerow(KEYS+["lower","n","accuracy","confidence"])
        for split in ("dev","transfer"):
            conditions = [(8,ev) for ev in C["test_ev"]] if split=="dev" else [(8,0),(8,None)]
            if split=="dev":
                conditions.extend((n,None) for n in (0,4,16))
            for count,ev in conditions:
                x,y = panel(splits()[split],count,ev)
                for (seed,arm),model in models.items():
                    z = torch.cat([model(chunk) for chunk in x.split(128)])
                    if ev is None:
                        z = z.repeat_interleave(12,dim=0)
                    for k,h in enumerate(heads(z)):
                        keep = y[:,0]==1 if k else slice(None)
                        hidden = ev is None and k in (1,2)
                        scores,groups = measure(h[keep],y[keep,k],WIDTHS[k],hidden)
                        if hidden or (ev is None and count==0):
                            assert np.isclose(scores[0],1/WIDTHS[k])
                        key = [split,count,"off" if ev is None else ev,seed,arm,HEADS[k]]
                        out.writerow(key+scores)
                        for j,(n,hits,total) in enumerate(groups):
                            if n:
                                bins.writerow(key+[j/10,n,hits/n,total/n])
                print(split,count,ev,round(time.perf_counter()-start,2),flush=True)


def report():
    data = defaultdict(list)
    with (ROOT/"scores.csv").open() as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in KEYS if k!="seed")
            data[key].append([float(r[k]) if r[k] else np.nan for k in VALUES])
    assert len(data)==11*4*4
    with (ROOT/"summary.csv").open("w",newline="") as f:
        out = csv.writer(f)
        out.writerow([k for k in KEYS if k!="seed"]+VALUES)
        for key,records in data.items():
            assert len(records)==len(C["seeds"])
            avg = np.mean(records,0)
            out.writerow([*key,*[None if np.isnan(v) else v for v in avg]])
            if key[:2]==("dev","8") and key[2] in ("0","off"):
                print(*key[2:],*np.round(avg[[0,1,4,5,6,7,9]]*100,2))


if __name__=="__main__":
    evaluate()
    report()
