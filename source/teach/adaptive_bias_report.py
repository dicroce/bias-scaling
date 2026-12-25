"""8C. Compare the fixed controller with three controls on shared panels."""
import numpy as np
import torch
from .adaptive_bias import C, OUT, SEEDS, METHODS, build, dynamic, write
from .ablation_report import LEVELS, panel
from .bias_sweep import predict


@torch.inference_mode()
def score():
    rows,controls = [],[]
    for ev in LEVELS:
        x,y = panel(ev)
        for seed in SEEDS:
            preds = {}
            for a in ("cnn","first_off"):
                state = torch.load(OUT/f"{a}-{seed}.pt",weights_only=True)
                m = build(a,seed).eval().requires_grad_(False)
                m.load_state_dict(state)
                key = "original" if a=="cnn" else a
                preds[key] = torch.cat([m(b).argmax(1) for b in x.split(128)])
                if a=="cnn":
                    preds["quarter"] = predict(m,x,.25)
                    logits,alphas = zip(*(dynamic(m,b) for b in x.split(128)))
                    preds["dynamic"] = torch.cat(logits).argmax(1)
                    alpha = torch.cat(alphas)
                    idx = torch.arange(0,len(x),157).flip(0)
                    check,ac = dynamic(m,x[idx])
                    assert torch.allclose(ac,alpha[idx],atol=1e-6)
                    assert torch.equal(check.argmax(1),preds["dynamic"][idx])
                    for rep,v in enumerate(alpha.split(len(y))):
                        q = torch.quantile(v,torch.tensor([.05,.5,.95])).tolist()
                        controls.append(dict(seed=seed,ev=ev,rep=rep,mean=v.mean().item(),
                                             p05=q[0],median=q[1],p95=q[2],full=(v==1).float().mean().item()))
                mismatch = [k for k,v in m.state_dict().items() if not torch.equal(v,state[k])]
                assert not mismatch,(ev,seed,a,mismatch)
            for method in METHODS:
                hits = (preds[method].reshape(-1,len(y))==y).sum(1).tolist()
                if ev==-16:
                    assert hits[0]==160
                for j,n in enumerate(hits):
                    rows.append(dict(seed=seed,ev=ev,method=method,rep=j,hits=n,total=len(y)))
        print(ev,flush=True)
    write(OUT/"scores.csv",rows)
    write(OUT/"control.csv",controls)
    return rows


def summarize(rows):
    summary,paired = [],[]
    for condition,reps in (("clean",[0]),("noisy",[1,2,3])):
        for level in (*LEVELS,"mean"):
            levels = (0,-3,-6) if level=="mean" else (level,)
            scores = {}
            for method in METHODS:
                values = []
                for seed in SEEDS:
                    group = [r for r in rows if r["seed"]==seed and r["ev"] in levels
                             and r["method"]==method and r["rep"] in reps]
                    assert len(group)==len(levels)*len(reps)
                    values.append(100*sum(r["hits"] for r in group)/sum(r["total"] for r in group))
                scores[method] = np.array(values)
                summary.append(dict(condition=condition,ev=level,method=method,
                                    **dict(zip(map(str,SEEDS),values)),mean=np.mean(values)))
            for method in METHODS:
                if method!="dynamic":
                    diff = scores["dynamic"]-scores[method]
                    paired.append(dict(condition=condition,ev=level,reference=method,
                                       **dict(zip(map(str,SEEDS),diff)),mean=diff.mean()))
    write(OUT/"summary.csv",summary)
    write(OUT/"paired.csv",paired)


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    summarize(score())


