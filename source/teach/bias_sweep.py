"""8B. Scale first-layer biases during inference on frozen 8A CNNs."""
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from .ablation import C, SEEDS, OUT as SOURCE, build, write
from .ablation_report import LEVELS, panel

OUT = SOURCE.parent/"v26"
SCALES = (1,.75,.5,.25,.125,.0625,0)


def predict(m,x,scale):
    params = {"0.bias":m[0].bias*scale}
    return torch.cat([torch.func.functional_call(m,params,(b,)).argmax(1) for b in x.split(128)])


def centered_power(x,groups):
    z = x.reshape(len(x),groups,-1)
    return (z-z.mean(-1,keepdim=True)).square().mean()


def relative_scale(m,x):
    layer = m[0]
    groups = m[1].num_groups
    bias = centered_power(layer.bias[None],groups).sqrt().item()
    signal = sum(centered_power(torch.nn.functional.conv2d(
        b,layer.weight,padding=layer.padding),groups).item()*len(b) for b in x.split(128))
    rms = (signal/len(x))**.5
    return dict(image_rms=rms,bias_rms=bias,ratio=rms/bias)


def reference():
    with Path("evidence/8A/scores.csv").open() as f:
        return {(r["arch"],int(r["seed"]),int(r["ev"]),int(r["rep"])) : int(r["hits"])
                for r in csv.DictReader(f) if r["step"]=="500"}


@torch.inference_mode()
def run():
    ref = reference()
    scores,signals = [],[]
    for ev in LEVELS:
        x,y = panel(ev)
        for seed in SEEDS:
            path = SOURCE/f"cnn-{seed}-500.pt"
            state = torch.load(path,weights_only=True)
            m = build("cnn",seed).eval().requires_grad_(False)
            m.load_state_dict(state)
            signals.append(dict(seed=seed,ev=ev,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                **relative_scale(m,x[:len(y)])))
            for scale in SCALES:
                ok = predict(m,x,scale).reshape(-1,len(y))==y
                if scale==1:
                    base = ok
                    assert base.sum(1).tolist()==[ref["cnn",seed,ev,j] for j in range(4)]
                if ev==-16:
                    assert ok[0].sum()==len(y)//8
                for j,hits in enumerate(ok.sum(1).tolist()):
                    gained = int((ok[j]&~base[j]).sum())
                    lost = int((~ok[j]&base[j]).sum())
                    assert hits==ref["cnn",seed,ev,j]+gained-lost
                    scores.append(dict(ev=ev,seed=seed,scale=scale,rep=j,hits=hits,
                                       gained=gained,lost=lost,total=len(y)))
                assert all(torch.equal(v,state[k]) for k,v in m.state_dict().items())
        print(ev,flush=True)
    write(OUT/"scores.csv",scores)
    write(OUT/"signal.csv",signals)
    report(scores,ref)


def report(scores,ref):
    summary,paired = [],[]
    for ev in LEVELS:
        for condition,reps in (("clean",[0]),("noisy",[1,2,3])):
            for scale in SCALES:
                values = []
                for seed in SEEDS:
                    rows = [r for r in scores if r["ev"]==ev and r["seed"]==seed
                            and r["scale"]==scale and r["rep"] in reps]
                    assert len(rows)==len(reps)
                    factor = 100/sum(r["total"] for r in rows)
                    acc = factor*sum(r["hits"] for r in rows)
                    values.append(acc)
                    if scale==0:
                        trained = factor*sum(ref["first_off",seed,ev,j] for j in reps)
                        gain,loss = [factor*sum(r[k] for r in rows) for k in ("gained","lost")]
                        paired.append(dict(ev=ev,condition=condition,seed=seed,zero=acc,
                                           gained=gain,lost=loss,delta=gain-loss,
                                           trained_off=trained,vs_trained=acc-trained))
                summary.append(dict(ev=ev,condition=condition,scale=scale,
                                    **dict(zip(map(str,SEEDS),values)),mean=np.mean(values)))
    write(OUT/"summary.csv",summary)
    write(OUT/"paired.csv",paired)


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    run()
