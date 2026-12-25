"""Score 8A from saved weights on shared development images."""
import numpy as np
import torch
from .ablation import ARCHS, SEEDS, OUT, build, C, write
from .render import encode, scene, surface, _draw
from .evaluate import tensor

LEVELS = (0,-3,-6,-8,-10,-12,-16)
PAIRS = (("wide","cnn"),("first_off","cnn"),("bias_free","first_off"),
         ("stride","bias_free"),("plain","stride"),("resnet","plain"),
         ("batch_norm","resnet"),("cnn_eps","cnn"),("resnet_eps","resnet"),
         ("resnet","cnn"))


def sensor(linear,rng):
    counts = rng.poisson(4096*linear) + rng.normal(0,2,linear.shape)
    return encode(np.clip(counts/4096,0,1))


def views(i,ev):
    p,_,a,bg = scene("dev",C["panel"],i)
    rgb = (bg*(1-a)+a*surface(p["random"],p["tile_seed"]))*(2.**ev)
    return rgb,p["labels"]


def panel(ev):
    rgb,y = zip(*(views(i,ev) for i in range(40)))
    linear = np.concatenate(rgb)
    clean = encode(linear)
    assert np.array_equal(clean,np.concatenate([_draw("dev",C["panel"],i,
                          dev_stops=ev)["random"] for i in range(40)]))
    if ev==-16:
        assert not clean.any()
    images = [clean]+[sensor(linear,np.random.default_rng([6950,-ev,r])) for r in range(3)]
    return tensor(np.concatenate(images)),torch.from_numpy(np.concatenate(y))


@torch.inference_mode()
def score():
    rows = []
    for ev in LEVELS:
        x,y = panel(ev)
        for step in ([100,500] if ev==-6 else [500]):
            for arch in ARCHS:
                for seed in SEEDS:
                    m = build(arch,seed).eval()
                    m.load_state_dict(torch.load(OUT/f"{arch}-{seed}-{step}.pt",weights_only=True))
                    batches = (x[:len(y)] if step==100 else x).split(128)
                    pred = torch.cat([m(b).argmax(1) for b in batches]).reshape(-1,len(y))
                    hits = (pred==y).sum(1).tolist()
                    if ev==-16:
                        assert hits[0]==160
                    for j,n in enumerate(hits):
                        rows.append(dict(step=step,ev=ev,arch=arch,seed=seed,rep=j,
                                         condition="noisy" if j else "clean",hits=n,total=len(y)))
                print(ev,step,arch,flush=True)
    write(OUT/"scores.csv",rows)
    return rows


def report(rows):
    summary,paired = [],[]
    for step,ev,condition in sorted({(r["step"],r["ev"],r["condition"]) for r in rows}):
        values = {}
        for arch in ARCHS:
            vals = []
            for seed in SEEDS:
                group = [r for r in rows if (r["step"],r["ev"],r["condition"],r["arch"],r["seed"])
                         ==(step,ev,condition,arch,seed)]
                assert len(group)==(3 if condition=="noisy" else 1)
                vals.append(100*sum(r["hits"] for r in group)/sum(r["total"] for r in group))
            values[arch] = np.array(vals)
            summary.append(dict(step=step,ev=ev,condition=condition,arch=arch,
                                **dict(zip(map(str,SEEDS),vals)),mean=np.mean(vals)))
        if ev==-6 and step==500:
            for a,b in PAIRS:
                diff = values[a]-values[b]
                paired.append(dict(condition=condition,arch=a,reference=b,
                                   **dict(zip(map(str,SEEDS),diff)),mean=diff.mean()))
    write(OUT/"summary.csv",summary)
    write(OUT/"paired.csv",paired)


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    report(score())
