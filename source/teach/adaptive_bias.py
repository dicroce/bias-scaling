"""8C. Fresh matched students, then per-image bias control."""
import hashlib
import torch
from .ablation import ROOT,C,build,draw,update,write

OUT = ROOT.parent/"v27"
SEEDS = tuple(range(7001,7006))
METHODS = ("original","quarter","dynamic","first_off")


def dynamic(m,x):
    layer = m[0]
    z = torch.nn.functional.conv2d(x,layer.weight,padding=layer.padding)
    g = z.reshape(len(x),m[1].num_groups,-1)
    rms = (g-g.mean(-1,keepdim=True)).square().mean((1,2)).sqrt()
    alpha = (rms/.12).clamp(max=1)
    h = z+alpha[:,None,None,None]*layer.bias[None,:,None,None]
    for i in range(1,len(m)):
        h = m[i](h)
    return h,alpha


def train(seed):
    models = {a:build(a,seed) for a in ("cnn","first_off")}
    assert all(torch.equal(p,models["cnn"].state_dict()[k])
               for k,p in models["first_off"].state_dict().items())
    states = {a:(m,torch.optim.AdamW(m.parameters(),lr=C["lr"],weight_decay=C["decay"]))
              for a,m in models.items()}
    digests = {a:hashlib.sha256() for a in models}
    losses = {}
    for i in range(500):
        p,b = draw(seed,i,only="mixed")
        x,y = b["mixed"],p["labels"]
        for a,state in states.items():
            digests[a].update(x.tobytes())
            digests[a].update(y.tobytes())
            losses[a] = update(state,x,y)
    assert len({d.hexdigest() for d in digests.values()})==1
    rows = []
    for a,m in models.items():
        path = OUT/f"{a}-{seed}.pt"
        torch.save(m.state_dict(),path)
        rows.append(dict(seed=seed,arch=a,digest=digests[a].hexdigest(),
                         checkpoint=hashlib.sha256(path.read_bytes()).hexdigest(),loss=losses[a]))
    print(seed,losses,flush=True)
    return rows


if __name__=="__main__":
    assert C["version"]==20 and C["steps"]==500
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    write(OUT/"training.csv",[row for seed in SEEDS for row in train(seed)])
