"""Experiment 8A. Train architecture controls on a common fixed mixture."""
import hashlib
import torch
from torch import nn
from .transfer import residual, Stage, C, ROOT, student, draw, update
from .retention import write

OUT = ROOT.parent/"v25"
SEEDS = (6901,6902,6903)
ARCHS = ("cnn","wide","first_off","bias_free","stride","plain","resnet",
         "batch_norm","cnn_eps","resnet_eps")


class NCHW(nn.Module):
    def forward(self,x):
        return x.contiguous()


def build(arch,seed):
    assert arch in ARCHS
    torch.manual_seed(seed)
    if arch in ("plain","resnet","batch_norm","resnet_eps"):
        m = residual()
        for i,stage in enumerate(m[:3]):
            if arch=="plain":
                m[i] = nn.Sequential(NCHW(),stage.body,nn.ReLU())
            if arch=="batch_norm":
                for k in (1,4):
                    stage.body[k] = nn.BatchNorm2d(stage.body[k].num_channels)
    elif arch=="wide":
        layers = []
        for n,w in zip((3,28,56),(28,56,112)):
            layers.extend([nn.Conv2d(n,w,3,padding=1),nn.GroupNorm(4,w),
                           nn.ReLU(),nn.MaxPool2d(2)])
        m = nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(112,8))
    else:
        m = student()
        if arch=="first_off":
            m[0].bias = None
        if arch in ("bias_free","stride"):
            for i in (0,4,8):
                m[i].bias = None
                if arch=="stride":
                    m[i].stride = (2,2)
                    m[i+3] = nn.Identity()
        if arch=="stride":
            m = nn.Sequential(NCHW(),m)
    if arch.endswith("_eps"):
        for layer in m.modules():
            if isinstance(layer,nn.GroupNorm):
                layer.eps = 1e-8
    return m


def train(seed):
    stream = []
    for i in range(500):
        p,b = draw(seed,i,only="mixed")
        stream.append((b["mixed"],p["labels"]))
    rows = []
    for arch in ARCHS:
        m = build(arch,seed)
        opt = torch.optim.AdamW(m.parameters(),lr=C["lr"],weight_decay=C["decay"])
        digest = hashlib.sha256()
        for step,(x,y) in enumerate(stream,1):
            digest.update(x.tobytes())
            digest.update(y.tobytes())
            loss = update((m,opt),x,y)
            if step in (100,500):
                torch.save(m.state_dict(),OUT/f"{arch}-{seed}-{step}.pt")
        rows.append(dict(seed=seed,arch=arch,params=sum(p.numel() for p in m.parameters()),
                         digest=digest.hexdigest(),final_loss=loss))
        print(seed,arch,rows[-1]["params"],round(loss,4),flush=True)
    assert len({r["digest"] for r in rows})==1
    return rows


if __name__=="__main__":
    assert C["version"]==20 and C["steps"]==500
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    write(OUT/"training.csv",[row for seed in SEEDS for row in train(seed)])
