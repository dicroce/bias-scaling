"""Post-screen sanity check of the large low-light architecture gap."""
import numpy as np
import torch
from .transfer import C,OUT,METHODS,SEEDS,filename,initialize,load
from .render import _draw
from .evaluate import tensor
from .pair_train import probe
from .retention import write


@torch.inference_mode()
def check():
    original,labels = probe()
    rows = []
    order = torch.from_numpy(np.random.default_rng(6810).permutation(1280))
    for ev in (-6,-8,-10,-12,-16):
        batches = [_draw("dev",C["panel"],i,dev_stops=ev) for i in range(40)]
        raw = np.concatenate([b["random"] for b in batches])
        x = tensor(raw)
        y = torch.from_numpy(np.concatenate([b["labels"] for b in batches]))
        assert torch.equal(y,labels)
        if ev==-6:
            assert torch.equal(x,original[ev])
        for arch,methods in METHODS.items():
            for seed in SEEDS:
                m = initialize(arch,seed)["student"][0].eval()
                for k in methods:
                    m.load_state_dict(load(filename(arch,seed,k))["arms"]["student"][0])
                    pred = torch.cat([m(batch) for batch in x[order].split(64)]).argmax(1)
                    score = int((pred==y[order]).sum())/len(y)
                    rows.append(dict(ev=ev,peak=int(raw.max()),arch=arch,seed=seed,method=k,accuracy=score))
                    if ev==-16:
                        assert raw.max()==0 and score==.125
            print(ev,raw.max(),arch,round(100*np.mean([r["accuracy"] for r in rows if
                  r["ev"]==ev and r["arch"]==arch and r["method"]=="live"]),2),flush=True)
    write(OUT/"diagnostic.csv",rows)


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    check()
