"""Exploratory positive-only spacing test. Same 12 by 24 span, eight 1px lights."""
import csv
import numpy as np
import torch
from .geometry import paint,ARMS
from .manifest import C,ROOT
from .train import setup,restore
from .evaluate import tensor


def panel():
    images = {}
    for pitch in (3,4):
        rng = np.random.default_rng(386)
        frames = []
        for i in range(480):
            offset = rng.integers([1,1],[19,7])
            color = np.rint(rng.uniform(180,230)*np.array([1,.95,.85])).astype("uint8")
            grid = np.indices((24//pitch+1,12//pitch+1))[::-1].reshape(2,-1).T*pitch
            mask = np.random.default_rng([386,i,pitch])
            while True:
                xy = grid[mask.choice(len(grid),8,replace=False)]
                if tuple(np.ptp(xy,axis=0))==(12,24):
                    break
            x = paint((xy+offset)[None],1,color)[0]
            frames.extend((x,x.transpose(1,0,2)))
        images[pitch] = np.stack(frames)
    for a,b in zip(images[3],images[4]):
        assert np.array_equal(a.sum((0,1)),b.sum((0,1)))
        for bound in (np.min,np.max):
            assert np.array_equal(bound(np.argwhere(a[:,:,0]),0),bound(np.argwhere(b[:,:,0]),0))
    return images


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    images = panel()
    with (ROOT/"spacing.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","arm","spacing","building_call_rate"])
        for s in C["seeds"]:
            states = setup(s,ARMS)
            restore(ROOT/f"geometry-{s}.pt",s,states)
            for arm,(model,_) in states.items():
                model.eval()
                for pitch,x in images.items():
                    out = torch.cat([model(chunk) for chunk in tensor(x).split(128)])
                    rate = out.argmax(1).double().mean().item()
                    print(s,arm,pitch,rate)
                    w.writerow([s,arm,pitch,rate])


if __name__=="__main__":
    main()
