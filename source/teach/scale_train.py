"""1D.3 training and preflight checks. Keep only bounded chunks in RAM."""
import argparse
import json
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
from .manifest import C,ROOT
from .scale import ARMS,schedule,panel,raster
from .train import run
from .evaluate import tensor
from .highrise import score


def bank(seed):
    start = time.perf_counter()
    data,orders = schedule(seed)
    np.savez_compressed(ROOT/f"plan-{seed}.npz",**data,**{"order_"+k:v for k,v in orders.items()})
    n = len(data["ids"])
    maps = {}
    for key in ARMS[:3]:
        arr = np.memmap(ROOT/f"{key}-{seed}.bin","uint8","w+",shape=(n,2,32,32,3))
        for i in range(0,n,256):
            sub = {k:v[i:i+256] for k,v in data.items()}
            arr[i:i+256] = raster(sub,sub[key],sub["pos"],sub["wide"])
        arr.flush()
        maps[key] = arr
    print("Render seconds",time.perf_counter()-start,flush=True)
    def draw(split,s,index):
        if s!=seed or split!="train":
            raise ValueError(split)
        b = C["batch"]//2
        ids = slice(index*b,(index+1)*b)
        out = {k:maps[k if k in maps else "continuous"][order[ids]].reshape(-1,32,32,3)
               for k,order in orders.items()}
        labels = np.tile([0,1],b)
        # Log canonical scene indices. The saved orders recover each arm's batch.
        return dict(**out,ids=2*np.repeat(data["ids"][ids],2)+labels,labels=labels)
    return draw


def inspect():
    pitches = sorted(C["anchors"]+C["held"]+C["outside"])
    sheet = Image.new("RGB",(901,110*len(pitches)),"#17202d")
    pen = ImageDraw.Draw(sheet)
    previous = None
    for row,pitch in enumerate(pitches):
        x = panel("dev",pitch,25)
        assert np.array_equal(x[:,:,0].sum((2,3)),x[:,:,1].sum((2,3)))
        for axis in (2,3):
            active = x.any((axis+1,5))
            for arr in (active,active[:,:,:,::-1]):
                edge = arr.argmax(-1)
                assert np.array_equal(edge[:,:,0],edge[:,:,1])
        if previous is not None:
            assert (x!=previous).any((3,4,5)).all()
        previous = x
        print(pitch,"identical pairs",np.all(x[:,0,0]==x[:,0,1],axis=(1,2,3)).sum())
        pen.text((5,110*row+45),f"{pitch:g} px",fill="white")
        for j in range(4):
            for label in (0,1):
                im = Image.fromarray(x[j*C["views"],j%2,label])
                sheet.paste(im.resize((96,96),Image.Resampling.NEAREST),
                            (64+209*j+99*(1-label),110*row))
    sheet.save(ROOT/"sheet.png")


def train(seed,resume):
    start = time.perf_counter()
    draw = bank(seed)
    ready = time.perf_counter()
    probes = {str(p):tensor(panel("dev",p,25)[::C["views"]].reshape(-1,32,32,3))
              for p in [C["anchors"][1],*C["held"]]}
    _,metrics,seconds = run(ROOT/f"scale-{seed}.pt",seed,ARMS,probes,C["steps"],resume,draw=draw,score=score)
    (ROOT/f"scale-{seed}.json").write_text(json.dumps(dict(seed=seed,config=C,metrics=metrics,
                                      seconds=seconds,render=ready-start),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["inspect","train"])
    parser.add_argument("--seed",type=int,choices=C["seeds"],default=101)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action=="inspect":
        inspect()
    else:
        train(args.seed,args.resume)
