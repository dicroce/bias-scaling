"""Train shared-feature students for recognition and three attributes."""
import argparse
import json
from functools import partial
import numpy as np
from PIL import Image,ImageDraw
import torch
from torch.nn.functional import cross_entropy
from .manifest import C, ROOT
from .attributes import design, emission, render, draw, HEADS, WIDTHS
from .windows import splits
from .train import run
from .evaluate import tensor

ARMS = ("day","mixed","recognition")


def loss(logits,labels,only=False):
    # Slices of a single linear map are independent heads on the same features.
    parts = logits.split(WIDTHS,1)
    terms = [cross_entropy(parts[0],labels[:,0])]
    if not only:
        pos = labels[:,0]==1
        terms.extend(cross_entropy(parts[k][pos],labels[pos,k]) for k in range(1,4))
    return torch.stack(terms).mean()


def check():
    ids = splits()
    (ROOT/"designs.json").write_text(json.dumps({k:v.tolist() for k,v in ids.items()}))
    count = 0
    for split in ("train","dev","transfer"):
        for i in ids[split]:
            bodies,pixels,_,_ = design(i)
            assert pixels.min()>=0 and pixels.max()<32
            lamps = emission(i,[C["panel"],int(i),0],8)
            assert (lamps[:,:,:,0]>0).sum()==16*pixels.shape[2]
            day = render(bodies[1],lamps[1],0)
            night = render(bodies[1],lamps[1],None)
            assert len({x.tobytes() for x in day.reshape(-1,32,32,3)})==12
            assert (night==night[0,0]).all()
            count += 1
    sheet = Image.new("RGB",(940,6*108),"#182331")
    pen = ImageDraw.Draw(sheet)
    i = ids["dev"][0]
    bodies,_,_,_ = design(i)
    light = emission(i,[C["panel"],int(i),0],8)[1]
    for row,ev in enumerate(C["test_ev"]):
        pen.text((8,108*row+46),"Lights only" if ev is None else f"{ev} EV",fill="white")
        for j,(color,mat) in enumerate([(0,0),(1,0),(2,0),(3,0),(0,1),(0,2),(1,1),(1,2)]):
            im = Image.fromarray(render(bodies[1,color,mat],light,ev))
            sheet.paste(im.resize((100,100),Image.Resampling.NEAREST),(100+105*j,108*row))
    sheet.save(ROOT/"sheet.png")
    print("Verified factorial day/night controls on",count,"designs")


def probes():
    images,labels = [],[]
    for j,i in enumerate(splits()["dev"]):
        body,_,_,floor = design(i)
        color,mat = j%4,(j//4)%3
        lamps = emission(i,[C["panel"],int(i),0],8)
        images.append(render(body[:,color,mat],lamps,0))
        labels.extend([[0,-1,-1,-1],[1,color,mat,floor]])
    return tensor(np.concatenate(images)),torch.tensor(labels)


@torch.inference_mode()
def score(model,batches):
    x,y = batches
    heads = model(x).split(WIDTHS,1)
    return {name:float((pred.argmax(1)[y[:,j]>=0]==y[y[:,j]>=0,j]).float().mean())
            for j,(name,pred) in enumerate(zip(HEADS,heads))}


def train(seed,resume):
    objectives = {a:partial(loss,only=a=="recognition") for a in ARMS}
    _,metrics,seconds = run(ROOT/f"attributes-{seed}.pt",seed,ARMS,probes(),C["steps"],resume,
                            draw=draw,score=score,objectives=objectives)
    for entry in metrics:
        ctrl = entry["scores"]["recognition"]
        entry["scores"]["recognition"] = {"recognition":ctrl["recognition"]}
    (ROOT/f"attributes-{seed}.json").write_text(json.dumps(dict(seed=seed,config=C,metrics=metrics,
                                                       seconds=seconds),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["inspect","train"])
    parser.add_argument("--seed",type=int,choices=C["seeds"],default=101)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action=="inspect":
        check()
    else:
        train(args.seed,args.resume)
