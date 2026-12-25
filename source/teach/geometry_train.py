"""Train the orientation control and matched students on paired grids."""
import argparse
import json
import numpy as np
from PIL import Image,ImageDraw
import torch
from .manifest import C, ROOT
from .windows import splits
from .geometry import example,draw,paint,template,ARMS
from .train import run
from .evaluate import tensor
from .highrise import score
from .arrangement import scatter,shifted,irregular

OUT = ROOT
LAYOUTS = ("original","rows","irregular","scatter","building_only","regular_sign","shortcut","reversed")


def layouts(i,v,level,rep):
    seed = [C["panel"],int(i),v]
    xy,side,color = example(i,seed,level)
    size = np.array([side,side])
    base = paint(xy,side,color)
    data = {"original":base}
    for j,(name,fn) in enumerate(zip(LAYOUTS[1:4],(shifted,irregular,scatter))):
        # Independent draws for each label, so scattered pairs need not be identical.
        pts = np.stack([fn(points,size,np.random.default_rng([*seed,rep,j,k]))
                        for k,points in enumerate(xy)])
        if name=="rows":
            # Jittered signs may have adjacent occupied rows. Reject a shift
            # if the moved row would touch a lamp on a neighboring row.
            for before,after in zip(xy,pts):
                safe = before.copy()
                for y in np.unique(before[:,1]):
                    mask = before[:,1]==y
                    dist = np.abs(after[mask,None,:]-safe[None,~mask,:])
                    if np.all(np.any(dist>side,axis=2)):
                        safe[mask] = after[mask]
                after[:] = safe
        for points in pts:
            sep = np.abs(points[:,None]-points)
            assert np.all((sep>side).any(2) | np.eye(len(points),dtype=bool)), name
        assert np.array_equal(pts.min(1),xy.min(1)) and np.array_equal(pts.max(1),xy.max(1))
        data[name] = paint(pts,side,color)
    data["building_only"] = np.stack([base[0],data["scatter"][1]])
    data["regular_sign"] = base[[1,1]]
    data["shortcut"] = np.stack([base[0].transpose(1,0,2),base[1]])
    data["reversed"] = np.stack([base[0],base[1].transpose(1,0,2)])
    for key,imgs in data.items():
        assert np.all(imgs.sum((1,2)) == len(xy[0])*side**2*color.astype(int))
    return data


def inspect():
    (OUT/"splits.json").write_text(json.dumps({k:v.tolist() for k,v in splits().items()}))
    sheet = Image.new("RGB",(952,532),"#182331")
    pen = ImageDraw.Draw(sheet)
    for col,i in enumerate(splits()["dev"][:4]):
        x = 112+col*210
        pen.text((x+8,10),"Building",fill="white")
        pen.text((x+120,10),"Sign",fill="white")
        sparse = layouts(i,0,25,0)
        for row,(label,imgs) in enumerate([("All lights",paint(*example(i,[451,int(i),0],100))),
                ("25% lit",sparse["original"]),("Shifted rows",sparse["rows"]),
                ("Uneven gaps",sparse["irregular"]),("Scattered",sparse["scatter"])]):
            y = 28+100*row
            if not col:
                pen.text((6,y+40),label,fill="white")
            for j,img in enumerate(imgs[::-1]):
                if col%2:
                    img = img.transpose(1,0,2)
                sheet.paste(Image.fromarray(img).resize((96,96),Image.Resampling.NEAREST),(x+100*j,y))
    sheet.save(OUT/"sheet.png")
    for split in ("train","dev","transfer"):
        for i in splits()[split]:
            xy,side,_,_ = template(i)
            assert xy.min()>=0 and xy.max()+side<=32
            for points in xy:
                sep = np.abs(points[:,None]-points)
                assert np.all((sep>side).any(2) | np.eye(len(points),dtype=bool))
            for v in range(C["views"]):
                pts,_,_ = example(i,[C["panel"],int(i),v],25)
                assert np.array_equal(pts.min(1),xy.min(1)) and np.array_equal(pts.max(1),xy.max(1))
    print("All template spacing and panel bounds verified")


def train(seed,resume):
    panels = {}
    for pct in [25,100]:
        examples = [paint(*example(i,[C["panel"],int(i),0],pct)) for i in splits()["dev"]]
        tall = np.concatenate(examples)
        panels[str(pct)] = tensor(np.concatenate([tall,tall.transpose(0,2,1,3)]))
    _,metrics,elapsed = run(OUT/f"geometry-{seed}.pt",seed,ARMS,panels,C["steps"],resume,
                            draw=draw,score=score)
    (OUT/f"geometry-{seed}.json").write_text(json.dumps(dict(seed=seed,config=C,metrics=metrics,
                                                            seconds=elapsed),indent=2))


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
