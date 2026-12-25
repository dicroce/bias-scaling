"""Paired building and nonbuilding designs for study 1C."""
from functools import lru_cache
import numpy as np
from .manifest import C
from .render import encode

KINDS = ("scaffold","sign","bank")
ARMS = ("full","varied")
PALETTE = np.array([[.24,.32,.47],[.50,.23,.14],[.39,.40,.36],[.27,.39,.29]],"f")


def splits():
    ids = np.arange(sum(C["pairs"].values())).reshape(-1,3)
    np.random.default_rng(C["world"]).shuffle(ids)
    parts = np.split(ids.ravel(),np.cumsum(list(C["pairs"].values()))[:-1])
    return dict(zip(C["pairs"],parts))


def paint(rng, xy, w, h, building, kind, style):
    x,y = xy.T
    left,right = x.min()-1,x.max()+w
    top,bottom = y.min()-1,y.max()+h
    sky = rng.uniform(.045,.115)*np.array([.7,.9,1.2],"f")
    img = np.broadcast_to(sky,(32,32,3)).copy()
    base = PALETTE[rng.integers(4)]*rng.uniform(.72,1.15)
    material = rng.integers(3)
    if building:
        img[top:bottom+1,left:right+1] = base
        if style==0:
            img[top:bottom+1,left::max(right-left,1)][:,:2] *= .55
        elif style==1:
            img[top:bottom+1:3,left:right+1] *= .66
        elif style==2:
            img[top:bottom+1,left:right+1:4] *= .63
        else:
            # Transfer-only facade with alternating broad double-floor bands.
            for row in range(top,bottom+1,8):
                img[row:min(row+4,bottom+1),left:right+1] *= .45
        img[bottom+1:,left:right+1] = base*.66
    elif kind=="sign":
        img[top:bottom+1,left:right+1] = base
        img[bottom+1:,15:17] = base*.6
    else:
        img[top:,left+1:right+1:max(2,right-left-1)] = base
        for row in np.unique(y):
            img[row,left:right+1] = base
        if kind=="bank":
            img[bottom:,15:17] = base
    if material==1:
        img *= rng.uniform(.8,1.2,(32,32,1)).astype("f")
    elif material==2:
        img *= np.linspace(.6,1.3,32,dtype="f")[None,:,None]
    for xx,yy in xy:
        img[yy:yy+h,xx:xx+w] = base*.065
    return img


@lru_cache(None)
def design(i):
    split = next(k for k,v in splits().items() if i in v)
    if split=="sealed":
        raise ValueError("Sealed designs unavailable")
    rng = np.random.default_rng([C["world"],int(i)])
    rows = int(rng.choice([8,10]))
    cols = int(rng.choice([4,5]))
    w,h = rng.integers(1,3,2)
    dx,dy = rng.integers(3,5), (3 if rows==10 else rng.integers(3,5))
    xx,yy = np.meshgrid(np.arange(cols)*dx,np.arange(rows)*dy)
    grid = np.stack((xx.ravel(),yy.ravel()),1)
    grid += (30-grid.max(0))//2
    kind = KINDS[i%3]
    other = grid.copy()
    if kind=="sign":
        other = other[:,::-1].copy()
    if kind=="bank":
        other[:,0] += np.where(np.arange(rows*cols)//cols%2,2,-2)
    # Both members have the same count, total emission, spot dimensions and pose.
    xy = np.stack([other,grid])
    lo = np.maximum(-2,1-xy.min((0,1)))
    hi = np.minimum(2,31-np.array([w,h])-xy.max((0,1)))
    xy += rng.integers(lo,hi+1)
    style = 3 if split=="transfer" else rng.integers(3)
    bodies = np.stack([paint(rng,pts,w,h,j,kind,style) for j,pts in enumerate(xy)])
    lights = rng.uniform(.52,.86)*np.array([1,.89,.65],"f")
    pixels = np.stack([xy+[x,y] for x in range(w) for y in range(h)],axis=2)
    return bodies, pixels, lights, rows, cols


def activation(rows,cols,seed,mode):
    rng = np.random.default_rng(seed)
    if mode in ("random","matched"):
        order = rng.permutation(rows*cols)
    elif mode=="floors":
        order = (rng.permutation(rows)[:,None]*cols+np.arange(cols)).ravel()
    else:
        raise ValueError(mode)
    return np.argsort(order)


def pair(i, seed, mode, percent, ambient):
    bodies, pixels, lights, rows, cols = design(int(i))
    rank = activation(rows,cols,seed,mode)
    count = int(np.floor(percent*rows*cols/100+.5))
    if mode in ("floors","matched"):
        count = int(np.floor(percent*rows/100+.5))*cols
    x,y = pixels[:,rank<count].transpose(3,0,1,2)
    image = bodies*ambient
    image[np.arange(2)[:,None,None],y,x] += lights
    return encode(image),count,rows*cols


TRAIN = None


def draw(split,seed,index):
    global TRAIN
    if split!="train":
        raise ValueError(split)
    if TRAIN is None:
        TRAIN = splits()["train"]
    rng = np.random.default_rng([seed,index,C["world"]])
    ids = rng.choice(TRAIN,C["batch"]//2,replace=False)
    arms = {k:[] for k in ARMS}
    for i in ids:
        a = rng.choice(list(C["ambient"].values()))
        mode = rng.choice(["random","floors"])
        fraction = rng.choice(C["levels"][:-1])
        for k,pct in zip(ARMS,(100,fraction)):
            arms[k].append(pair(i,[seed,index,int(i)],mode,pct,a)[0])
    return dict(ids=np.repeat(ids,2)*2+np.tile([0,1],len(ids)),labels=np.tile([0,1],len(ids)),
                **{k:np.concatenate(v) for k,v in arms.items()})
