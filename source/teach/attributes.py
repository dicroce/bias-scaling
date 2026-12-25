"""1E. A factorial set of facades with independently emitted window light."""
from functools import lru_cache
import numpy as np
from .windows import splits, KINDS
from .render import encode
from .manifest import C

COLORS = np.array([[.12,.32,.70],[.70,.16,.10],[.41,.41,.41],[.14,.56,.22]],"f")
HEADS = ("recognition","color","material","floors")
WIDTHS = (2,4,3,3)


@lru_cache(None)
def assignment():
    # Shuffle floor labels separately within each negative type and split.
    table = {}
    rng = np.random.default_rng(C["world"])
    for split,ids in splits().items():
        for k in range(3):
            for j,i in enumerate(rng.permutation(ids[ids%3==k])):
                table[int(i)] = split,j%3
    return table


@lru_cache(None)
def design(i):
    split,floor = assignment()[i]
    if split=="sealed":
        raise ValueError("No access to sealed scenes")
    rng = np.random.default_rng([C["world"],int(i)])
    rows,cols = C["floors"][floor],int(rng.integers(4,6))
    dx = rng.integers(3,5)
    dy = rng.integers(3,1+min(5,28//(rows-1)))
    side = int(rng.integers(1,3))
    grid = np.indices((rows,cols))[::-1].reshape(2,-1).T*[dx,dy]
    grid += (30-grid.max(0))//2
    other = grid.copy()
    kind = KINDS[i%3]
    if kind=="sign":
        other = other[:,::-1].copy()
    if kind=="bank":
        other[:,0] += np.where(np.arange(rows*cols)//cols%2,2,-2)
    xy = np.stack([other,grid])
    xy += rng.integers(np.maximum(-2,1-xy.min((0,1))),
                       np.minimum(2,31-side-xy.max((0,1)))+1)
    pixels = np.stack([xy+[a,b] for a in range(side) for b in range(side)],2)
    sky = np.array([.05,.065,.085],"f")*rng.uniform(.6,1.4)
    light = np.array([1,.89,.65],"f")*rng.uniform(.52,.85)
    y,x = np.indices((32,32))
    style = 3 if split=="transfer" else int(rng.integers(3))
    # A neutral, smooth front, offset brick joints or vertical metal ribs.
    materials = np.stack([np.ones_like(x),np.where((y%3==0)|((x+3*(y//3))%7==0),.32,1),
                          np.where(x%2==0,.34,1)]).astype("f")
    surfaces = []
    for j,pts in enumerate(xy):
        left,top = pts.min(0)-1
        right,bottom = pts.max(0)+side
        rect = (x>=left)&(x<=right)&(y>=top)&(y<=bottom)
        shade = np.ones((32,32),"f")
        if j:
            if style==1:
                shade[:,[left,right]] = .50
            if style==2:
                shade[top:bottom+1:4] = .75
            if style==3:
                shade[top:bottom+1:2] = .60
        elif kind=="sign":
            rect |= (y>bottom)&(abs(x-16)<=1)
        else:
            rect &= np.isin(y,pts[:,1]) | (x==left) | (x==right)
        rgb = np.broadcast_to(sky,(4,3,32,32,3)).copy().astype("f")
        base = COLORS*rng.uniform(.72,1.12)
        rgb[:,:,rect,:] = base[:,None,None,:]*(shade*materials)[:,rect,None]
        xx,yy = pixels[j].reshape(-1,2).T
        rgb[:,:,yy,xx,:] = .012
        surfaces.append(rgb)
    return np.stack(surfaces),pixels,light,floor


def emission(i,seed,count):
    _,pixels,light,_ = design(i)
    selected = np.random.default_rng(seed).permutation(pixels.shape[1])[:count]
    xx,yy = pixels[:,selected].transpose(3,0,1,2)
    lamps = np.zeros((2,32,32,3),"f")
    lamps[np.arange(2)[:,None,None],yy,xx] = light
    return lamps


def render(body,lamps,ev):
    return encode(body*(0. if ev is None else 2.**int(ev))+lamps)


def draw(split,seed,index):
    if split!="train":
        raise ValueError(split)
    rng = np.random.default_rng([seed,index,C["world"]])
    ids = rng.choice(splits()["train"],C["batch"]//2,replace=False)
    day,mixed,labels,hidden = [],[],[],[]
    for i in ids:
        bodies,_,_,floor = design(i)
        colors = rng.integers(4,size=2)
        mats = rng.integers(3,size=2)
        body = bodies[np.arange(2),colors,mats]
        lamps = emission(i,[seed,index,int(i)],rng.choice(C["light_counts"]))
        ev = C["training_ev"][rng.integers(len(C["training_ev"]))]
        hidden.extend([ev is None]*2)
        day.append(render(body,lamps,0))
        mixed.append(render(body,lamps,ev))
        labels.extend([[0,-1,-1,-1],[1,colors[1],mats[1],floor]])
    x = np.concatenate(mixed)
    return dict(hidden=np.array(hidden),day=np.concatenate(day),mixed=x,recognition=x,labels=np.array(labels),
                ids=np.repeat(ids,2)*2+np.tile([0,1],len(ids)))
