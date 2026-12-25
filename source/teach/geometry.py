"""1D.2. Night-only light patterns, with exact per-view geometric matching."""
from functools import lru_cache
import numpy as np
from .manifest import C
from .windows import splits
from .render import encode

ARMS = ("shortcut","matched")


@lru_cache(None)
def partition():
    return {int(i):key for key,ids in splits().items() for i in ids}


def jitter(grid, side, rng):
    # Move one rectangle at a time. Edge lights retain the coordinate
    # perpendicular to their edge, so the same outage mask spans both boxes.
    moved = grid.copy()
    movable = (grid!=grid.min(0)) & (grid!=grid.max(0))
    shifts = np.array([(x,y) for x in (-1,0,1) for y in (-1,0,1) if x or y])
    for j in rng.permutation(len(grid)):
        for d in rng.permutation(shifts):
            pos = grid[j]+d*movable[j]
            if np.array_equal(pos,grid[j]):
                continue
            clear = (np.abs(moved-pos)>side).any(1)
            clear[j] = True
            if clear.all():
                moved[j] = pos
                break
    return moved


@lru_cache(None)
def template(i):
    split = partition()[i]
    if split=="sealed":
        raise ValueError("Sealed designs unavailable")
    rng = np.random.default_rng([C["world"],int(i)])
    pitch = C["heldout"] if split=="transfer" else int(rng.choice(C["pitches"]))
    rows = 6 if pitch==5 else int(rng.choice([6,8]))
    side = int(rng.integers(1,3))
    # At pitch 3 a full lattice of 2px spots has no slack to move.
    if pitch==3:
        side = 1
    grid = np.indices((rows,4))[::-1].reshape(2,-1).T*pitch
    grid += rng.integers(1,32-side-grid.max(0)+1)
    color = encode(rng.uniform(.45,.9)*np.array([1,.89,.65]))
    xy = np.stack([jitter(grid,side,rng),grid])
    return xy,side,color,pitch


def outage(rng,n,k):
    # Uniform subsets conditional on an occupied light on each of four sides.
    while True:
        ids = rng.choice(n,k,replace=False)
        if ids.min()<4 and ids.max()>=n-4 and (ids%4).min()==0 and (ids%4).max()==3:
            return ids


def paint(xy,side,color):
    out = np.zeros((len(xy),32,32,3),np.uint8)
    x,y = xy.transpose(2,0,1)
    for dy in range(side):
        for dx in range(side):
            out[np.arange(len(xy))[:,None],y+dy,x+dx] = color
    return out


def example(i,seed,level):
    xy,side,color,pitch = template(int(i))
    rng = np.random.default_rng(seed)
    # Same relative selection order for all levels.
    n = xy.shape[1]
    core = outage(rng,n,n//4)
    rest = np.ones(n,bool)
    rest[core] = False
    chosen = np.r_[core,rng.permutation(np.flatnonzero(rest))][:n*level//100]
    return xy[:,chosen],side,color


def draw(split,seed,index):
    if split!="train":
        raise ValueError(split)
    rng = np.random.default_rng([C["world"],seed,index])
    ids = rng.choice(splits()["train"],C["batch"]//2,replace=False)
    shortcut,matched = [],[]
    for j,i in enumerate(ids):
        level = int(rng.choice(C["levels"]))
        xy,side,color = example(i,[seed,index,int(i)],level)
        sign,building = paint(xy,side,color)
        shortcut.extend((sign.transpose(1,0,2),building))
        matched.extend((sign,building) if j%2==0 else
                       (sign.transpose(1,0,2),building.transpose(1,0,2)))
    labels = np.tile([0,1],len(ids))
    return dict(labels=labels,ids=np.repeat(ids,2)*2+labels,
                shortcut=np.stack(shortcut),matched=np.stack(matched))
