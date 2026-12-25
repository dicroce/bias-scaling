"""Matched light and sign scenes at subpixel spacings for 1D.3."""
from functools import lru_cache
import numpy as np
from .manifest import C
from .windows import splits
from .geometry import outage

ARMS = ("fixed","discrete","continuous","paired","curriculum")
GRID = np.indices((6,4))[::-1].reshape(2,-1).T


@lru_cache(None)
def design(i):
    if i in splits()["sealed"] or not 0<=i<sum(C["pairs"].values()):
        raise ValueError("Design unavailable")
    rng = np.random.default_rng([C["world"],int(i)])
    # Each axis has a common direction of displacement. Adjacent sites remain
    # at least two pixels apart at the smallest spacing, even after jitter.
    shift = rng.integers(0,2,GRID.shape)*rng.choice([-1,1],2)
    shift *= (GRID>0)&(GRID<GRID.max(0))
    color = np.rint(rng.uniform(166,247)*np.array([1,.89,.65])).astype(int)
    return shift,color


def scenes(ids, levels, rng):
    offsets, colors = zip(*(design(int(i)) for i in ids))
    active = np.zeros((len(ids),24),bool)
    for j,level in enumerate(levels):
        core = outage(rng,24,6)
        active[j,core] = True
        extra = rng.permutation(np.flatnonzero(~active[j]))[:24*int(level)//100-6]
        active[j,extra] = True
    return dict(ids=np.array(ids),shift=np.stack(offsets),color=np.stack(colors),active=active)


def raster(data,pitch,pos,wide):
    """Paint bilinear light patches once and translate intact copies for signs."""
    n = len(pos)
    span = np.asarray(pitch).reshape(-1,1)*[3,5]
    origin = .5+pos*(30-span)
    xy = origin[:,None,:]+GRID*(span/[3,5])[:,None,:]
    j,k = np.nonzero(data["active"])
    sites = xy[j,k]
    whole = np.floor(sites).astype(int)
    x,y = (sites-whole).T
    weights = np.stack([(1-x)*(1-y),x*(1-y),(1-x)*y,x*y],1)
    # Cumulative rounding conserves each lamp's RGB sum exactly.
    pixels = np.diff(np.rint(weights.cumsum(1)[:,:,None]*data["color"][j,None,:]),
                     axis=1,prepend=0).astype("uint8")
    result = np.zeros((n,2,32,32,3),"uint8")
    for label,coords in enumerate((whole+data["shift"][j,k],whole)):
        xx,yy = coords.T
        result[j[:,None],label,yy[:,None]+[0,0,1,1],xx[:,None]+[0,1,0,1]] = pixels
    expected = data["active"].sum(1)[:,None]*data["color"]
    assert np.all(result.sum((2,3)) == expected[:,None,:])
    result[wide] = result[wide].transpose(0,1,3,2,4)
    return result


def schedule(seed):
    rng = np.random.default_rng([C["world"],seed])
    n = C["steps"]*C["batch"]//2
    ids = rng.choice(splits()["train"],n//2)
    data = scenes(ids,rng.choice(C["levels"],len(ids)),rng)
    data = {k:v.repeat(2,axis=0) for k,v in data.items()}
    # Two distinct bands per view pair, same scene and independent translations.
    band = rng.integers(3,size=(n//2,2))
    band[:,1] = (band[:,0]+rng.integers(1,3,n//2))%3
    band = band.ravel()
    lo,hi = np.asarray(C["bands"])[band].T
    cont = rng.uniform(lo,hi)
    center = C["anchors"][1]
    data.update(pos=rng.random((n,2)),wide=rng.integers(2,size=n//2).repeat(2).astype(bool),
                fixed=np.full(n,center),discrete=np.take(C["anchors"],band),continuous=cont)
    # Use a common mixed ending for the continuous vs curriculum contrast.
    end = n-C["ending"]*C["batch"]//2
    tail = rng.permutation(np.arange(end,n))
    shuffle = np.r_[rng.permutation(end),tail]
    stages = np.array_split(np.argsort(abs(cont[:end]-center)),3)
    curriculum = np.concatenate([*(rng.permutation(g) for g in stages),tail])
    paired = np.ravel(rng.permutation(n//2)[:,None]*2+[0,1])
    orders = dict(fixed=shuffle,discrete=shuffle,continuous=shuffle,paired=paired,curriculum=curriculum)
    return data,orders


def panel(split,pitch,level):
    if split not in ("dev","transfer"):
        raise ValueError(split)
    rng = np.random.default_rng([C["panel"],C["world"]])
    ids = np.repeat(splits()[split],C["views"])
    data = scenes(ids,np.full(len(ids),level),rng)
    tall = raster(data,pitch,rng.random((len(ids),2)),np.zeros(len(ids),bool))
    return np.stack([tall,tall.transpose(0,1,3,2,4)],1)
