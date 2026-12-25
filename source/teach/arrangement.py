"""Experiment 1D. Move intact light rectangles within their original pixel bounds."""
import numpy as np
from .windows import activation, design, pair
from .manifest import C

LAYOUTS = ("original", "rows", "irregular", "scatter")
EXTRA = "transpose"
DRAWS = 4
LEVEL = 25


def shifted(xy, size, rng):
    # Move each occupied row rigidly. Anchor a left and a right edge.
    _, idx = np.unique(xy[:,1], return_inverse=True)
    x = xy[:,0]
    lo = np.full(idx.max()+1,32)
    hi = np.full_like(lo,-1)
    np.minimum.at(lo,idx,x)
    np.maximum.at(hi,idx,x)
    shifts = rng.integers(x.min()-lo, x.max()-hi+1)
    shifts[rng.choice(np.flatnonzero(lo==x.min()))] = 0
    shifts[rng.choice(np.flatnonzero(hi==x.max()))] = 0
    moved = xy.copy()
    moved[:,0] += shifts[idx]
    return moved


def irregular(xy, size, rng):
    # Change intervals while preserving row and column membership and order.
    moved = xy.copy()
    for d in range(2):
        coords, idx = np.unique(xy[:,d],return_inverse=True)
        gaps = np.diff(coords)
        # Staggered banks can have close columns on disjoint rows.
        minimum = np.minimum(gaps, size[d]+1)
        slack = int((gaps-minimum).sum())
        if len(gaps)>1 and slack:
            gaps = minimum+rng.multinomial(slack,np.ones(len(gaps))/len(gaps))
            moved[:,d] = coords[0]+np.r_[0,np.cumsum(gaps)][idx]
    return moved


def scatter(xy, size, rng):
    # Generate from count and bounds alone. The first four rectangles touch
    # the four edges. Sample the rest from all remaining valid origins.
    lo = xy.min(0)
    dx,dy = xy.max(0)-lo
    w,h = size
    for _ in range(500):
        allowed = np.ones((dy+1,dx+1),bool)
        out = []
        for j in range(len(xy)):
            if j<4:
                edge = (allowed[:,0],allowed[:,-1],allowed[0],allowed[-1])[j]
                choices = np.flatnonzero(edge)
                if not len(choices):
                    break
                t = choices[rng.integers(len(choices))]
                x,y = ((0,t),(dx,t),(t,0),(t,dy))[j]
            else:
                choices = np.flatnonzero(allowed)
                if not len(choices):
                    break
                y,x = divmod(choices[rng.integers(len(choices))],dx+1)
            allowed[max(0,y-h):y+h+1,max(0,x-w):x+w+1] = False
            out.append((x,y))
        else:
            return np.asarray(out)+lo
    raise ValueError(f"No packing found for {len(xy)} lights in {dx}x{dy}")


def render(base, xy, size, *, transpose=False):
    w,h = size
    delta = np.abs(xy[:,None]-xy)
    assert np.all(np.any(delta>size,axis=2) | np.eye(len(xy),dtype=bool))
    x,y = xy.T
    coords = np.argwhere(base[:,:,0]>0)
    low = coords.min(0)[::-1]
    high = coords.max(0)[::-1]-size+1
    if transpose:
        low,high = low[::-1],high[::-1]
    assert np.array_equal(xy.min(0),low)
    assert np.array_equal(xy.max(0),high)
    assert np.all(low>=0) and np.all(high+size<=32)
    img = np.zeros_like(base)
    color = base.max(axis=(0,1))
    for i in range(w):
        for j in range(h):
            img[y+j,x+i] = color
    assert np.array_equal(img.sum((0,1)),base.sum((0,1)))
    assert (img[:,:,0]>0).sum()==len(xy)*w*h
    return img


def variants(i, view):
    seed = [C["panel"],int(i),view]
    base,count,_ = pair(i,seed,"random",LEVEL,0)
    _,pixels,_,rows,cols = design(int(i))
    mask = activation(rows,cols,seed,"random")<count
    origins = pixels[:,mask,0,:]
    size = np.ptp(pixels[0,0],axis=0)+1
    result = {"original":base[None]}
    for k,fn in enumerate((shifted,irregular,scatter),1):
        images = []
        for draw in range(DRAWS):
            # Use identical random streams on both sides, including scaffolds.
            images.append([render(b,fn(xy,size,np.random.default_rng([*seed,174,k,draw])),size)
                           for b,xy in zip(base,origins)])
        arr = np.asarray(images)
        if i%3==0:
            assert np.array_equal(arr[:,0],arr[:,1])
        result[LAYOUTS[k]] = arr
    # Exploratory orientation control. Keep individual lights upright.
    result[EXTRA] = np.array([[render(b,xy[:,::-1],size,transpose=True)
                              for b,xy in zip(base,origins)]])
    return result
