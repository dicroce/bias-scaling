"""Experiment 1B. Emission is added after lighting the reflective scene."""
import numpy as np
from .manifest import C
from .render import scene, surface, encode, boundary, X, Y

ARMS = ("fixed", "shadow", "dusk", "unrelated", "aligned")


def lamp_image(centers, spots):
    # Rasterize the exact same symmetric patch at both locations without cropping.
    n = len(spots)
    out = np.zeros((n,32,32), "f")
    yy, xx = np.indices((5,5))-2
    for cx, cy in centers.transpose(1,2,0):
        out[np.arange(n)[:,None,None],cy[:,None,None]+yy,cx[:,None,None]+xx] += spots
    return out[...,None]


def batch(split, seed, index, clean=False, *, practice=False):
    dev = split == "dev"
    p, mask, a, bg = scene(split,seed,index)
    y = p["labels"]
    n = len(y)
    rng = np.random.default_rng([seed,index,int(dev),C["lamp_seed"]])
    noise = rng.standard_normal(bg.shape,dtype="f")*C["read_noise"]
    if clean:
        noise.fill(0)

    def capture(light):
        return encode(np.maximum(light+noise,0))

    center = rng.integers(12,20,(n,2))
    width = rng.uniform(.65,.95,(n,1,1))
    power = rng.uniform(.55,.9,(n,1,1))
    spots = (power*np.exp(-((X[:5,:5]-2)**2+(Y[:5,:5]-2)**2)/(2*width**2))).astype("f")
    spots[:, (0,0,4,4), (0,4,0,4)] = 0  # avoid shared corners for the shortest diagonal
    sign = rng.choice([-1,1],n)
    variant = rng.integers(2,size=n)
    def positions(labels, held_out=False):
        # Integer offsets keep the point spread function identical across classes.
        # Disjoint vectors after rasterization, even for short baselines.
        group = labels//4
        diagonal = labels%2
        bank = np.asarray(C["novel_offsets" if held_out else "train_offsets"])
        dx,dy = bank[group,diagonal,variant].T
        x = np.where(diagonal & (sign<0),dy,dx)
        z = np.where(diagonal,np.where(sign<0,dx,dy),dy*sign)
        turn = labels%4 >= 2
        offset = np.stack([np.where(turn,-z,x),np.where(turn,x,z)],1)
        return np.stack([center-offset,center+offset],1)

    loc = positions(y)
    lamps = lamp_image(loc,spots)
    family = p["random"] if dev else p["typical"]
    fg = surface(family,p["tile_seed"])
    body = bg*(1-a)+a*fg
    ev = C["min_ev"]*(.5-p["stops"]/4)
    gain = np.exp2(ev.astype("f"))[:,None,None,None]
    # Hold out the opposite half of the illumination directions for evaluation.
    theta = rng.uniform(0,np.pi,(n,1,1)).astype("f") + (np.pi if dev else 0)
    axis = (X-16)*np.cos(theta)+(Y-16)*np.sin(theta)
    shade = np.clip((axis+rng.uniform(-9,9,(n,1,1)).astype("f"))/5+.5,0,1)[...,None]
    sky = .62 + bg + .12*(axis[...,None]/23)
    def backlit(texture):
        return (1-a)*sky + a*texture*(.002+.18*shade)

    out = dict(ids=p["ids"],labels=y,masks=mask,wrong=p["wrong"],centers=loc,
               ev=ev,theta=theta,spots=spots, fixed=capture(body),shadow=capture(backlit(fg)))
    if boundary(out,["fixed","shadow"]).min() < 10:
        raise ValueError(f"Low contrast in matched directional pair {seed} {index}")
    if not dev:
        if practice:
            # Matched follow-up. Withhold the body on one draw per class per step.
            only = capture(lamps)
            mixed = capture(body*gain+lamps)
            hide = np.array([rng.choice(np.flatnonzero(y==k)) for k in range(8)])
            mixed[hide] = only[hide]
            out.update(only=only,mixed=mixed,hide=hide)
            return out
        other = lamp_image(positions(rng.integers(8,size=n)),spots)
        out.update(dusk=capture(body*gain),unrelated=capture(body*gain+other),
                   aligned=capture(body*gain+lamps))
        return out

    swap = lamp_image(positions(p["wrong"]),spots)
    shifted = positions(y,True)
    shuffled = rng.integers(3,29,(n,2,2))
    while True:
        close = np.abs(shuffled[:,0]-shuffled[:,1]).max(1)<5
        if not close.any():
            break
        shuffled[close,1] = rng.integers(3,29,(close.sum(),2))
    conflict = surface(p["wrong"],p["tile_seed"])
    dim = body*(2.**C["min_ev"])
    out.update(novel_centers=shifted,scramble_centers=shuffled, lights=capture(lamps),
               novel=capture(lamp_image(shifted,spots)), neither=capture(0.),
               scattered=capture(lamp_image(shuffled,spots)), single=capture(lamp_image(loc[np.arange(n),variant][:,None],spots)),
               dim=capture(dim), both=capture(body+lamps), dim_both=capture(dim+lamps),
               swap=capture(body+swap), dim_swap=capture(dim+swap),
               conflict=capture(bg*(1-a)+a*conflict), shadow_conflict=capture(backlit(conflict)))
    return out
