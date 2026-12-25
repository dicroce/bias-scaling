from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw
from .manifest import C, plan

# Vertices in a 24-unit design square, ordered around the outline.
SHAPES = [
    [(3,1),(13,1),(13,13),(21,15),(23,18),(23,23),(2,23),(2,16)],
    [(1,8),(13,8),(13,2),(24,12),(13,22),(13,16),(1,16)],
    [(0,11),(12,0),(24,11),(21,11),(21,23),(3,23),(3,11)],
    [(8,1),(16,1),(16,8),(23,8),(23,16),(16,16),(16,23),(8,23),(8,16),(1,16),(1,8),(8,8)],
    [(1,16),(11,16),(11,1),(22,13),(14,13),(14,16),(24,16),(19,22),(6,22)],
    [(12,0),(20,9),(17,9),(23,18),(15,18),(15,24),(9,24),(9,18),(1,18),(7,9),(4,9)],
    [(2,1),(7,1),(7,12),(22,12),(22,23),(18,23),(18,16),(6,16),(6,23),(2,23)],
    [(9,0),(15,0),(15,6),(20,10),(20,23),(4,23),(4,10),(9,6)]
]
S = C["size"]
Y, X = np.indices((S, S), dtype=np.float32)


@lru_cache(None)
def outline(identity):
    rng = np.random.default_rng([C["world"], int(identity)])
    pts = np.array(SHAPES[identity//200]) - 12
    return (pts + rng.uniform(-.7, .7, pts.shape))*rng.uniform(.88, 1.04, 2)


def mask(identity, pose):
    dx, dy, theta, scale = pose
    c, s = np.cos(theta*.26), np.sin(theta*.26)
    pts = outline(identity) @ np.array([[c, s], [-s, c]]) * (.93 + .06*scale)
    pts = (pts + [16+dx*1.5, 16+dy*1.5])*S/32
    im = Image.new("L", (6*S, 6*S))
    ImageDraw.Draw(im).polygon((pts*6).round().astype(int).ravel().tolist(), fill=255)
    return np.asarray(im.resize((S, S), Image.Resampling.BOX))


def surface(family, seed):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2*np.pi, (3, len(family), 1, 1)).astype("f")
    freq = rng.uniform(1.05, 1.45, (len(family), 1, 1)).astype("f")
    x, y = X*freq+phase[0], Y*freq+phase[1]
    a, b = np.sin(x), np.sin(y)
    fields = [a, b, np.sin((x+y)*.71), np.sin((x-y)*.71), a*b,
              a+b-1, np.maximum(a,b)-.55, np.sin(x+2.3*b+phase[2])]
    bright = np.choose(family[:, None, None], fields) > 0
    return np.where(bright[..., None], np.float32(.88), np.float32(.14))


def encode(linear):
    # sRGB transfer via lookup table
    return LUT[np.minimum(linear*65535 + .5, 65535).astype(np.uint16)]


u = np.linspace(0, 1, 65536)
LUT = np.rint(255*np.where(u <= .0031308, 12.92*u, 1.055*u**(1/2.4)-.055)).astype("uint8")
ARMS = ("typical", "typical_ev", "random", "random_ev")


def scene(split, seed, index):
    return _scene_from_plan(plan(split, seed, index))


def _scene_from_plan(p):
    m = np.stack([mask(i, v) for i, v in zip(p["ids"], p["pose"])])
    alpha = m[..., None].astype("f")/255
    rng = np.random.default_rng(p["bg_seed"])
    bg = .003 + .009*rng.random((len(m), 1, 1, 3), dtype="f")
    bg = bg + .003*rng.random(alpha.shape, dtype="f")
    return p, m, alpha, bg


def _draw(split, seed, index, *, dev_stops=0):
    p, m, alpha, bg = scene(split, seed, index)
    gain = np.exp2(p["stops"].astype("f"))[:, None, None, None]
    out = dict(families={k:p[k] for k in ("wrong","typical","random")}, **p, masks=m, background=encode(bg))
    dev = split == "dev"
    for key in (("labels", "random", "wrong") if dev else ("typical", "random")):
        rgb = bg*(1-alpha) + alpha*surface(p[key], p["tile_seed"])
        if dev and dev_stops:
            rgb = rgb * (2.0 ** dev_stops)
        out[key if key != "labels" else "familiar"] = encode(rgb)
        if not dev:
            out[key+"_ev"] = encode(rgb*gain)
    out["silhouette"] = np.repeat(m[..., None], 3, axis=-1)
    return out


def boundary(batch, keys):
    # Average absolute sRGB luma difference over adjacent pixels straddling alpha=.5.
    inside = batch["masks"] >= 128
    edge = [np.nonzero(np.diff(inside, axis=d)) for d in (1, 2)]

    total = sum(np.bincount(e[0], minlength=len(inside)) for e in edge)
    values = []
    for k in keys:
        rgb = batch[k]
        diffs = np.zeros(len(inside))
        for d, (i,y,x) in enumerate(edge):
            delta = rgb[i,y,x].astype("f") - rgb[i,y+(d==0),x+(d==1)]
            luma = delta @ np.array([.2126,.7152,.0722], dtype="f")
            diffs += np.bincount(i, np.abs(luma), minlength=len(inside))
        values.append(diffs/total)
    return np.array(values)


def contrast(batch):
    keys = ARMS if "typical_ev" in batch else ("familiar", "random", "wrong")
    return np.min(boundary(batch, keys))


def render(split, seed, index):
    batch = _draw(split, seed, index)
    if contrast(batch) < 10:
        raise ValueError(f"Rejected low-contrast matched batch {split} {seed} {index}")
    return batch

