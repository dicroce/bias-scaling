import json
import os
from pathlib import Path
import numpy as np

C = json.loads(Path(os.getenv("TEACH_CONFIG", "local.json")).read_text())
ROOT = Path("runs") / f"v{C['version']}"
ROOT.mkdir(parents=True, exist_ok=True)
NAMES = ["boot", "arrow", "house", "cross", "boat", "tree", "chair", "bottle"]
IDS = dict(zip(("train", "feedback", "dev", "sealed"),
               np.split(np.random.default_rng(C["world"]).permuted(
                   np.arange(1600).reshape(8, 200), axis=1), [120, 150, 170], axis=1)))


def plan(split, seed, index):
    if split not in ("train", "dev"):
        raise ValueError("Only training and development draws are available")
    return _draw_plan(seed, index, IDS["dev"] if split == "dev" else None)


def _draw_plan(seed, index, identities):
    dev = identities is not None
    rng = np.random.default_rng([seed, index, int(dev), C["world"]])
    n = C["batch"]
    if dev:
        positions = np.arange(n) + index*n
        ids = identities.T.ravel()[positions // C["views"]]
    else:
        labels = rng.permutation(np.arange(n) % 8)
        ids = IDS["train"][labels, rng.integers(120, size=n)]
    labels = ids // 200
    wrong = (labels + rng.integers(1, 8, n)) % 8
    return dict(ids=ids, labels=labels, wrong=wrong,
                typical=np.where(rng.random(n) < C["typical"], labels, wrong),
                random=rng.integers(8, size=n),
                pose=rng.uniform(-1, 1, (n, 4)),
                stops=rng.uniform(-C["stops"], C["stops"], n),
                bg_seed=rng.integers(2**62), tile_seed=rng.integers(2**62))

