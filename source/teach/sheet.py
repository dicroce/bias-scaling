import json
import numpy as np
from PIL import Image
from .manifest import IDS, ROOT
from .render import render


def sheet():
    (ROOT/"manifest.json").write_text(json.dumps({k:v.tolist() for k,v in IDS.items()}))
    b = render("train", 101, 0)
    order = np.argsort(b["labels"])[::4]
    rows = [np.hstack(b[k][order]) for k in ("silhouette","typical","random","typical_ev","background")]
    Image.fromarray(np.vstack(rows)).resize((1024,640), Image.Resampling.NEAREST).save(ROOT/"sheet.png")
    families = b.pop("families")
    np.savez(ROOT/"sample.npz", **b, **{k+"_family":v for k,v in families.items()})


if __name__ == "__main__":
    sheet()

