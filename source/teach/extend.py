"""Continue all four matched arms from a completed local pilot."""
import json
from pathlib import Path
import torch
from .manifest import ROOT, C


def main():
    base = json.loads(Path("local.json").read_text())
    if C != dict(base, version=2, steps=2*base["steps"], lesson=2*base["lesson"]):
        raise ValueError("Select extended.json and preserve the pilot parameters")
    for seed in C["seeds"]:
        dest = ROOT/f"experiment1-{seed}.pt"
        if dest.exists():
            raise FileExistsError(dest)
        src = ROOT.parent/"v1"/dest.name
        state = torch.load(src, weights_only=False, map_location="cpu")
        if state["config"] != base or state["step"] != base["steps"] or state["seed"] != seed:
            raise ValueError(src)
        state["config"] = C
        torch.save(state, dest)


if __name__ == "__main__":
    main()

