"""Locked, separate entry points for final fitting and one-time evaluation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch

from . import validation as v
from .validation_analysis import analyze

OUT = Path("runs/final-validation")


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()
    v.require(not git("status", "--porcelain", "--", "teach", "teacher.json",
                      "FINAL_VALIDATION.md", "requirements-win-cpu.txt"), "uncommitted framework")
    v.require(v.C == json.loads(git("show", "59868ff:teacher.json")), "changed settings")
    return dict(commit=git("rev-parse", "HEAD"), config=v.C, python=platform.python_version(),
                dependencies=subprocess.check_output(
                    [sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
                protocol=checksum(Path("FINAL_VALIDATION.md")), archive=checksum(v.ARCHIVE))


def fit_one(seed, photos=None):
    m, base_hash = v.train_base(seed, v.stream(seed, photos), photos is not None)
    models = {"base": m.state_dict()}
    meta = dict(seed=seed, base_digest=base_hash)
    if photos is None:
        nets, tuned, shared = v.adapt(seed, m)
        models.update(heads=nets.state_dict(), tuned=tuned.state_dict())
        meta["paired_digest"] = shared
    for state in models.values():
        v.require(all(torch.isfinite(p).all() for p in state.values()), "nonfinite weights")
    return dict(models=models, metadata=meta)


def train():
    info = freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    run = OUT/"run.json"
    v.require(not (OUT/"locked.json").exists(), "already locked")
    if run.exists():
        v.require(json.loads(run.read_text()) == info, "run changed")
    else:
        save(run, info)
        save(OUT/"deviations.json", [])
    records = {}
    for photo, seeds in ((False, v.SYN), (True, v.PHOTO)):
        photos = v.cifar(train=True) if photo else None
        for seed in seeds:
            path = OUT/f"{seed}.pt"
            receipt = path.with_suffix(".json")
            if not receipt.exists():
                v.require(not path.exists(), "checkpoint without receipt")
                result = fit_one(seed, photos)
                tmp = path.with_suffix(".tmp")
                torch.save(result, tmp)
                save(receipt, dict(**result["metadata"], sha256=checksum(tmp)))
                tmp.replace(path)
            record = json.loads(receipt.read_text())
            if not path.exists() and checksum(path.with_suffix(".tmp")) == record["sha256"]:
                path.with_suffix(".tmp").replace(path)
            v.require(checksum(path) == record["sha256"], "checkpoint changed before lock")
            state = torch.load(path, weights_only=True)
            v.require(state["metadata"]["seed"] == seed, "seed mismatch")
            restore(seed, state["models"], photo)
            records[str(seed)] = record
            print(seed, records[str(seed)], flush=True)
    v.require(freeze() == info, "environment changed while fitting")
    save(OUT/"locked.json", dict(run=info, checkpoints=records))


def locked():
    lock = json.loads((OUT/"locked.json").read_text())
    v.require(lock["run"] == freeze(), "changed environment or revision")
    for seed in v.SYN+v.PHOTO:
        v.require(checksum(OUT/f"{seed}.pt") == lock["checkpoints"][str(seed)]["sha256"],
                  f"changed checkpoint {seed}")
    return lock


def restore(seed, state, photo=False):
    m = v.classifier(seed, photo)
    m.load_state_dict(state["base"])
    nets = tuned = None
    if not photo:
        nets = v.heads(seed)
        nets.load_state_dict(state["heads"])
        tuned = copy.deepcopy(m)
        tuned.load_state_dict(state["tuned"])
    return tuple(None if model is None else model.eval().requires_grad_(False)
                 for model in (m, nets, tuned))


def fingerprint(models):
    return v.digest(*(p.numpy() for group in models for model in group if model is not None
                      for p in model.state_dict().values()))


@torch.inference_mode()
def predict(panel, seeds, models, photo=False):
    images, labels, ids = panel
    n, size = len(seeds), len(labels)
    v.require(len(models) == n and images.shape == (3, size, 32, 32, 3), "input dimensions")
    before = fingerprint(models)
    data = dict(labels=labels, ids=ids, seeds=np.array(seeds), zeros=np.zeros((n, 3), int),
                inputs=np.array(v.digest(images, labels, ids)))
    for name in (v.A1 if photo else v.A1+v.ADAPT):
        data[name] = np.full((n, 3, size), 255, dtype=np.uint8)
    if not photo:
        for name in v.TRANSFER:
            data["pairs_"+name] = np.full((n, n, 3, size), 255, dtype=np.uint8)

    def top(logits):
        v.require(torch.isfinite(logits).all(), "nonfinite logits")
        return logits.argmax(1).numpy()

    for ev, rgb in enumerate(images):
        for start in range(0, size, 128):
            sl = slice(start, start+128)
            x = v.tensor(rgb[sl])
            for i, (m, nets, tuned) in enumerate(models):
                z, s, a, amp = v.light(m, x)
                data["zeros"][i, ev] += int((a == 0).sum())
                for name, logits in v.baseline(m, x, z, a, amp).items():
                    data[name][i, ev, sl] = top(logits)
                if photo:
                    continue
                data["tuned"][i, ev, sl] = top(tuned(x))
                for name, net in nets.items():
                    data[name][i, ev, sl] = top(v.controlled(m, z, s, name, net))
                for j, (_, donor, _) in enumerate(models):
                    for name in v.TRANSFER:
                        logits = v.controlled(m, z, s, name, donor[name])
                        data["pairs_"+name][i, j, ev, sl] = top(logits)
    v.require(fingerprint(models) == before, "evaluation mutated parameters")
    return data


def score(photo):
    lock = locked()
    name = "photo" if photo else "synthetic"
    # Reserve this run before opening any held-out data. Never overwrite a run.
    folder = OUT/name
    folder.mkdir()
    save(folder/"started.json", lock)
    seeds = v.PHOTO if photo else v.SYN
    models = [restore(seed, torch.load(OUT/f"{seed}.pt", weights_only=True)["models"], photo)
              for seed in seeds]
    if photo:
        panel = v.photo_panel(*v.cifar(train=False))
    else:
        all_ids = np.concatenate(list(v.IDS.values()), axis=1)
        v.require(np.array_equal(np.sort(all_ids.ravel()), np.arange(1600)), "split overlap")
        panel = v.synthetic(v.IDS["sealed"], 8451)
    v.require(len(panel[1]) == (10000 if photo else 1920), "wrong panel size")
    path = folder/"predictions.npz"
    np.savez_compressed(path, **predict(panel, seeds, models, photo))
    save(folder/"checksum.json", dict(sha256=checksum(path)))


def report():
    lock = locked()
    reports = {}
    for name in ("synthetic", "photo"):
        folder = OUT/name
        v.require(json.loads((folder/"started.json").read_text()) == lock, "wrong run")
        path = folder/"predictions.npz"
        v.require(json.loads((folder/"checksum.json").read_text())["sha256"] == checksum(path),
                  "changed predictions")
        with np.load(path, allow_pickle=False) as data:
            seeds = v.PHOTO if name == "photo" else v.SYN
            v.require(np.array_equal(data["seeds"], seeds), "wrong seeds")
            reports[name] = analyze(dict(data), name == "photo")
    save(OUT/"results.json", reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "synthetic", "photo", "report"])
    args = parser.parse_args()
    v.require(__debug__ and v.C["version"] == 20, "use teacher.json and normal Python")
    torch.set_num_threads(4)
    if args.action == "train":
        train()
    elif args.action == "report":
        report()
    else:
        score(args.action == "photo")
