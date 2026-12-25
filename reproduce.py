"""Reproduce the held-out paper results without writing to the evidence directories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "checkpoints"
DEFAULT_DATA = ROOT / "data" / "cifar-10-binary.tar.gz"
URL = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def integrity():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        check(sha(ROOT / name) == expected, f"File changed: {name}")
    lock = read(RESULTS / "locked.json")
    check(sha(ROOT / "experiments/FINAL_VALIDATION.md") == lock["run"]["protocol"], "Protocol changed")
    check(read(ROOT / "source/teacher.json") == lock["run"]["config"], "Settings changed")
    for seed, receipt in lock["checkpoints"].items():
        check(sha(WEIGHTS / f"{seed}.pt") == receipt["sha256"], f"Checkpoint {seed}")
    for panel in ("synthetic", "photo"):
        folder = RESULTS / panel
        check(read(folder / "started.json") == lock, f"Wrong {panel} lock")
        check(sha(folder / "predictions.npz") == read(folder / "checksum.json")["sha256"],
              f"Predictions changed: {panel}")
    return lock


def dataset(path, expected, download):
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading official CIFAR-10 binary archive", flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            tmp = Path(temp) / "archive"
            urllib.request.urlretrieve(URL, tmp)
            check(sha(tmp) == expected, "Unexpected download checksum")
            # Link only into a previously absent destination.
            os.link(tmp, path)
    check(path.is_file(), f"CIFAR-10 absent at {path}. Supply --cifar PATH or use --download.")
    check(sha(path) == expected, "Wrong archive. Use the original CIFAR-10 binary tar.gz.")


def compare(actual, expected, key="results"):
    """Permit roundoff in summaries only. Counts, decisions and labels must match."""
    if isinstance(expected, dict):
        check(actual.keys() == expected.keys(), key)
        for name, value in expected.items():
            compare(actual[name], value, f"{key}.{name}")
    elif isinstance(expected, list):
        check(len(actual) == len(expected), key)
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{key}[{i}]")
    elif isinstance(expected, float):
        check(abs(actual-expected) < 1e-9, f"{key}: {actual} != {expected}")
    else:
        check(actual == expected, f"{key}: {actual} != {expected}")


def train(run, folder, lock):
    v = run.v
    bundle = folder / "checkpoints"
    bundle.mkdir()
    records = {}
    for photo, seeds in ((False, v.SYN), (True, v.PHOTO)):
        photos = v.cifar(train=True) if photo else None
        for seed in seeds:
            result = run.fit_one(seed, photos)
            recorded = lock["checkpoints"][str(seed)]
            check(result["metadata"] == {k: x for k, x in recorded.items() if k != "sha256"},
                  f"Training stream mismatch for {seed}")
            path = bundle / f"{seed}.pt"
            run.torch.save(result, path)
            ref = run.torch.load(WEIGHTS / path.name, weights_only=True)["models"]
            identical = all(run.torch.equal(value, ref[group][key])
                            for group, state in result["models"].items()
                            for key, value in state.items())
            records[seed] = dict(**result["metadata"], sha256=sha(path),
                                 identical_parameters=identical)
            print(f"{seed} fitted. Training digest matched. Identical parameters: {identical}", flush=True)
    write(folder / "replica.json", records)
    return bundle


def evaluate(run, photo, bundle, folder):
    v = run.v
    seeds = v.PHOTO if photo else v.SYN
    models = []
    for seed in seeds:
        state = run.torch.load(bundle / f"{seed}.pt", weights_only=True)
        check(state["metadata"]["seed"] == seed, "Wrong checkpoint")
        models.append(run.restore(seed, state["models"], photo))
    if photo:
        panel = v.photo_panel(*v.cifar(train=False))
    else:
        ids = run.np.concatenate(list(v.IDS.values()), axis=1)
        check(run.np.array_equal(run.np.sort(ids.ravel()), run.np.arange(1600)), "Split overlap")
        panel = v.synthetic(v.IDS["sealed"], 8451)
    data = run.predict(panel, seeds, models, photo)
    run.np.savez_compressed(folder / "predictions.npz", **data)
    return data


def reproduce(mode, output, lock):
    from teach import validation_run as run
    from teach.validation_audit import audit
    run.torch.set_num_threads(4)
    expected = read(RESULTS / "results.json")
    bundle = train(run, output, lock) if mode == "train" else WEIGHTS
    reports, mismatches = {}, {}
    for name in ("synthetic", "photo"):
        photo = name == "photo"
        with run.np.load(RESULTS / name / "predictions.npz", allow_pickle=False) as source:
            saved = dict(source)
        print(f"{name}: {mode}", flush=True)
        audit(saved, expected[name], photo)
        if mode == "verify":
            data = saved
        else:
            folder = output / name
            folder.mkdir()
            data = evaluate(run, photo, bundle, folder)
            check(data.keys() == saved.keys(), "Unexpected methods")
            for key, ref in saved.items():
                check(data[key].shape == ref.shape, f"{name}.{key} shape")
                if not run.np.array_equal(data[key], ref):
                    mismatches[f"{name}.{key}"] = int(run.np.count_nonzero(data[key] != ref))
        report = run.analyze(data, photo)
        audit(data, report, photo)
        reports[name] = report
        delta = report["contrasts"]["rule-original"]["mean"]
        print(f"Rule minus original: 1/64 {delta[2]:+.2f}, reference {delta[0]:+.2f} points", flush=True)
    if output:
        write(output / "results.json", reports)
        write(output / "differences.json", mismatches)
    check(not mismatches, f"Saved array differences: {mismatches}")
    compare(reports, expected)
    print("Both panels match the archived analysis.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name, help_text in [("verify", "recount and reanalyze stored predictions offline"),
                            ("evaluate", "score archived weights and compare every prediction"),
                            ("train", "fit all models from scratch, evaluate and compare")]:
        modes.add_argument("--"+name, action="store_const", const=name, dest="mode", help=help_text)
    parser.add_argument("--cifar", type=Path, default=DEFAULT_DATA, help="official binary tar.gz")
    parser.add_argument("--download", action="store_true", help="fetch CIFAR-10 only if absent")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization flags.")
    if args.mode == "verify" and (args.download or args.cifar != DEFAULT_DATA):
        parser.error("--verify is offline and takes no dataset options")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "source"))
    os.environ["TEACH_CONFIG"] = str(ROOT / "source/teacher.json")
    lock = integrity()
    output = None
    if args.mode != "verify":
        path = args.cifar.resolve()
        dataset(path, lock["run"]["archive"], args.download)
        parent = ROOT / "replications"
        parent.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(dir=parent, prefix=args.mode+"-"))
        print("New replication:", output, flush=True)
    # Historic modules create their run directory during import. Isolate this side effect.
    with tempfile.TemporaryDirectory() as scratch, __import__("contextlib").chdir(scratch):
        from teach import validation
        if output:
            validation.ARCHIVE = path
            write(output / "environment.json", dict(python=sys.version, torch=str(validation.torch.__version__),
                  numpy=validation.np.__version__, mode=args.mode, source=lock["run"]["commit"]))
        reproduce(args.mode, output, lock)


if __name__ == "__main__":
    main()
