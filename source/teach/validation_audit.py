"""Independent count-based check of headline means from saved predictions."""
import json
import numpy as np

from .validation import A1, ADAPT, TRANSFER, require


def audit(data, report, photo):
    labels = data["labels"]
    n = len(data["seeds"])
    means = {}
    for name in (A1 if photo else A1+ADAPT):
        predictions = data[name]
        hits = [[len(labels)-np.count_nonzero(row-labels) for row in seed]
                for seed in predictions]
        require(hits == report["methods"][name]["hits"], "hit mismatch: "+name)
        means[name] = np.sum(hits, axis=0)*100/(n*len(labels))
        np.testing.assert_allclose(means[name], report["methods"][name]["mean"], atol=1e-10)
    for key, result in report["contrasts"].items():
        left, right = key.split("-")
        diff = means[left]-means[right]
        np.testing.assert_allclose(np.append(diff, sum(diff)/3), result["mean"], atol=1e-10)
    if photo:
        return
    for name in TRANSFER:
        pairs = data["pairs_"+name]
        for i in range(n):
            donors = [j for j in range(n) if i != j]
            hits = np.sum([np.count_nonzero(pairs[i, j] == labels, axis=1)
                           for j in donors], axis=0)
            expected = hits*100/(len(donors)*len(labels))
            np.testing.assert_allclose(expected, report["transfers"][name]["recipients"][i],
                                       atol=1e-10)


if __name__ == "__main__":
    from .validation_run import OUT, checksum
    results = json.loads((OUT/"results.json").read_text())
    for name, photo in (("synthetic", False), ("photo", True)):
        path = OUT/name/"predictions.npz"
        require(checksum(path) == json.loads((path.parent/"checksum.json").read_text())["sha256"],
                "prediction checksum")
        with np.load(path, allow_pickle=False) as data:
            audit(data, results[name], photo)
        print(name, "counts and contrasts verified")
