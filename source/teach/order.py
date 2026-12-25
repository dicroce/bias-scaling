"""Experiment 3. Permute intact batches, then use identical mixed practice."""
import argparse
import csv
import json
import time
import numpy as np
import torch
from .manifest import C, ROOT, IDS
from .pairing import views
from .pair_train import probe, accuracy
from .evaluate import panel, evaluate
from .train import setup, update, save, restore


def schedules(seed, n):
    rng = np.random.default_rng([seed, 318])
    # Same order within each light level. Shuffle only the sequence of levels.
    levels = np.repeat(np.arange(3), n)
    queues = np.stack([rng.permutation(n)*3+j for j in range(3)])
    orders = {}
    for arm, sequence in dict(shuffled=rng.permutation(levels), easy=levels,
                              hard=levels[::-1], interleaved=np.tile(np.arange(3), n)).items():
        order = np.empty(3*n, dtype=int)
        for j in range(3):
            order[sequence == j] = queues[j]
        orders[arm] = order
    return orders


def bank(seed):
    common = 2*C["lesson"]
    n, rem = divmod(C["steps"]-common, 3)
    assert rem == 0
    orders = schedules(seed, n)
    rng = np.random.default_rng([seed, 319])
    images, ids, levels = [], [], []
    for i in range(n+common):
        x, p = views("train", seed, i)
        if i < n:
            for j in range(3):
                images.append(x[:, j])
                ids.append(p["ids"])
                levels.append(np.full(len(x), j))
        else:
            ev = rng.permutation((np.arange(len(x))+i) % 3)
            images.append(x[np.arange(len(x)), ev])
            ids.append(p["ids"])
            levels.append(ev)
    images, ids, levels = map(np.stack, (images, ids, levels))
    assert np.isin(ids, IDS["train"]).all() and images.any((2,3,4)).all()
    assert np.all(np.sort(ids//200, axis=1) == np.repeat(np.arange(8), 4))
    tail = np.arange(3*n, len(ids))
    for arm in orders:
        orders[arm] = np.r_[orders[arm], tail]
        assert np.array_equal(np.sort(orders[arm]), np.arange(C["steps"]))
    np.savez_compressed(ROOT/f"order-{seed}.npz", ids=ids, levels=levels, **orders)
    return images, ids, orders


def train(seed, resume):
    path = ROOT/f"student-{seed}.pt"
    if path.exists() and not resume:
        raise FileExistsError("Use --resume")
    start = time.perf_counter()
    images, ids, orders = bank(seed)
    lighting, neutral = probe(), list(panel())
    states = setup(seed, orders)
    log, metrics, elapsed = restore(path, seed, states) if resume else ([], [], 0)
    prep = time.perf_counter()-start
    start = time.perf_counter()
    cut = C["steps"]-2*C["lesson"]
    arms = list(orders)
    for i in range(len(log), C["steps"]):
        step = i+1
        losses = {}
        for a in arms[i%4:]+arms[:i%4]:
            j = orders[a][i]
            losses[a] = update(states[a], images[j], ids[j]//200)
        log.append(losses)
        if step % 100 == 0 or step in (cut//3, 2*cut//3, cut, C["steps"]):
            for a, (model, _) in states.items():
                scores = accuracy(model, lighting)
                more = evaluate(model, neutral) if step in (cut, C["steps"]) else {}
                if more:
                    assert abs(more.pop("random")-scores["0"]) < 1e-6
                metrics.append(dict(seed=seed, step=step, arm=a, worst=min(scores.values()),
                                    **scores, **more))
            print(seed, step, [round(r["0"]*100,2) for r in metrics[-4:]], flush=True)
        if step % C["lesson"] == 0:
            save(path, seed, states, log, metrics, elapsed+time.perf_counter()-start)
    result = dict(seed=seed, preparation=prep, seconds=elapsed+time.perf_counter()-start,
                  config=C, metrics=metrics)
    (ROOT/f"student-{seed}.json").write_text(json.dumps(result, indent=2))


def report():
    runs = [json.loads((ROOT/f"student-{s}.json").read_text()) for s in C["seeds"]]
    rows = [row for run in runs for row in run["metrics"]]
    with (ROOT/"curve.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[-1].keys())
        writer.writeheader()
        writer.writerows(rows)
    for step in sorted(set(r["step"] for r in rows)):
        for a in schedules(0,1):
            group = [r for r in rows if r["arm"] == a and r["step"] == step]
            print(step, a, {k:round(100*np.mean([r[k] for r in group]),2)
                            for k in list(group[0])[3:]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=C["seeds"], default=101)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.report:
        report()
    else:
        train(args.seed, args.resume)
