"""Analyze saved predictions without loading models or rendering images."""
import numpy as np

from .validation import A1, ADAPT, TRANSFER, require


def interval_label(low, high):
    margins = np.array([2., -1.])
    if np.all(low >= margins):
        return "supported"
    if np.any(high < margins):
        return "below target"
    return "inconclusive"


def bootstrap(diff):
    # [seed, exposure, identity block, class, view], balanced within class.
    n, _, blocks, classes, _ = diff.shape
    rng = np.random.default_rng(8452)
    values = diff.mean(-1).transpose(0, 2, 3, 1)
    draws = []
    for _ in range(100):
        seeds = rng.integers(n, size=(100, n))
        idx = rng.integers(blocks, size=(100, blocks, classes))
        weights = (seeds[..., None] == np.arange(n)).mean(1)
        pooled = (weights @ values.reshape(n, -1)).reshape(100, blocks, classes, 3)
        sample = pooled[np.arange(100)[:, None, None], idx, np.arange(classes)]
        draws.append(sample.mean((1, 2)))
    draws = np.concatenate(draws)
    return np.percentile(np.column_stack((draws, draws.mean(1))), [2.5, 97.5], axis=0)


def contrast(scores, dark=False):
    # Columns: daylight, 1/8, 1/64, equal-exposure mean.
    avg = scores.mean(0)
    return dict(per_seed=scores.tolist(), mean=avg.tolist(), minimum=scores.min(0).tolist(),
                maximum=scores.max(0).tolist(),
                passes=bool(avg[2 if dark else 3] >= 2 and avg[0] >= -1))


def ranking(channel, single):
    n = len(channel)
    gap = (channel-single).mean(2)
    def margins(d):
        return [float(d.diagonal().mean()), float(-d[~np.eye(len(d), dtype=bool)].mean())]
    full = margins(gap)
    omit = np.array([margins(np.delete(np.delete(gap, i, 0), i, 1)) for i in range(n)])
    return dict(native_channel_minus_single=full[0], transfer_single_minus_channel=full[1],
                passes=min(full) >= 2, omit_one=omit.tolist(),
                minimum=omit.min(0).tolist(), maximum=omit.max(0).tolist())


def analyze(data, photo=False):
    y, ids, seeds = data["labels"], data["ids"], data["seeds"]
    n = len(seeds)
    classes, views = (10, 1) if photo else (8, 8)
    require(len(ids) == len(y) and len(np.unique(seeds)) == n, "panel dimensions")
    require(np.array_equal(np.bincount(y, minlength=classes),
                           np.full(classes, len(y)//classes)), "unbalanced labels")
    if not photo:
        require(np.array_equal(ids, ids[::8].repeat(8)) and
                len(np.unique(ids))*8 == len(ids) and np.array_equal(ids//200, y) and
                np.all(y.reshape(-1, 8, 8) == np.arange(8)[None, :, None]), "identity layout")
    report = dict(seeds=seeds.tolist(), total_per_exposure=len(y),
                  columns=["day", "1/8", "1/64", "mean"], zero_counts=data["zeros"].tolist(),
                  methods={}, contrasts={}, transfers={})
    results, matrices = {}, {}
    for name in (A1 if photo else A1+ADAPT):
        pred = data[name]
        require(pred.shape == (n, 3, len(y)) and np.all((pred >= 0) & (pred < classes)), name)
        hits = pred == y
        results[name] = hits
        scores = hits.mean(-1)*100
        report["methods"][name] = dict(hits=hits.sum(-1).tolist(), per_seed=scores.tolist(),
                                       mean=scores.mean(0).tolist(), overall=float(scores.mean()))
    pairs = [("rule", k) for k in ("original", "gain", "clipped")]
    if not photo:
        pairs.extend(("channel", k) for k in ("static", "wide", "tuned", "triple", "single"))
    for left, right in pairs:
        delta = (results[left].astype(float)-results[right])*100
        scores = delta.mean(-1)
        out = contrast(np.column_stack((scores, scores.mean(1))), left == "rule")
        if not photo:
            bounds = bootstrap(delta.reshape(n, 3, -1, classes, views))
            out["interval"] = bounds.tolist()
            if right == "original":
                out["primary"] = interval_label(*bounds[:, [2, 0]])
        report["contrasts"][left+"-"+right] = out
    if photo:
        return report
    for name in TRANSFER:
        pred = data["pairs_"+name]
        require(pred.shape == (n, n, 3, len(y)) and np.all((pred >= 0) & (pred < classes)),
                "pair dimensions")
        require(np.array_equal(pred[np.arange(n), np.arange(n)], data[name]), "native mismatch")
        counts = (pred == y).sum(-1)
        matrix = counts*100./len(y)
        matrices[name] = matrix
        native = matrix[np.arange(n), np.arange(n)]
        transferred = (matrix.sum(1)-native)/(n-1)
        diff = transferred-results["original"].mean(-1)*100
        loss = (transferred-native).mean(1)
        report["transfers"][name] = dict(hits=counts.tolist(), matrix=matrix.tolist(),
            recipients=transferred.tolist(), mean=transferred.mean(0).tolist(),
            overall=float(transferred.mean()), change_vs_native=loss.tolist(),
            retained=bool(loss.mean() >= -2),
            vs_original=contrast(np.column_stack((diff, diff.mean(1)))))
    report["ranking"] = ranking(matrices["channel"], matrices["single"])
    return report
