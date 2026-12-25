import json
import numpy as np
import pytest
import torch

from teach import validation as v, validation_run as run
from teach.manifest import plan
from teach.validation_analysis import analyze, interval_label, ranking
from teach.validation_audit import audit


def test_gate(monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        plan("sealed", 1, 0)
    monkeypatch.setattr(run, "OUT", tmp_path)
    for photo in (True, False):
        with pytest.raises(FileNotFoundError):
            run.score(photo)
    assert not list(tmp_path.iterdir())


def test_light():
    m = v.classifier(7001)
    x = torch.rand(3, 3, 32, 32)*torch.tensor([0., .01, 1.])[:, None, None, None]
    z, _, a, amplified = v.light(m, x)
    assert a[0] == 0 and 0 < a[1] < 1 and a[2] == 1
    assert torch.equal(amplified[0], x[0])
    assert torch.allclose(amplified[1]*a[1], x[1])
    assert v.identity(m, x) < 1e-7


def test_synthetic_pipeline(tmp_path):
    torch.set_num_threads(4)
    seeds = [7001, 7002, 7003]
    panel = v.synthetic(v.IDS["dev"][:, :1], 451)
    models = []
    for seed in seeds:
        base, _ = v.train_base(seed, v.stream(seed, steps=1))
        heads, tuned, _ = v.adapt(seed, base, steps=1)
        state = dict(base=base.state_dict(), heads=heads.state_dict(), tuned=tuned.state_dict())
        models.append(run.restore(seed, state))
    data = run.predict(panel, seeds, models)
    path = tmp_path/"predictions.npz"
    np.savez_compressed(path, **data)
    with np.load(path, allow_pickle=False) as saved:
        report = analyze(saved)
    json.dumps(report, allow_nan=False)
    audit(data, report, False)
    assert report["total_per_exposure"] == 64
    assert len(report["transfers"]) == 3
    assert len(report["contrasts"]) == 8
    assert np.isclose(report["methods"]["rule"]["overall"],
                      (data["rule"] == data["labels"]).mean()*100)
    # Explicitly compute one donor -> recipient prediction, independently of the matrix loop.
    m, donor = models[0][0], models[1][1]["channel"]
    z, s = v.features(m, v.tensor(panel[0][2]))
    expected = v.classify(m, z, donor(s)).argmax(1)
    assert np.array_equal(data["pairs_channel"][0, 1, 2], expected.numpy())
    data["pairs_channel"][1, 1, 0, 0] ^= 1
    with pytest.raises(ValueError, match="native"):
        analyze(data)


def test_photo_pipeline():
    x = np.random.default_rng(1).integers(256, size=(130, 32, 32, 3), dtype=np.uint8)
    y = np.arange(130) % 10
    panel = v.photo_panel(x, y)
    assert np.array_equal(panel[0][0], x)
    assert np.all(panel[0][1:] <= panel[0][:-1])
    batches = list(v.stream(1, (x, y), epochs=1))
    assert [len(b) for _, b in batches] == [128, 2]
    base, _ = v.train_base(1, batches, True)
    model = run.restore(1, {"base": base.state_dict()}, True)
    data = run.predict(panel, [1], [model], True)
    result = analyze(data, True)
    audit(data, result, True)
    assert set(result["methods"]) == set(v.A1)
    assert "interval" not in result["contrasts"]["rule-original"]


def test_decisions_and_crossed_resampling():
    assert interval_label(np.array([2., -1.]), np.array([3., 0.])) == "supported"
    assert interval_label(np.array([1., -1.]), np.array([2., 0.])) == "inconclusive"
    assert interval_label(np.array([2., -3.]), np.array([4., -2.])) == "below target"
    from teach.validation_analysis import bootstrap
    fixed = np.ones((10, 3, 30, 8, 8))*5
    assert np.allclose(bootstrap(fixed), 5)
    fixed[:5, 0] = 0
    fixed[:, 1, :15] = 0
    bounds = bootstrap(fixed)
    assert np.all(bounds[0, :2] < 2.5) and np.all(bounds[1, :2] > 2.5)
    assert np.array_equal(bounds, bootstrap(fixed))
    matrix = np.full((3, 3, 3), 40.)
    matrix[np.arange(3), np.arange(3)] = 70
    rev = ranking(matrix, np.full_like(matrix, 60))
    assert rev["passes"] and rev["omit_one"] == [[10., 20.]]*3


def test_lock_and_tamper(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "freeze", lambda: {"commit": "fixture"})
    monkeypatch.setattr(v, "SYN", (7001,))
    monkeypatch.setattr(v, "PHOTO", (7002,))
    monkeypatch.setattr(v, "cifar", lambda train: (np.zeros((8, 32, 32, 3), np.uint8),
                                                  np.arange(8)))
    stream, adapt = v.stream, v.adapt
    monkeypatch.setattr(v, "stream", lambda seed, photos: stream(seed, photos, steps=1, epochs=1))
    monkeypatch.setattr(v, "adapt", lambda seed, m: adapt(seed, m, steps=1))
    run.train()
    assert len(run.locked()["checkpoints"]) == 2
    with pytest.raises(ValueError, match="already locked"):
        run.train()
    (tmp_path/"7002.pt").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="changed checkpoint"):
        run.locked()


def test_full_size_fixture():
    # Artificial predictions only. IDs are placeholders, never sampled from the project.
    n = 10
    ids = (200*np.arange(8)[None, :] + np.arange(30)[:, None]).ravel().repeat(8)
    labels = ids//200
    data = dict(labels=labels, ids=ids, seeds=np.arange(n), zeros=np.zeros((n, 3), int))
    for name in v.A1+v.ADAPT:
        data[name] = np.tile(labels.astype(np.uint8), (n, 3, 1))
    data["original"][:, 2, :] = (labels+1) % 8
    for name in v.TRANSFER:
        data["pairs_"+name] = np.tile(data[name], (n, 1, 1, 1))
    result = analyze(data)
    audit(data, result, False)
    assert result["contrasts"]["rule-original"]["primary"] == "supported"
    assert np.allclose(result["contrasts"]["rule-original"]["mean"], [0, 0, 100, 100/3])
