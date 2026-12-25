"""Post hoc exposure controls following the reviewer's probe.py. Run from project root."""
from pathlib import Path
import hashlib
import numpy as np
import torch
import argparse
import contextlib
import os
import sys
import tempfile
import reproduce as release

ROOT = release.ROOT
RECORDS = ROOT / "paper/evidence/posthoc"

def decode(x):
    return torch.where(x <= .04045, x / 12.92, ((x + .055) / 1.055)**2.4)

def encode(x):
    x = x.clamp(0, 1)
    return torch.where(x <= .0031308, 12.92*x, 1.055*x.clamp_min(1e-9)**(1/2.4)-.055)

def normalize(x, target, linear):
    values = decode(x) if linear else x
    mean = values.mean((1,2,3), keepdim=True)
    scaled = values * (target / mean.clamp_min(1e-8)).clamp_min(1)
    return encode(scaled) if linear else scaled.clamp(0,1)

def targets(photo):
    if photo:
        samples = v.cifar(train=True)[0]
        batches = (samples[i:i+128] for i in range(0,len(samples),128))
    else:
        batches = (v.batch(18101,i)[0][:32] for i in range(20))
    values = [torch.stack((decode(x).mean((1,2,3)), x.mean((1,2,3)))) for x in map(v.tensor,batches)]
    means = torch.cat(values,1)
    assert means.shape == (2,50000 if photo else 640)
    return dict(linear=means[0].mean().item(), encoded=means[1].mean().item())

def columns(scores):
    return np.column_stack((scores,scores.mean(1)))

@torch.inference_mode()
def evaluate(photo, out):
    name = 'photo' if photo else 'synthetic'
    seeds = v.PHOTO if photo else v.SYN
    target = targets(photo)
    print(name,target,flush=True)
    panel = v.photo_panel(*v.cifar(train=False)) if photo else v.synthetic(v.IDS['sealed'],8451)
    images,y,ids = panel
    saved = dict(np.load(release.RESULTS/name/'predictions.npz',allow_pickle=False))
    lock = release.read(release.RESULTS/'locked.json')['checkpoints']
    assert v.digest(*panel) == str(saved['inputs'])
    assert np.array_equal(seeds,saved['seeds']) and np.array_equal(y,saved['labels'])
    models=[]
    for seed in seeds:
        path=release.WEIGHTS/f'{seed}.pt'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==lock[str(seed)]['sha256']
        models.append(run.restore(seed,torch.load(path,weights_only=True)['models'],photo)[0])
    preds = {key:np.empty_like(saved['original']) for key in target}
    unchanged = 0
    for e,views in enumerate(images):
        for start in range(0,len(y),128):
            sl=slice(start,start+128)
            x=v.tensor(views[sl])
            inputs={k:normalize(x,t,k=='linear') for k,t in target.items()}
            for i,m in enumerate(models):
                assert np.array_equal(m(x).argmax(1).numpy(),saved['original'][i,e,sl])
                if e==0:
                    unchanged += int((v.light(m,x)[2]==1).sum())
                for k,z in inputs.items():
                    logits=m(z)
                    assert torch.isfinite(logits).all()
                    preds[k][i,e,sl]=logits.argmax(1).numpy()
    np.savez_compressed(out/(name+'.npz'),**preds,seeds=seeds,labels=y,ids=ids)
    report=dict(target=target,day_rule_identity=unchanged/(len(y)*len(seeds)),
                day_rule_changes=int((saved['rule'][:,0]!=saved['original'][:,0]).sum()),
                scores={},comparisons={})
    print(report,flush=True)
    methods=['original','rule','gain','clipped','encoded','linear']
    if not photo:
        methods+=['channel','tuned']
    hits={k:(preds[k] if k in preds else saved[k])==y for k in methods}
    for k,h in hits.items():
        scores=columns(h.mean(-1)*100)
        report['scores'][k]=dict(mean=scores.mean(0).tolist(),per_seed=scores.tolist())
        print(k,scores.mean(0),flush=True)
    for k in (['rule','encoded'] if photo else ['channel','encoded']):
        diff=100*(hits['linear'].astype(float)-hits[k])
        scores=columns(diff.mean(-1))
        comparison=dict(mean=scores.mean(0).tolist(),wins=(scores>0).sum(0).tolist(),per_seed=scores.tolist())
        if not photo:
            comparison['interval']=bootstrap(diff.reshape(len(seeds),3,-1,8,8)).tolist()
        report['comparisons']['linear-'+k]=comparison
        print(k,comparison['wins'],comparison.get('interval',scores),flush=True)
    release.write(out/(name+'.json'),report)
    release.compare(report,release.read(RECORDS/(name+'.json')))


def daylight(out):
    """Refit on daylight only and check Table 9 at the precision of the review log."""
    import copy
    from torch.nn.functional import cross_entropy

    panel = v.synthetic(v.IDS["sealed"], 8451)
    images, labels, _ = panel
    with np.load(release.RESULTS/"synthetic/predictions.npz", allow_pickle=False) as data:
        release.check(v.digest(*panel) == str(data["inputs"]), "Synthetic input mismatch")
    target = targets(False)["linear"]
    totals = []
    for seed in v.SYN:
        bundle = torch.load(release.WEIGHTS/f"{seed}.pt", weights_only=True)
        base, original, _ = run.restore(seed, bundle["models"])
        heads = v.heads(seed)
        fitted = torch.nn.ModuleDict({key: heads[key] for key in ("static", "channel")})
        tuned = copy.deepcopy(base).requires_grad_(True).train()
        opt = torch.optim.Adam(fitted.parameters(), lr=.01)
        fine = torch.optim.AdamW(tuned.parameters(), lr=.0001, weight_decay=.01)
        for step in range(300):
            rgb, y = v.batch(seed, step)
            x = v.tensor(rgb[:32])
            y = torch.from_numpy(y[:32]).long()
            z, strength = v.features(base, x)
            opt.zero_grad()
            fine.zero_grad()
            for key, head in fitted.items():
                cross_entropy(v.controlled(base, z, strength, key, head), y).backward()
            cross_entropy(tuned(x), y).backward()
            opt.step()
            fine.step()
        fitted.eval()
        tuned.eval()
        counts = np.zeros((6, 2, 2), dtype=int)
        with torch.inference_mode():
            for j, rgb in enumerate(images[::2]):
                for start in range(0, len(labels), 128):
                    sl = slice(start, start+128)
                    raw = v.tensor(rgb[sl])
                    for k, x in enumerate((raw, normalize(raw, target, True))):
                        z, strength = v.features(base, x)
                        predictions = [base(x)]
                        for key in ("static", "channel"):
                            for model in (original, fitted):
                                predictions.append(v.controlled(base, z, strength, key, model[key]))
                        predictions.append(tuned(x))
                        for i, logits in enumerate(predictions):
                            counts[i, k, j] += (logits.argmax(1).numpy() == labels[sl]).sum()
        totals.append(counts)
        print("Daylight refit", seed, flush=True)
    release.write(out/"daylight_counts.json", dict(seeds=v.SYN, hits=np.array(totals).tolist()))
    means = np.mean(totals, axis=0).reshape(6, 4)*100/len(labels)
    table = (ROOT/"paper/PAPER.md").read_text(encoding="utf8").split("*Table 9.")[1].split("\n\n")[1]
    expected = np.array([[float(vv) for vv in row.strip("|").split("|")[-4:]]
                         for row in table.splitlines()[2:]])
    np.testing.assert_allclose(means, expected, atol=.00501, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifar", type=Path, default=release.DEFAULT_DATA)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--panel", choices=["both", "synthetic", "photo", "daylight"], default="both")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization flags")
    lock = release.integrity()
    path = args.cifar.resolve()
    if args.panel in ("both", "photo"):
        release.dataset(path, lock["run"]["archive"], args.download)
    parent = ROOT/"replications"
    parent.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=parent, prefix="posthoc-"))
    print("Post hoc output", out, flush=True)
    sys.path.insert(0, str(ROOT/"source"))
    os.environ["TEACH_CONFIG"] = str(ROOT/"source/teacher.json")
    torch.set_num_threads(2 if args.panel == "daylight" else 4)
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        from teach import validation as v, validation_run as run
        from teach.validation_analysis import bootstrap
        v.ARCHIVE = path
        if args.panel == "daylight":
            daylight(out)
        else:
            for panel in ("photo", "synthetic"):
                if args.panel in ("both", panel):
                    evaluate(panel == "photo", out)
    print("Post hoc comparisons match the paper records.")
