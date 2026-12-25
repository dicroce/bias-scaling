"""Export compact, independently checkable Experiment 5 policy and action logs."""
import csv
import json
import torch
import numpy as np
from .teacher import C, ROOT, N, LESSONS, policy, probabilities, progress
from .teacher_report import METHODS, history, audit
from .retention import write


def load_json(path):
    m = policy()
    values = json.loads(path.read_text())["weights"]
    m.load_state_dict({k:torch.tensor(v) for k,v in values.items()})
    return m.eval()


@torch.no_grad()
def export():
    chosen = json.loads((ROOT/"selection.json").read_text())["best"]["episode"]
    weights = torch.load(ROOT/f"policy-{chosen}.pt",weights_only=False)["net"]
    output = ROOT/"frozen.json"
    output.write_text(json.dumps(dict(episode=chosen,lessons=LESSONS,
        weights={k:v.tolist() for k,v in weights.items()}),indent=2))
    net = load_json(output)
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in weights.items())
    init = policy()
    runs = [(f"learn-{6100+j}",6100+j) for j in range(1,31)]
    runs += [(f"check-{j}",6201) for j in range(5,31,5)]
    runs += [(f"{k}-{seed}",seed) for seed in C["seeds"] for k in METHODS]
    rows = []
    ids = {}
    snapshots = {}
    for name,seed in runs:
        method = name.split("-")[0]
        log = history(name)
        actual = audit(name,seed)
        if seed in ids:
            assert np.array_equal(actual,ids[seed])
        ids[seed] = actual
        if method in ("check","learn"):
            j = int(name.split("-")[1])
            j = j if method=="check" else j-6101
            if j not in snapshots:
                snapshots[j] = policy()
                if j:
                    snapshots[j].load_state_dict(torch.load(ROOT/f"policy-{j}.pt",weights_only=False)["net"])
            active = snapshots[j]
        elif method in ("initial","teacher"):
            active = init if method=="initial" else net
        for i,r in enumerate(log):
            assert r["t"]==i and (not i or log[i-1]["after"]==r["before"])
            if method in ("learn","initial","teacher","check"):
                p = probabilities(active,torch.tensor(r["state"]),method=="learn").numpy()
                assert np.allclose(p,r["prob"],atol=1e-6)
                if method!="learn":
                    assert r["action"]==int(p.argmax())
            elif method=="progress":
                assert r["action"]==progress(log[:i])
            has_fb = method not in ("mixed","ordinary","random","conflict")
            rows.append(dict(run=name,seed=seed,step=25*i,lesson=r["lesson"],
                    loss=r["loss"],seconds=r["seconds"],feedback_time=r["feedback_time"],
                    decision_time=r["decision"],before=r["before"][-1] if has_fb else "",
                    after=r["after"][-1] if has_fb else "",gain=r["gain"] if has_fb else "",
                    **{"input_"+str(k):v if has_fb else "" for k,v in enumerate(r["state"])},
                    **{"p_"+k:v for k,v in zip(LESSONS,r["prob"] or [""]*5)}))
    write(ROOT/"actions.csv",rows)
    comparisons = []
    for seed in C["seeds"]:
        for method in ("conflict","mixed","ordinary"):
            matches = 0
            for i in range(1,N+1):
                def weights_at(k):
                    return torch.load(ROOT/f"{k}-{seed}-block-{i}.pt",weights_only=True)
                a,b = weights_at("teacher"),weights_at(method)
                matches += int(all(torch.equal(a[k],b[k]) for k in a))
            comparisons.append(dict(seed=seed,method=method,identical_blocks=matches,
                                    total_blocks=N))
    write(ROOT/"weights.csv",comparisons)
    with (ROOT/"identities.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","step"]+[f"id_{i}" for i in range(32)])
        for seed,order in ids.items():
            for i,batch in enumerate(order.reshape(-1,32)):
                w.writerow([seed,i,*batch])
    print(len(runs),"runs verified",len(rows),"actions",len(ids),"distinct student seeds")


if __name__=="__main__":
    assert C["version"]==20
    torch.set_num_threads(4)
    export()
