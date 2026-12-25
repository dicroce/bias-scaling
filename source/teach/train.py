import copy
import random
import time
import torch
import numpy as np
from .manifest import C
from .student import student
from .evaluate import tensor, evaluate
from .render import render


def setup(seed, arms):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    base = student().to(memory_format=torch.channels_last)
    states = {}
    for arm in arms:
        model = copy.deepcopy(base)
        opt = torch.optim.AdamW(model.parameters(), lr=C["lr"], weight_decay=C["decay"])
        states[arm] = model, opt
    return states


def update(state, x, y, objective=None):
    model, opt = state
    opt.zero_grad(set_to_none=True)
    criterion = objective or torch.nn.functional.cross_entropy
    loss = criterion(model(tensor(x)), torch.from_numpy(y).long())
    loss.backward()
    opt.step()
    return loss.item()


def save(path, seed, states, log, metrics, elapsed):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(config=C, seed=seed, step=len(log), log=log, metrics=metrics,
                    elapsed=elapsed, rng=(random.getstate(), np.random.get_state(), torch.get_rng_state()),
                    arms={k:(m.state_dict(), o.state_dict()) for k,(m,o) in states.items()}), tmp)
    tmp.replace(path)


def restore(path, seed, states):
    data = torch.load(path, weights_only=False, map_location="cpu")
    if data["config"] != C or data["seed"] != seed or states.keys() != data["arms"].keys():
        raise ValueError("checkpoint mismatch")
    for k,(m,o) in states.items():
        weights, optim = data["arms"][k]
        m.load_state_dict(weights)
        o.load_state_dict(optim)
    py, npstate, cpu = data["rng"]
    random.setstate(py)
    np.random.set_state(npstate)
    torch.set_rng_state(cpu)
    return data["log"], data["metrics"], data["elapsed"]


def run(path, seed, arms, batches, end, resume=False, *, draw=render, score=None, objectives=None, initialize=setup):
    states = initialize(seed, arms)
    if resume:
        log, metrics, elapsed = restore(path, seed, states)
    else:
        if path.exists():
            raise FileExistsError("use resume")
        log, metrics, elapsed = [], [], 0
    start = time.perf_counter()
    for i in range(len(log), end):
        b = draw("train", seed, i)
        losses = {k:update(state, b[k], b["labels"], objectives[k] if objectives else None)
                  for k,state in states.items()}
        log.append(dict(ids=b["ids"].tolist(), loss=losses))
        step = i+1
        if step % 100 == 0 or step == C["steps"]:
            metrics.append(dict(step=step, scores={
                k:score(m, batches) if score else evaluate(m, batches, k if k in ("silhouette","background") else None)
                for k,(m,_) in states.items()}))
            print(metrics[-1], flush=True)
        if step % C["lesson"] == 0 or step == end:
            save(path, seed, states, log, metrics, elapsed+time.perf_counter()-start)
    return log, metrics, elapsed+time.perf_counter()-start

