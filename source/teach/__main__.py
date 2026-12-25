import argparse
import json
import platform
import subprocess
import time
import numpy as np
import PIL
import torch
from .manifest import C, ROOT
from .render import ARMS, render
from .evaluate import evaluate, panel
from .train import run, setup, update, save
from .sheet import sheet


def benchmark(threads):
    seed = C["seeds"][0]
    states = setup(seed, ["typical"])
    state = states["typical"]
    times = []
    for i in range(120):
        start = time.perf_counter()
        b = render("train", seed, i)
        rendered = time.perf_counter()
        update(state, b["typical"], b["labels"])
        if i >= 20:
            times.append([rendered-start, time.perf_counter()-start])
    start = time.perf_counter()
    batches = list(panel())
    prepared = time.perf_counter()
    evaluate(state[0], batches)
    evaluated = time.perf_counter()
    path = ROOT/f"bench{threads}.pt"
    save(path, seed, states, [], [], 0)
    saved = time.perf_counter()
    path.unlink()
    hardware = json.loads(subprocess.check_output([
        "powershell.exe","-NoProfile","-Command",
        "@{cpu=(Get-CimInstance Win32_Processor).Name; ram=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory; peak=(Get-Process -Id " +
        str(__import__('os').getpid()) + ").PeakWorkingSet64} | ConvertTo-Json"]))
    render_s, step_s = np.mean(times, axis=0)
    result = dict(**hardware, threads=threads, torch=torch.__version__, python=platform.python_version(),
                  numpy=np.__version__, pillow=PIL.__version__, render_s=render_s, step_s=step_s,
                  median_s=float(np.median(times,axis=0)[1]), panel_s=prepared-start,
                  eval_s=evaluated-prepared, save_s=saved-evaluated)
    print(result, flush=True)
    (ROOT/f"bench{threads}.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["smoke","benchmark","train","resume","report"])
    parser.add_argument("--threads", type=int, choices=[4,8])
    parser.add_argument("--seed", type=int, choices=C["seeds"], default=C["seeds"][0])
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--until", type=int, default=C["steps"])
    args = parser.parse_args()
    if args.action == "report":
        from .report import report
        return report()
    threads = args.threads or min((4,8), key=lambda n:json.loads((ROOT/f"bench{n}.json").read_text())["step_s"])
    torch.set_num_threads(threads)
    if args.action == "benchmark":
        return benchmark(threads)
    if args.action == "smoke":
        sheet()
        print(update(setup(101, ["typical"])["typical"], *[render("train",101,0)[k] for k in ("typical","labels")]))
        return
    if not 1 <= args.until <= C["steps"]:
        parser.error("invalid step limit")
    name = ("controls" if args.controls else "experiment1") + f"-{args.seed}"
    arms = ["silhouette","background"] if args.controls else ARMS
    batches = list(panel())
    log, metrics, elapsed = run(ROOT/(name+".pt"), args.seed, arms, batches, args.until, args.action=="resume")
    result = dict(config=C, seed=args.seed, threads=threads, steps=len(log), seconds=elapsed, metrics=metrics)
    (ROOT/(name+".json")).write_text(json.dumps(result, indent=2))
    print(name, elapsed, flush=True)


if __name__ == "__main__":
    main()

