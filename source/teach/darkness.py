"""Diagnostic only. Deliberately allow low contrast on development images."""
import csv
import torch
from .manifest import C, ROOT
from .student import student
from .render import _draw, ARMS
from .evaluate import tensor


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    models = {}
    for seed in C["seeds"]:
        ck = torch.load(ROOT/f"experiment1-{seed}.pt", map_location="cpu", weights_only=False)
        assert ck["step"] == C["steps"] and ck["config"] == C
        for arm in ARMS:
            model = student().to(memory_format=torch.channels_last).eval()
            model.load_state_dict(ck["arms"][arm][0])
            models[seed, arm] = model
    with (ROOT/"darkness.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["stops", "seed", "arm", "accuracy"])
        for stops in range(0, -13, -2):
            hits = dict.fromkeys(models, 0)
            total = 160*C["views"]
            for i in range(total//C["batch"]):
                batch = _draw("dev", C["panel"], i, dev_stops=stops)
                x = tensor(batch["random"])
                y = torch.from_numpy(batch["labels"])
                for key, model in models.items():
                    hits[key] += (model(x).argmax(1) == y).sum().item()
            for (seed, arm), n in hits.items():
                writer.writerow([stops, seed, arm, n/total])
            print(stops, [round(100*sum(hits[s,a] for s in C["seeds"])/total/len(C["seeds"]),2) for a in ARMS])


if __name__ == "__main__":
    main()
