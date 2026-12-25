"""Reproduce 280 exploratory counts, without a CIFAR download or training."""
from contextlib import chdir
import os
from pathlib import Path
import shutil
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "source")]
sys.dont_write_bytecode = True
os.environ["TEACH_CONFIG"] = str(root / "source/teacher.json")

if __name__ == "__main__":
    import reproduce
    reproduce.integrity()
    with tempfile.TemporaryDirectory() as scratch, chdir(scratch):
        shutil.copytree(root / "paper/evidence", "evidence")
        shutil.copytree(root / "checkpoints/development", "runs/v27")
        from teach.validation_check import replay, torch
        torch.set_num_threads(4)
        replay()
