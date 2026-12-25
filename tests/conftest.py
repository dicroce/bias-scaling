"""Isolate imports of the original research package from local data and outputs."""
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "source")]
os.environ["TEACH_CONFIG"] = str(ROOT / "source" / "teacher.json")

# The original manifest creates runs/v20 when imported.
with tempfile.TemporaryDirectory() as temporary:
    previous = Path.cwd()
    try:
        os.chdir(temporary)
        import teach.manifest
    finally:
        os.chdir(previous)
