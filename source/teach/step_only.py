"""A control with the same parameterization as B, using only training step."""
from .objectives import C, ROOT, learn

OUT = ROOT.parent/"v22"
STEP = OUT/"step"

if __name__=="__main__":
    assert C["version"]==20
    STEP.mkdir(parents=True,exist_ok=True)
    learn("B",step_only=True,folder=STEP)
