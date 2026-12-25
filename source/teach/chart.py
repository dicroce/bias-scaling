"""Build the two-horizon development chart from the two CSV reports."""
import csv
from pathlib import Path
from statistics import mean
from .render import ARMS


def chart():
    with Path("runs/v2/metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    labels = ["90% typical, fixed light", "90% typical, varied light",
              "Independent, fixed light", "Independent, varied light"]
    html = """<!doctype html><html><head><meta charset="utf-8">
<style>
body{font:14px system-ui;margin:14px;color:var(--foreground, #222)}
h3{font-size:17px;margin:0 0 5px}p{font-size:13px;margin:5px 0 14px}
section{margin:13px 0}div{display:flex;align-items:center;gap:9px;margin:4px 0}
span{width:52px;font-size:12px}main{flex:1;background:var(--secondary,#eee)}
i{display:block;height:10px}b{width:55px;text-align:right;font-variant-numeric:tabular-nums}
</style></head><body><h3>Accuracy on unfamiliar outlines with independent textures</h3>
<p>Neutral light &middot; mean of three paired seeds &middot; bars start at zero</p>"""
    for arm, label in zip(ARMS, labels):
        html += f"<section>{label}"
        for step,color in [("500","var(--chart-2,#177f86)"),("1000","var(--chart-1,#355cca)")]:
            values = [float(r["random"]) for r in rows if r["arm"] == arm and r["step"] == step]
            assert len(values)==3
            score = mean(values)*100
            html += (f'<div><span>{int(step):,}</span><main><i style="width:{score}%;background:{color}">'
                     f'</i></main><b>{score:.1f}%</b></div>')
        html += "</section>"
    Path("results.html").write_text(html+"<p>Left labels give training updates per student.</p></body></html>")


if __name__ == "__main__":
    chart()

