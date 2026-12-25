"""8H. Average other donors within each receiving student before comparing."""
import csv
import numpy as np
from .swap_bias import OUT,PRIMARY,KINDS,LIGHTS,CASES,SEEDS,write
from .joint_bias import FAMILIES


def contrasts(matrix,baseline):
    """Rows are recipients and columns are donor students."""
    n = len(baseline)
    assert matrix.shape==(n,n) and n>1
    cross = matrix[~np.eye(n,dtype=bool)].reshape(n,n-1)
    native = matrix.diagonal()
    transfer = cross.mean(1)
    return dict(native=native,transfer=transfer,original=baseline,
                vs_native=transfer-native,vs_original=transfer-baseline,
                worst=cross.min(1),best=cross.max(1))


def report():
    with (OUT/"scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    acc = {(r["method"],int(r["target"]),int(r["source"]),
            (r["family"],int(r["severity"])-1)):100*int(r["hits"])/int(r["total"]) for r in rows}
    assert len(rows)==len(acc)==3*5*32+12*5*16
    def values(method,source,cases):
        return np.array([np.mean([acc[method,t,source,c] for c in cases]) for t in SEEDS])
    groups = {"light_mean":LIGHTS,**{k:((k,j),) for k,j in LIGHTS}}
    extra = {"joint_mean":(*LIGHTS,*CASES),"impaired":CASES}
    extra.update({k:tuple(c for c in CASES if c[0]==k) for k in FAMILIES})
    summary,recipients,pairs = [],[],[]
    for name,cases in {**groups,**extra}.items():
        original = values("original",0,cases)
        for method in ((*PRIMARY,*KINDS) if name in groups else KINDS):
            matrix = np.stack([values(method,s,cases) for s in SEEDS],axis=1)
            metrics = contrasts(matrix,original)
            if name in groups:
                metrics["rule"] = values("rule",0,cases)
                metrics["vs_rule"] = metrics["transfer"]-metrics["rule"]
            for i,target in enumerate(SEEDS):
                for j,source in enumerate(SEEDS):
                    pairs.append(dict(condition=name,method=method,target=target,source=source,
                                      accuracy=matrix[i,j]))
                recipients.append(dict(condition=name,method=method,target=target,
                                       **{k:v[i] for k,v in metrics.items()}))
            summary.append(dict(condition=name,method=method,
                                **{k:v.mean() for k,v in metrics.items() if k not in ("worst","best")},
                                minimum=metrics["worst"].min(),maximum=metrics["best"].max()))
    write(OUT/"summary.csv",summary)
    write(OUT/"recipients.csv",recipients)
    write(OUT/"pairs.csv",pairs)


if __name__=="__main__":
    report()
