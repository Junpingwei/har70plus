import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from data import channels, labels, root
from models import fit_predict, grids


def repeat(out):
    df = pd.read_csv(out/"windows.csv.gz", float_precision="round_trip")
    df = df[df.subject <= 515]
    parts = []
    with ZipFile(root/"data/har70.zip") as z:
        for sid in range(501,516):
            with z.open(f"har70plus/{sid}.csv") as f:
                raw = pd.read_csv(f)
            t = pd.to_datetime(raw.timestamp)
            values = raw[channels].to_numpy()
            dt = np.diff(t.astype("int64").to_numpy()) / 1e9
            edges = np.r_[0, np.flatnonzero(dt>0.04)+1, len(raw)]
            for left,right in zip(edges[:-1],edges[1:]):
                n = (right-left)//100
                if n:
                    block = values[left:left+n*100].reshape(n,100,6)
                    parts.append(np.c_[block.mean(1),block.std(1)])
    x = np.concatenate(parts)
    cols = [a+"_"+s for s in ["mean","std"] for a in channels]
    np.testing.assert_allclose(x, df[cols].to_numpy(), atol=1e-12, rtol=1e-12)
    y, group = df.target.to_numpy(), df.subject.to_numpy()
    a, b = group <= 512, group >= 513
    assert (a.sum(), b.sum()) == (14460, 3757)
    assert not np.isin(y[b], [4,5]).any()
    path = out/"checkpoint"
    path.mkdir(exist_ok=True)
    folds = []
    for params in grids["LR"]:
        err = []
        for j in range(3):
            v = a & ((group-501)%3 == j)
            t = a & ~v
            p,_ = fit_predict("LR", params, x[t], y[t], x[v])
            err.extend([float(np.mean(p[group[v]==i] != y[group==i])) for i in np.unique(group[v])])
        folds.append(dict(C=params["C"], mean_error=np.mean(err), errors=err))
    k = int(np.argmin([f["mean_error"] for f in folds]))
    (path/"lr_search.json").write_text(json.dumps(dict(candidates=folds, chosen=grids["LR"][k]), indent=2))
    pred = df.loc[b, ["window_id","subject","target"]].copy()
    pred["both_LR"] = fit_predict("LR",grids["LR"][k],x[a],y[a],x[b])[0]
    majority = DummyClassifier(strategy="most_frequent")
    forest = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=5,
                                     class_weight="balanced_subsample", random_state=42,n_jobs=1)
    for name, model in [("Majority",majority),("RF",forest)]:
        p = model.fit(x[a],y[a]).predict(x[b])
        pred["both_"+name] = p
        acc = accuracy_score(y[b],p)
        fixed = f1_score(y[b],p,labels=labels,average="macro",zero_division=0)
        present = f1_score(y[b],p,labels=np.unique(y[b]),average="macro",zero_division=0)
        print(name, acc, fixed, present)
    pred.to_csv(path/"predictions.csv",index=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        repeat(Path(sys.argv[1]))
