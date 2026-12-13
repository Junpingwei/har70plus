import json
import hashlib
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from data import root, prepare, cfg, sensors, labels
from models import grids, fit_predict


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_splits(subjects, fold):
    test = cfg["outer_groups"][fold-1]
    train = sorted(set(subjects) - set(test))
    k = cfg["inner_folds"]
    inner = []
    assert len(train) == 15 and len(test) == 3
    for j in range(k):
        val = train[j::k]
        fit = sorted(set(train)-set(val))
        assert len(fit) == 10 and len(val) == 5
        assert set(fit).isdisjoint(val) and set(train).isdisjoint(test)
        inner.append(dict(inner=j+1, fit=fit, validation=val))
    return dict(fold=fold, train=train, test=test, inner=inner)


def errors(y, pred, groups):
    return {int(s): float(np.mean(y[groups==s] != pred[groups==s]))
            for s in np.unique(groups)}


def tune_one(x, y, ids, split, name, sensor, i):
    start = perf_counter()
    a = np.isin(ids, split["fit"])
    b = np.isin(ids, split["validation"])
    assert np.array_equal(np.unique(y[a]), labels)
    params = grids[name][i]
    pred, _ = fit_predict(name, params, x[a], y[a], x[b])
    er = errors(y[b], pred, ids[b])
    return dict(sensor=sensor, model=name, candidate=i, params=json.dumps(params),
                inner=split["inner"], mean_error=np.mean(list(er.values())),
                validation_errors=json.dumps(er), seconds=round(perf_counter()-start, 4))


def refit(x, y, ids, split, row):
    start = perf_counter()
    a = np.isin(ids,split["train"])
    b = np.isin(ids,split["test"])
    name = row.model
    pred, tr = fit_predict(name, grids[name][row.candidate], x[a], y[a], x[b])
    train_error = np.mean(list(errors(y[a], tr, ids[a]).values()))
    return row.sensor, name, pred, train_error, round(perf_counter()-start, 4)


def run_fold(df, split, jobs, out):
    fold = split["fold"]
    print(now(), "Outer fold", fold, "held out", split["test"], flush=True)
    ids = df.subject.to_numpy()
    y = df.target.to_numpy()
    x = {s: np.ascontiguousarray(df[cols].to_numpy()) for s,cols in sensors.items()}
    trials = jobs(delayed(tune_one)(x[s], y, ids, sub, m, s, i)
                  for m in ["RF","MLP","LR","DT"] for i in range(len(grids[m]))
                  for sub in split["inner"] for s in sensors)
    scores = pd.DataFrame(trials)
    scores.insert(0,"fold",fold)
    scores.to_csv(out / f"inner_{fold}.csv", index=False)
    keys = ["fold","sensor","model","candidate","params"]
    avg = scores.groupby(keys, as_index=False).mean_error.mean()
    best = avg.loc[avg.groupby(["sensor","model"]).mean_error.idxmin()].copy()
    best = best.rename(columns={"mean_error":"inner_error"})
    assert len(best) == 12
    best.to_csv(out / f"choices_{fold}.csv", index=False)
    print(now(), "Locked 12 selections for fold", fold, flush=True)
    fitted = jobs(delayed(refit)(x[r.sensor], y, ids, split, r) for r in best.itertuples())
    pred = df.loc[df.subject.isin(split["test"]),["window_id","subject","target"]].copy()
    pred.insert(0,"fold",fold)
    for s,m,p,training,seconds in fitted:
        pred[s+"_"+m] = p
        sel = (best.sensor==s) & (best.model==m)
        best.loc[sel,"train_error"] = training
        best.loc[sel,"fit_seconds"] = seconds
    pred.to_csv(out / f"predictions_{fold}.csv", index=False)
    best.to_csv(out / f"fits_{fold}.csv", index=False)
    print(now(), "Saved predictions for fold", fold, flush=True)


def main(out, workers):
    out.mkdir(parents=True,exist_ok=False)
    folds = out / "folds"
    folds.mkdir()
    files = [root / "settings.json", root / "data/manifest.csv", root / "requirements.txt",
             *[root / "src" / f for f in ["experiment.py","models.py","data.py"]]]
    hashes = {str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    packages = [r.split("==")[0] for r in (root/"requirements.txt").read_text().splitlines()]
    meta = dict(started=now(), python=sys.version, platform=platform.platform(), workers=workers,
                packages={k: version(k) for k in packages}, sha256=hashes, settings=cfg)
    (out/"run.json").write_text(json.dumps(meta, indent=2))
    print(now(), "Checking data and preparing windows", flush=True)
    df = prepare(out)
    ids = sorted(df.subject.unique().tolist())
    splits = [make_splits(ids, i) for i in cfg["order"]]
    assert sorted(s for sp in splits for s in sp["test"]) == ids
    (out/"splits.json").write_text(json.dumps(splits, indent=2))
    print(now(), len(df), "windows from", len(ids), "participants", flush=True)
    with threadpool_limits(1), parallel_config(backend="loky",inner_max_num_threads=1):
        with Parallel(n_jobs=workers, max_nbytes="512K") as jobs:
            for split in splits:
                run_fold(df,split,jobs,folds)
    tables = [pd.read_csv(folds/f"predictions_{i}.csv") for i in range(1,7)]
    pred = pd.concat(tables).sort_values("window_id")
    assert np.array_equal(pred.window_id, df.window_id) and not pred.isna().any().any()
    pred.to_csv(out/"predictions.csv", index=False)
    meta["finished"] = now()
    (out/"run.json").write_text(json.dumps(meta,indent=2))
    print(now(), "Finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    args = parser.parse_args()
    main(args.output, args.jobs)
