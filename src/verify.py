import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from threadpoolctl import threadpool_limits

from data import root, labels, activities, sensors, channels, cfg, features


def check_windows(out):
    windows = pd.read_csv(out/"windows.csv.gz",float_precision="round_trip")
    assert np.array_equal(windows.window_id,np.arange(len(windows)))
    counts = pd.read_csv(out/"activity_counts.csv")
    with ZipFile(root/"data/har70.zip") as z:
        for sid,g in windows.groupby("subject"):
            with z.open(f"har70plus/{sid}.csv") as f:
                d = pd.read_csv(f)
            t = pd.to_datetime(d.timestamp,format="mixed")
            segment = t.diff().gt(pd.Timedelta(milliseconds=40)).cumsum()
            offset = segment.groupby(segment).cumcount()
            ends = np.flatnonzero(offset%100==99)
            assert np.array_equal(ends,g.end)
            assert np.array_equal(ends-99,g.start)
            assert np.array_equal(t.iloc[ends].values,pd.to_datetime(g.decision,format="mixed").values)
            assert np.array_equal(d.label.iloc[ends].values,g.target)
            assert np.array_equal(segment.iloc[ends-99].values,segment.iloc[ends].values)
            assert np.array_equal(g.target.value_counts().reindex(labels,fill_value=0).values,
                                  counts.loc[counts.subject==sid,"windows"])
            assert t.is_monotonic_increasing and t.is_unique and not d.isna().any().any()
            x = d[channels].to_numpy()
            ix = ends[:,None] + np.arange(-99,1)
            assert np.array_equal((d.label.values[ix]!=g.target.values[:,None]).any(axis=1),g.mixed)
            vals = []
            for j in [0,3]:
                a,b,c = x[:,j:j+3].T
                for v in (a,b,c,np.sqrt(a*a+b*b+c*c)):
                    vals += [v[ix].mean(axis=1),v[ix].std(axis=1)]
            np.testing.assert_allclose(g[features].values,np.column_stack(vals),atol=1e-12,rtol=1e-12)
    return windows


def check_folds(out, windows):
    meta = json.loads((out/"run.json").read_text())
    for file,digest in meta["sha256"].items():
        assert hashlib.sha256((root/file).read_bytes()).hexdigest()==digest
    splits = json.loads((out/"splits.json").read_text())
    assert [v["fold"] for v in splits]==cfg["order"]
    combined = pd.read_csv(out/"predictions.csv")
    assert not combined.isna().any().any()
    for col in ["subject","target","window_id"]:
        assert np.array_equal(windows[col],combined[col])
    all_ids = set(windows.subject)
    assert combined.groupby("subject").fold.nunique().max()==1
    for split in splits:
        f = split["fold"]
        tr,te = set(split["train"]),set(split["test"])
        assert not tr & te and tr|te==all_ids and te==set(cfg["outer_groups"][f-1])
        pred = pd.read_csv(out/"folds"/f"predictions_{f}.csv")
        assert set(pred.subject)==te
        pd.testing.assert_frame_equal(pred,combined[combined.fold==f].reset_index(drop=True))
        scores = pd.read_csv(out/"folds"/f"inner_{f}.csv")
        chosen = pd.read_csv(out/"folds"/f"choices_{f}.csv")
        fitted = pd.read_csv(out/"folds"/f"fits_{f}.csv")
        pd.testing.assert_frame_equal(chosen,fitted[chosen.columns])
        assert len(scores)==144 and len(chosen)==12
        seen = []
        for sub in split["inner"]:
            t,v = set(sub["fit"]),set(sub["validation"])
            assert len(t)==10 and len(v)==5 and t|v==tr and not t&v
            assert not (v|t)&te
            seen.extend(v)
            for row in scores[scores.inner==sub["inner"]].itertuples():
                errors = json.loads(row.validation_errors)
                assert set(map(int,errors))==v
                assert abs(np.mean(list(errors.values()))-row.mean_error)<1e-12
        assert sorted(seen)==sorted(tr)
        for row in chosen.itertuples():
            subset = scores[(scores.sensor==row.sensor)&(scores.model==row.model)]
            assert len(subset)==12
            avg = subset.groupby("candidate").mean_error.mean()
            assert row.candidate==avg.idxmin() and np.isclose(row.inner_error,avg.min())
            assert subset[subset.candidate==row.candidate].params.eq(row.params).all()
    repeat = pd.read_csv(out/"checkpoint/predictions.csv")
    cols = ["subject", "target", "both_Majority", "both_RF"]
    rows = repeat[cols].to_csv(index=False, header=False, lineterminator="\n")
    assert hashlib.sha256(rows.encode()).hexdigest() == "b1c3ab4e37cd9d0801a51e04dcb5038039fb4ea39d57216df68096fc3ead62a0"
    return combined


def check_metrics(df, path, models, inputs):
    summary = pd.read_csv(path/"summary.csv").set_index(["sensor","model","metric"])
    contrasts = pd.read_csv(path/"vs_lr.csv").set_index(["sensor","model","metric"])
    cells = pd.read_csv(path/"confusion.csv")
    people = pd.read_csv(path/"participants.csv").set_index(["sensor","model","subject"])
    n = df.subject.nunique()
    draw = np.random.default_rng(cfg["bootstrap_seed"]).integers(n,size=(10000,n))
    for s in inputs:
        for m in models:
            col = s+"_"+m
            assert np.isin(df[col],labels).all()
            pooled = confusion_matrix(df.target,df[col],labels=labels)
            saved = cells[(cells.sensor==s)&(cells.model==m)]
            np.testing.assert_array_equal(pooled,saved["count"].values.reshape(7,7))
            scores = []
            for sid,g in df.groupby("subject"):
                y,p = g.target,g[col]
                obs = np.unique(y)
                acc = accuracy_score(y,p)
                r = recall_score(y,p,labels=obs,average="macro",zero_division=0)
                f = f1_score(y,p,labels=obs,average="macro",zero_division=0)
                f7 = f1_score(y,p,labels=labels,average="macro",zero_division=0)
                values = [1-acc,acc,r,f,f7]
                np.testing.assert_allclose(values,people.loc[(s,m,sid)].iloc[-5:],atol=1e-12)
                scores.append(values)
            scores = np.array(scores)
            if m=="LR":
                reference = scores
            for i,key in enumerate(["error","accuracy","balanced_accuracy","f1_present","f1_fixed7"]):
                a = scores[:,i]
                bounds = np.percentile(a[draw].mean(axis=1),[2.5,97.5])
                row = summary.loc[(s,m,key)]
                np.testing.assert_allclose([a.mean(),*bounds],row[["estimate","lo","hi"]],atol=1e-12)
                if m!="LR":
                    delta = (a-reference[:,i])*(-1 if i==0 else 1)
                    ci = np.percentile(delta[draw].mean(axis=1),[2.5,97.5])
                    result = contrasts.loc[(s,m,key)]
                    np.testing.assert_allclose([delta.mean(),*ci],[result.improvement,result.lo,result.hi],atol=1e-12)


def check_breakdown(out, pred):
    results = out/"main"
    by_class = pd.read_csv(results/"activities.csv")
    changes = pd.read_csv(results/"contributions.csv")
    pairs = pd.read_csv(results/"sensor_pairs.csv")
    draw = np.random.default_rng(cfg["bootstrap_seed"]).integers(18,size=(10000,18))
    per_person = {}
    for m in ["LR","DT","RF","MLP"]:
        wrong = (pred["both_"+m]!=pred.target).astype(int)
        per_person[m] = wrong.groupby(pred.subject).mean().to_numpy()
        for label,act in zip(labels,activities):
            selection = pred.target==label
            part = (wrong*selection).groupby(pred.subject).mean().to_numpy()
            row = changes[(changes.model==m)&(changes.activity==act)].iloc[0]
            np.testing.assert_allclose(part.mean(),row.error_contribution,atol=1e-12)
            actual = wrong[selection].groupby(pred.subject[selection]).mean()
            current = by_class[(by_class.model==m)&(by_class.sensor=="both")&(by_class.activity==act)].iloc[0]
            assert current.people==len(actual) and current.windows==selection.sum()
            np.testing.assert_allclose(actual.mean(),current.mean_error,atol=1e-12)
        total = changes.loc[changes.model==m,"improvement_vs_LR"].sum()
        np.testing.assert_allclose(total,(per_person["LR"]-per_person[m]).mean(),atol=1e-12)
        for r in pairs[(pairs.model==m)&(pairs.metric=="error")].itertuples():
            a = (pred[r.sensor+"_"+m]!=pred.target).astype(int)
            b = (pred[r.reference+"_"+m]!=pred.target).astype(int)
            delta = (b-a).groupby(pred.subject).mean().to_numpy()
            ci = np.percentile(delta[draw].mean(axis=1),[2.5,97.5])
            np.testing.assert_allclose([delta.mean(),*ci],[r.improvement,r.lo,r.hi],atol=1e-12)


def main(out):
    windows = check_windows(out)
    pred = check_folds(out,windows)
    models = ["LR","DT","RF","MLP"]
    check_metrics(pred,out/"main",models,sensors)
    check_breakdown(out,pred)
    check_metrics(pred[pred.fold==6],out/"reserved",models,sensors)
    val = pd.read_csv(out/"checkpoint/predictions.csv")
    check_metrics(val,out/"checkpoint",["LR","Majority","RF"],["both"])
    print("Verified",len(windows),"windows and",len(windows)*12,"out-of-fold predictions.")
    print("All split, tuning, alignment, checkpoint, metric and paired interval checks passed.")


if __name__ == "__main__":
    with threadpool_limits(1):
        main(Path(sys.argv[1]))
