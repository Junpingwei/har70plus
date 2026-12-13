import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
from data import cfg, labels, activities, sensors


def ratio(a, b):
    return np.divide(a,b, out=np.full(a.shape,np.nan),where=b>0)


def metrics(cm):
    tp = cm.diagonal(axis1=1,axis2=2)
    true = cm.sum(axis=2)
    counts = true + cm.sum(axis=1)
    f1 = np.nan_to_num(ratio(2*tp,counts))
    acc = tp.sum(axis=1) / true.sum(axis=1)
    return dict(error=1-acc, accuracy=acc,
                balanced_accuracy=np.nanmean(ratio(tp,true),axis=1),
                f1_present=(f1*(true>0)).sum(axis=1)/(true>0).sum(axis=1),
                f1_fixed7=f1.mean(axis=1))


def interval(values):
    sample = values[1:]
    sample = sample[np.isfinite(sample)]
    if len(sample):
        return [values[0],*np.quantile(sample,[0.025,0.975])]
    return [values[0],np.nan,np.nan]


def paired(diff):
    estimate,lo,hi = interval(diff)
    if np.isnan(lo):
        outcome = "unobserved"
    elif lo>0:
        outcome = "better"
    elif hi<0:
        outcome = "worse"
    else:
        outcome = "tie"
    return [estimate,lo,hi,outcome]


def weights(n):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = rng.integers(n,size=(cfg["bootstrap_replicates"],n))
    freq = np.stack([(draws==i).sum(axis=1) for i in range(n)],axis=1)
    return np.vstack([np.ones(n),freq])


def evaluate(df, folder, names, inputs):
    folder.mkdir(exist_ok=True)
    ids = sorted(df.subject.unique())
    w = weights(len(ids))
    means, pooled, persons, classes, cells, changes, sensor_diffs = [],[],[],[],[],[],[]
    scores, class_errors, pooled_scores = {}, {}, {}
    pooled_changes = []
    for s in inputs:
        for model in names:
            cm = np.array([confusion_matrix(g.target,g[s+"_"+model],labels=labels)
                           for _,g in df.groupby("subject",sort=True)])
            by_person = metrics(cm)
            all_cm = (w @ cm.reshape(len(ids),-1)).reshape(-1,7,7)
            overall = metrics(all_cm)
            pooled_scores[s,model] = overall
            avg = {k: w @ v / len(ids) for k,v in by_person.items()}
            scores[s,model] = avg
            for i,sid in enumerate(ids):
                persons.append(dict(subject=sid, sensor=s, model=model,
                                    windows=cm[i].sum(), observed=(cm[i].sum(1)>0).sum(),
                                    **{k:v[i] for k,v in by_person.items()}))
            for key in avg:
                means.append([s,model,key,*interval(avg[key]),by_person[key].std(ddof=1)])
                pooled.append([s,model,key,*interval(overall[key])])
                if model != "LR":
                    sign = -1 if key=="error" else 1
                    diff = sign*(avg[key]-scores[s,"LR"][key])
                    changes.append([s,model,"LR",key,*paired(diff)])
                    pooled_diff = sign*(overall[key]-pooled_scores[s,"LR"][key])
                    pooled_changes.append([s,model,"LR",key,*paired(pooled_diff)])
            support = cm.sum(axis=2)
            rate = ratio(all_cm,all_cm.sum(axis=2,keepdims=True))
            for j,act in enumerate(activities):
                valid = support[:,j]>0
                recall = ratio(cm[:,j,j],support[:,j])
                avg_error = 1-ratio(w @ np.nan_to_num(recall), w @ valid)
                class_errors[s,model,j] = avg_error
                delta = class_errors[s,"LR",j]-avg_error
                comparison = paired(delta) if model!="LR" else [0.,0.,0.,"reference"]
                if not valid.any():
                    comparison = [np.nan,np.nan,np.nan,"unobserved"]
                classes.append([s,model,act,valid.sum(),support[:,j].sum(),int(all_cm[0,:,j].sum()),
                                *interval(avg_error),*interval(1-rate[:,j,j]),
                                *comparison])
                for k,pred in enumerate(activities):
                    cells.append([s,model,act,pred,int(all_cm[0,j,k]),*interval(rate[:,j,k])])
    if len(inputs)>1:
        for m in names:
            for s,ref in [("both","back"),("both","thigh"),("thigh","back")]:
                for key,v in scores[s,m].items():
                    diff = (v-scores[ref,m][key])*(-1 if key=="error" else 1)
                    sensor_diffs.append([m,s,ref,key,*paired(diff)])
    def save(name,rows,header):
        if rows:
            pd.DataFrame(rows,columns=header.split()).to_csv(folder/(name+".csv"),index=False,na_rep="NA")
    cols = "sensor model metric estimate lo hi"
    pair = "metric improvement lo hi decision"
    save("summary",means,cols+" sd")
    save("pooled",pooled,cols)
    save("vs_lr",changes,"sensor model reference "+pair)
    save("pooled_vs_lr",pooled_changes,"sensor model reference "+pair)
    save("sensor_pairs",sensor_diffs,"model sensor reference "+pair)
    save("activities",classes,"sensor model activity people windows predicted mean_error lo hi pooled_error pooled_lo pooled_hi reduction_vs_LR delta_lo delta_hi decision")
    save("confusion",cells,"sensor model true predicted count fraction lo hi")
    pd.DataFrame(persons).to_csv(folder/"participants.csv",index=False)


def contributions(pred, out):
    n = pred.subject.nunique()
    w = weights(n)
    rows = []
    for m in ["LR","DT","RF","MLP"]:
        wrong = pred["both_"+m]!=pred.target
        grouped = pd.crosstab(pred.subject, pred.target, values=wrong.astype(int), aggfunc="sum")
        frequency = grouped.reindex(columns=labels).fillna(0).div(pred.groupby("subject").size(),axis=0)
        burden = w @ frequency.to_numpy()/n
        total = w @ wrong.groupby(pred.subject).mean().values/n
        np.testing.assert_allclose(burden.sum(axis=1),total,atol=1e-12)
        if m=="LR":
            reference = burden
        for j,activity in enumerate(activities):
            difference = reference[:,j]-burden[:,j]
            contrast = paired(difference) if m!="LR" else [0.,0.,0.,"reference"]
            rows.append([m,activity,*interval(burden[:,j]),*contrast])
    columns = "model activity error_contribution lo hi improvement_vs_LR delta_lo delta_hi decision"
    pd.DataFrame(rows,columns=columns.split()).to_csv(out/"main/contributions.csv",index=False)


def generalization_gap(out, pred):
    fits = pd.concat([pd.read_csv(out/"folds"/f"fits_{i}.csv") for i in range(1,7)])
    fits.to_csv(out/"selected.csv",index=False)
    persons = pd.read_csv(out/"main/participants.csv")
    fold = pred.groupby("subject").fold.first()
    persons["fold"] = persons.subject.map(fold)
    paired_data = persons.merge(fits,on=["fold","sensor","model"],validate="many_to_one")
    grouped = paired_data.groupby(["sensor","model","fold"],as_index=False)
    gaps = grouped.agg(train=("train_error","first"), test=("error","mean"))
    gaps["gap"] = gaps.test-gaps.train
    gaps.to_csv(out/"main/fold_errors.csv",index=False)
    stats = gaps.groupby(["sensor","model"])[["train","test","gap"]].agg(["mean","std"])
    stats.columns = ["_".join(v) for v in stats.columns]
    stats.to_csv(out/"main/train_test.csv")


def compact_table(folder):
    stats = pd.read_csv(folder/"summary.csv")
    comparisons = pd.read_csv(folder/"vs_lr.csv")
    rows = []
    for (s,m),g in stats.groupby(["sensor","model"],sort=False):
        row = {"sensor":s,"model":m}
        for r in g.itertuples():
            row[r.metric] = f"{100*r.estimate:.2f} [{100*r.lo:.2f}, {100*r.hi:.2f}]"
        if m=="LR":
            row["error_reduction_pp"] = "reference"
            row["decision"] = "reference"
        else:
            v = comparisons[(comparisons.model==m)&(comparisons.sensor==s)&(comparisons.metric=="error")].iloc[0]
            row["error_reduction_pp"] = f"{100*v.improvement:+.2f} [{100*v.lo:+.2f}, {100*v.hi:+.2f}]"
            row["decision"] = v.decision
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder/"comparison_percent.csv",index=False)


def main(out):
    pred = pd.read_csv(out/"predictions.csv")
    names = ["LR","DT","RF","MLP"]
    evaluate(pred,out/"main",names,sensors)
    evaluate(pred[pred.fold==6],out/"reserved",names,sensors)
    val = pd.read_csv(out/"checkpoint/predictions.csv")
    evaluate(val,out/"checkpoint",["LR","Majority","RF"],["both"])
    generalization_gap(out,pred)
    contributions(pred,out)
    for group in ['main','reserved','checkpoint']:
        compact_table(out/group)


if __name__ == "__main__":
    with threadpool_limits(1):
        main(Path(sys.argv[1]))
