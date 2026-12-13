from pathlib import Path
import sys
import pandas as pd
import numpy as np
from analysis import paired, interval, weights


def sensitivity(out):
    metrics = pd.read_csv(out/"main/participants.csv")
    errors = metrics[metrics.sensor=="both"].pivot(index="subject",columns="model",values="error")
    groups = pd.read_csv(out/"predictions.csv").groupby("subject").fold.first()
    results = []
    w = weights(15)
    for fold in range(1,7):
        ids = groups[groups==fold].index
        keep = errors.drop(ids)
        assert len(keep)==15
        for model in ["LR","DT","RF","MLP"]:
            estimates = w @ keep[model].to_numpy()/len(keep)
            delta = w @ (keep.LR-keep[model]).to_numpy()/len(keep)
            contrast = paired(delta) if model!="LR" else [0.,0.,0.,"reference"]
            results.append([fold," ".join(map(str,ids)),model,*interval(estimates),*contrast])
    cols = "omitted_fold omitted_people model error lo hi improvement_vs_LR delta_lo delta_hi decision"
    pd.DataFrame(results,columns=cols.split()).to_csv(out/"main/fold_sensitivity.csv",index=False)


if __name__ == "__main__":
    sensitivity(Path(sys.argv[1]))
