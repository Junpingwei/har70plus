from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results'
p=pd.read_csv(base/'predictions.csv')
w=pd.read_csv(base/'windows.csv.gz')
assert p[['window_id','target','subject']].equals(w[['window_id','target','subject']])
draw=np.random.default_rng(4020).integers(18,size=(10000,18))
mixed=w.mixed.eq(1)
assert mixed.sum()==2359
models=['LR','DT','RF','MLP']
def show(s):
    return '%5.2f [%5.2f, %5.2f]'%tuple(100*np.r_[s.mean(),np.quantile(s[draw].mean(1),[.025,.975])])
for m in models:
    v=p['both_'+m]
    e=(v!=p.target)
    groups=[e[b].groupby(p.subject[b]).mean().to_numpy() for b in [mixed,~mixed]]
    print(m,'mixed and single',show(groups[0]),show(groups[1]),'gap',show(groups[0]-groups[1]))
    x=e.groupby(p.subject).mean().to_numpy()
    if m=='LR':
        ref=x
    print(m,show(x),show(ref-x),'wins/ties/losses',sum(x<ref),sum(x==ref),sum(x>ref))
    a=pd.read_csv(base/'main/activities.csv').query('sensor=="both" and model==@m')
    for label,q in zip([1,3,4,5,6,7,8],a.itertuples()):
        b=p.target==label
        r=e[b].groupby(p.subject[b]).mean().reindex(range(501,519)).to_numpy()
        t=(p.both_LR[b]!=label).groupby(p.subject[b]).mean().reindex(range(501,519)).to_numpy()
        for data,values in [(r,[q.mean_error,q.lo,q.hi]),(t-r,[q.reduction_vs_LR,q.delta_lo,q.delta_hi])]:
            np.testing.assert_allclose(np.r_[np.nanmean(data),np.nanquantile(np.nanmean(data[draw],axis=1),[.025,.975])],values,atol=1e-12)
cp=pd.read_csv(base/'checkpoint/predictions.csv')
pool=pd.read_csv(base/'checkpoint/pooled.csv')
for model in ['RF','Majority','LR']:
    for key,labels in [('f1_fixed7',[1,3,4,5,6,7,8]),('f1_present',np.unique(cp.target))]:
        actual=f1_score(cp.target,cp['both_'+model],average='macro',labels=labels,zero_division=0)
        expected=pool.query('model==@model and metric==@key').estimate.iloc[0]
        assert abs(actual-expected)<1e-12
    print(model, np.unique(cp.target))
assert len(p)==22464 and p.window_id.nunique()==22464
print('Verified all dual-sensor class errors, paired differences, intervals and checkpoint macro F1 scores.')
