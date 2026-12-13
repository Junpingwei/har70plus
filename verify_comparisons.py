import pandas as pd,numpy as np,sys
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results'
df=pd.read_csv(root/'predictions.csv')
audit=pd.read_csv(root/'audit.csv')
assert tuple(audit[['rows','gaps','tail_rows','windows','mixed_windows']].sum())==(2259597,255,13197,22464,2359)
s=pd.read_csv(root/'main'/'summary.csv').query("metric=='error'").set_index(['model','sensor'])
v=pd.read_csv(root/'main'/'vs_lr.csv').query("metric=='error'").set_index(['sensor','model'])
z=pd.read_csv(root/'main'/'sensor_pairs.csv').query("metric=='error'").set_index(['model','reference','sensor'])
c=pd.read_csv(root/'main'/'activities.csv').query("sensor=='both'").set_index(['model','activity'])
g=pd.read_csv(root/'main'/'confusion.csv')
d=pd.read_csv(root/'main'/'contributions.csv').set_index(['model','activity'])
y=df.target
ids=df.subject
draw=np.random.default_rng(4020).integers(18,size=(10000,18))
def ci(x):
 x=np.array(x)
 return np.r_[np.nanmean(x),np.nanquantile(np.nanmean(x[draw],axis=1),[.025,.975])]
def eq(x,y):
 np.testing.assert_allclose(x,np.asarray(y,dtype=float),atol=1e-12)
def test(g,keys):
 return g[keys.split()].to_numpy()
assert df.groupby('subject').fold.nunique().max()==1 and len(df)==df.window_id.nunique()==22464
assert np.array_equal(df.fold,(df.subject-501)//3+1)
models=['LR','DT','RF','MLP']
labs=[1,3,4,5,6,7,8]
names=['Walking','Shuffling','Upstairs','Downstairs','Standing','Sitting','Lying']
wrong={};subsets={}
for m in models:
 for f in ['back','thigh','both']:
  pred=df[f+'_'+m]
  err=(pred!=y).groupby(ids).mean().to_numpy()
  wrong[m,f]=err
  eq(ci(err),test(s.loc[m,f],'estimate lo hi'))
  if m!='LR':eq(ci(wrong['LR',f]-err),test(v.loc[f,m],'improvement lo hi'))
  mat=pd.crosstab(y,pred).reindex(index=labs,columns=labs,fill_value=0)
  assert np.array_equal(mat.values.ravel(),g[(g.model==m)&(g.sensor==f)]['count'])
  if m=='LR':print('LR',f,'sitting as standing, lying as sitting, sitting as lying:',mat.loc[7,6],mat.loc[8,7],mat.loc[7,8])
  if f=='both':
   for label,act in zip(labs,names):
    part=(pred[y==label]!=label).groupby(ids[y==label]).mean().reindex(sorted(ids.unique())).to_numpy()
    subsets[m,act]=part
    r=c.loc[m,act]
    eq(ci(part),test(r,'mean_error lo hi'))
    eq(ci(subsets['LR',act]-part),test(r,'reduction_vs_LR delta_lo delta_hi'))
    cont=(((y==label)&(pred!=label)).astype(int)).groupby(ids).mean()
    lrcont=(((y==label)&(df.both_LR!=label)).astype(int)).groupby(ids).mean()
    eq(ci(lrcont-cont),test(d.loc[m,act],'improvement_vs_LR delta_lo delta_hi'))
 for a,b in [('back','both'),('thigh','both'),('back','thigh')]:
  delta=ci(wrong[m,a]-wrong[m,b])
  eq(delta,test(z.loc[m,a,b],'improvement lo hi'))
  print(m,a,b,'diff and interval',np.round(100*delta,2))
 print(m,'lower/equal/higher',[(wrong[m,'both']<wrong['LR','both']).sum(),(wrong[m,'both']==wrong['LR','both']).sum(),(wrong[m,'both']>wrong['LR','both']).sum()])
print('All window IDs, participant splits, mean errors, confusion counts, activity and sensor differences and intervals verified.')
import json
folds=json.loads((root/'splits.json').read_text())
all_ids=set(df.subject)
for split in folds:
 k=split['fold']
 test_ids=set(split['test'])
 train_ids=set(split['train'])
 assert len(test_ids)==3 and len(train_ids)==15 and train_ids==all_ids-test_ids
 assert test_ids==set(df[df.fold==k].subject)
 grid=pd.read_csv(root/'folds'/f'inner_{k}.csv')
 selected=pd.read_csv(root/'folds'/f'fits_{k}.csv')
 assert len(grid)==144 and len(selected)==12
 valida=set()
 for inner in split['inner']:
  val=set(inner['validation'])
  assert not (val&valida) and len(val)==5 and set(inner['fit'])==train_ids-val
  valida.update(val)
  scores=grid[grid.inner==inner['inner']]
  assert len(scores)==48
  for row in scores.itertuples():
   people=json.loads(row.validation_errors)
   assert set(map(int,people))==val
   eq(np.mean(list(people.values())),row.mean_error)
 assert valida==train_ids
 for row in selected.itertuples():
  opt=grid[(grid.sensor==row.sensor)&(grid.model==row.model)].groupby('candidate').mean_error.mean()
  assert opt.idxmin()==row.candidate and len(opt)==4
  eq(opt.min(),row.inner_error)
  if row.model=='LR' and row.sensor=='both':
   print('Fold',k,row.params,np.round(opt.to_numpy()*100,2))
print('Verified 864 inner fits, 72 outer refits and their selected settings.')
stats=pd.read_csv(root/'main'/'summary.csv').set_index(['model','sensor','metric'])
vs=pd.read_csv(root/'main'/'vs_lr.csv').set_index(['model','sensor','metric'])
for f in ['back','thigh','both']:
 ref={}
 for m in models:
  perperson=[]
  for i,dfi in df.groupby('subject'):
   matrix=pd.crosstab(dfi.target,dfi[f+'_'+m]).reindex(index=labs,columns=labs,fill_value=0).to_numpy()
   n=matrix.sum(1)
   v=matrix.sum(0)
   present=n>0
   f1=2*matrix.diagonal()/np.maximum(1,n+v)
   ba=np.mean(matrix.diagonal()[present]/n[present])
   perperson.append((ba,f1[present].mean(),f1.mean()))
  for metric,x in zip(('balanced_accuracy','f1_present','f1_fixed7'),np.array(perperson).T):
   eq(ci(x),test(stats.loc[m,f,metric],'estimate lo hi'))
   if m=='LR':ref[metric]=x
   else:eq(ci(x-ref[metric]),test(vs.loc[m,f,metric],'improvement lo hi'))
  eq(np.std(wrong[m,f],ddof=1),stats.loc[m,f,'error']['sd'])
print('Verified SD, balanced accuracy and both definitions of macro-F1.')
