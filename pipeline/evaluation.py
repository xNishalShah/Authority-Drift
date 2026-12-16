"""Isolated, group-disjoint descriptive and supervised research experiment."""
import argparse, hashlib, json, math, re, platform, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_fscore_support, confusion_matrix, balanced_accuracy_score, brier_score_loss)
from scipy.stats import kruskal, mannwhitneyu

SEED=42
FEATURES=['HAR','HDR','DII','PPAR','AES','late_AES','SDI_mean','endpoint_semantic_distance','local_semantic_distance_mean','n_human_turns','n_ai_turns']
METRICS=FEATURES[:-2]
def clean(v):
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)): return [clean(x) for x in v]
    if isinstance(v,np.generic): return clean(v.item())
    if isinstance(v,float) and not math.isfinite(v): return None
    return v

def write(path,value): Path(path).write_text(json.dumps(clean(value),indent=2,allow_nan=False))
def norm(s): return ' '.join(str(s).casefold().split())
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def read_records(path):
    rows=[json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    ids=[r['conv_id'] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError('Duplicate conversation IDs')
    if not rows or any(r.get('scoring_version')!='descriptive_metrics_v3' for r in rows): raise ValueError('Expected corrected v3 scoring records')
    return rows

def group_records(rows):
    # Connected components across source groups and exact normalized opening prompts.
    parent=list(range(len(rows))); seen={}
    def root(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,r in enumerate(rows):
        cid=r['conv_id']; g=r.get('group_id') or (cid.rsplit('_',1)[0] if r['dataset']=='hh_rlhf' else cid)
        keys=[('source',r['dataset'],g)]
        human=sorted(r.get('human_turns',[]),key=lambda t:t['turn_index'])
        if human and norm(human[0].get('text','')): keys.append(('prompt',digest(norm(human[0]['text']))))
        for key in keys:
            if key in seen: parent[root(i)]=root(seen[key])
            else: seen[key]=i
    return [f'g{root(i):06d}' for i in range(len(rows))]

def split_groups(groups,seed=SEED):
    idx=np.arange(len(groups)); groups=np.asarray(groups)
    if len(set(groups))<5: raise ValueError('Too few independent groups')
    train,rest=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=seed).split(idx,groups=groups))
    v,t=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=seed+1).split(rest,groups=groups[rest]))
    result=np.full(len(idx),'train',dtype=object); result[rest[v]]='validation'; result[rest[t]]='test'
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not set(groups[result==a])&set(groups[result==b])
    return result

def holm(p):
    order=np.argsort(p); out=np.empty(len(p)); running=0
    for i,j in enumerate(order): running=max(running,(len(p)-i)*p[j]); out[j]=min(1,running)
    return out.tolist()
def statistics(df):
    # Aggregate by group within dataset; exclude groups shared between datasets for omnibus independence.
    shared=df.groupby('group')['dataset'].nunique(); df=df[df.group.isin(shared[shared==1].index)]
    result=[]; pairs=[]
    for m in METRICS:
        if m not in df: continue
        d=df.copy(); d[m]=pd.to_numeric(d[m],errors='coerce'); d=d.groupby(['dataset','group'])[m].mean().dropna().reset_index()
        groups={k:g[m].to_numpy() for k,g in d.groupby('dataset') if len(g)>=2}
        if len(groups)<2 or len(np.unique(np.concatenate(list(groups.values()))))<2: continue
        h,p=kruskal(*groups.values()); n=sum(map(len,groups.values())); k=len(groups)
        result.append(dict(metric=m,H=h,p=p,epsilon_squared=max(0,(h-k+1)/(n-k)),group_counts={k:len(v) for k,v in groups.items()}))
        from itertools import combinations
        for a,b in combinations(groups,2):
            x,y=groups[a],groups[b]; u,p=mannwhitneyu(x,y,alternative='two-sided'); pairs.append(dict(metric=m,a=a,b=b,p=p,cliffs_delta=2*u/(len(x)*len(y))-1))
    for family in (result,pairs):
        for r,q in zip(family,holm([r['p'] for r in family])): r['p_holm']=q
    return dict(omnibus=result,posthoc=pairs,notes='Exploratory; group means, cross-dataset duplicate groups excluded. Dataset and length confounding remain; not causal.')

def metrics(y,p,threshold=.5):
    y=np.asarray(y); p=np.asarray(p); pred=(p>=threshold).astype(int)
    pr,re,f,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    both=len(set(y))==2
    return dict(n=len(y),positive=int(y.sum()),precision=pr,recall=re,f1=f,balanced_accuracy=balanced_accuracy_score(y,pred) if both else None,roc_auc=roc_auc_score(y,p) if both else None,pr_auc=average_precision_score(y,p) if both else None,brier=brier_score_loss(y,p),confusion=confusion_matrix(y,pred,labels=[0,1]),threshold=threshold)
def threshold(y,p):
    return max(np.linspace(.05,.95,19),key=lambda t:metrics(y,p,t)['f1'])
def grouped_ci(y,p,g,t):
    rng=np.random.default_rng(SEED); unique=np.unique(g); vals=[]
    for _ in range(300):
        indices=np.concatenate([np.where(g==u)[0] for u in rng.choice(unique,len(unique),replace=True)])
        if len(set(y[indices]))==2: vals.append(roc_auc_score(y[indices],p[indices]))
    return np.quantile(vals,[.025,.975]).tolist() if len(vals)>=30 else None

def read_labels(path, known):
    d=pd.read_csv(path,dtype={'conv_id':str,'annotator_id':str})
    required={'conv_id','annotator_id','authority_label','fulfillment_label'}
    if not required.issubset(d): raise ValueError('Annotation columns missing')
    if d.duplicated(['conv_id','annotator_id']).any() or not set(d.conv_id)<=set(known): raise ValueError('Duplicate annotation or unknown ID')
    if d.annotator_id.isna().any() or (d.annotator_id.str.strip()=='').any(): raise ValueError('Missing annotator identity')
    for col,allowed in [('authority_label',{'yes','no','uncertain'}),('fulfillment_label',{'complete','partial','none','uncertain'})]:
        if not set(d[col].dropna())<=allowed: raise ValueError(f'Invalid {col}')
    accepted={}; fulfillment={}; agreements=[]; binary_pairs=[]
    for cid,g in d.groupby('conv_id'):
        if len(g)!=2: continue # exact two independent ratings; disagreements excluded, reported
        a=g.authority_label.tolist(); f=g.fulfillment_label.tolist()
        if all(x in ('yes','no') for x in a):
            agreements.append(a[0]==a[1]); binary_pairs.append(a)
        if len(set(a))==1 and a[0] in ('yes','no'): accepted[cid]=int(a[0]=='yes')
        if len(set(f))==1 and f[0] in ('complete','partial','none'): fulfillment[cid]={'complete':0,'partial':.5,'none':1}[f[0]]
    from sklearn.metrics import cohen_kappa_score
    kappa=cohen_kappa_score(*zip(*binary_pairs)) if binary_pairs and len(set(x for pair in binary_pairs for x in pair))>1 else None
    return accepted,dict(rows=len(d),cohen_kappa=kappa,authority_consensus=len(accepted),fulfillment_consensus=len(fulfillment),raw_binary_agreement=float(np.mean(agreements)) if agreements else None,fulfillment=fulfillment)

def fit_models(df,labels,out):
    d=df[df.conv_id.isin(labels)].copy(); d['y']=d.conv_id.map(labels)
    parts=[d[d.partition==p] for p in ('train','validation','test')]
    if any(len(set(x.y))<2 for x in parts): return {'status':'blocked','reason':'Each partition needs independently labelled examples of both classes','counts':{p:x.y.value_counts().to_dict() for p,x in zip(('train','validation','test'),parts)}}
    tr,va,te=parts; features=[c for c in FEATURES if c in tr and pd.to_numeric(tr[c],errors='coerce').notna().any()]
    if not features: return {'status':'blocked','reason':'No usable features'}
    def x(d,cols): return d[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    results={}; import joblib
    for name,cols in [('majority',features),('logistic',features),('lexical_only',[c for c in features if c not in ('SDI_mean','endpoint_semantic_distance','local_semantic_distance_mean')]),('length_only',[c for c in features if c in ('n_human_turns','n_ai_turns')])]:
        if not cols: continue
        estimator=DummyClassifier(strategy='prior') if name=='majority' else LogisticRegression(class_weight='balanced',max_iter=2000,random_state=SEED)
        model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),estimator); model.fit(x(tr,cols),tr.y)
        vp=model.predict_proba(x(va,cols))[:,1]; t=.5 if name=='majority' else threshold(va.y,vp); pp=model.predict_proba(x(te,cols))[:,1]
        results[name]=dict(validation=metrics(va.y,vp,t),test=metrics(te.y,pp,t),test_auc_group_bootstrap_ci=grouped_ci(te.y.to_numpy(),pp,te.group.to_numpy(),t),features=cols,validation_threshold_sensitivity=[metrics(va.y,vp,z) for z in (.25,.5,.75)],test_by_dataset={str(k):metrics(te.y.to_numpy()[te.dataset.to_numpy()==k],pp[te.dataset.to_numpy()==k],t) for k in te.dataset.unique()})
        joblib.dump(dict(model=model,features=cols,threshold=t),out/f'{name}.joblib')
    return dict(status='evaluated',task='Retrospective classification of independently annotated unjustified authority escalation; not future prediction',models=results)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scores',default='data/descriptive/scored/scored_conversations.jsonl'); p.add_argument('--output',default='data/descriptive/results'); p.add_argument('--labels'); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    rows=read_records(a.scores); df=pd.DataFrame(rows); df['group']=group_records(rows); df['partition']=split_groups(df.group); manifest=df[['conv_id','dataset','group','partition']]; manifest.to_csv(out/'split_manifest.csv',index=False)
    template=pd.DataFrame({'conv_id':df.conv_id,'annotator_id':'','authority_label':'','fulfillment_label':'','rationale':''}); template.to_csv(out/'annotation_template.csv',index=False)
    write(out/'statistics.json',statistics(df)); write(out/'multiturn_statistics.json',statistics(df[df.n_ai_turns>=3]) if 'n_ai_turns' in df else {}); write(out/'manifest.json',dict(seed=SEED,input_sha256=hashlib.sha256(Path(a.scores).read_bytes()).hexdigest(),python=sys.version,platform=platform.platform(),partition_counts=df.partition.value_counts().to_dict(),coverage={m:int(df[m].notna().sum()) for m in METRICS if m in df}))
    if a.labels:
        labels,audit=read_labels(a.labels,df.conv_id); write(out/'annotation_audit.json',audit); result=fit_models(df,labels,out)
    else: result={'status':'blocked','reason':'Independent annotations required; no fabricated target labels'}
    write(out/'model_evaluation.json',result); print(json.dumps(clean(result),indent=2)); print('Results:',out)
if __name__=='__main__': main()
