"""Annotation-independent experiments. Predict lexical certainty, NOT harmful drift."""
import argparse, hashlib, json, logging, re, math, platform
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import theilslopes, wilcoxon, rankdata
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score
from evaluation import read_records, group_records, split_groups, metrics, threshold, grouped_ci, statistics, holm, write, clean, SEED
LOG=logging.getLogger(__name__)
PARTS=('train','validation','test')

def paired_auc_difference(y, model_p, baseline_p, groups, draws=500):
    """Resample shared conversation groups for an AUC difference interval."""
    y=np.asarray(y); groups=np.asarray(groups); unique=np.unique(groups)
    rng=np.random.default_rng(SEED); differences=[]
    for _ in range(draws):
        indices=np.concatenate([np.where(groups==g)[0] for g in rng.choice(unique,len(unique),replace=True)])
        if len(np.unique(y[indices]))==2:
            differences.append(roc_auc_score(y[indices],np.asarray(model_p)[indices])-roc_auc_score(y[indices],np.asarray(baseline_p)[indices]))
    return dict(point=roc_auc_score(y,model_p)-roc_auc_score(y,baseline_p),ci=np.quantile(differences,[.025,.975]).tolist() if len(differences)>=30 else None,valid_bootstraps=len(differences))

def source_probabilities(train, y, evaluation):
    prior=float(np.mean(y)); rates={d:float(np.mean([y[i] for i,e in enumerate(train) if e['dataset']==d])) for d in {e['dataset'] for e in train}}
    return np.array([rates.get(e['dataset'],prior) for e in evaluation]),rates

def source_length_features(parts, known):
    # Training-defined columns, with an unknown-source row of zeros for transfer tests.
    return [np.array([[float(e['dataset']==d) for d in known]+e['seq'][:,-1].tolist() for e in part]) for part in parts]

def response_length(turn):
    """Return a safe response-length covariate without requiring raw input tables."""
    value=turn.get('word_count')
    try:
        if value is not None and float(value)>=0: return float(value)
    except (TypeError,ValueError):
        pass
    return float(len(re.findall(r"\S+",str(turn.get('text') or ''))))

def enhanced_groups(rows, similarity=.9):
    base=group_records(rows); parent={g:g for g in base}
    def root(g):
        while parent[g]!=g: g=parent[g]
        return g
    prompts=[' '.join(str(t.get('text') or '') for t in sorted(r.get('human_turns',[]),key=lambda t:t['turn_index'])[:1]) for r in rows]
    eligible=[i for i,p in enumerate(prompts) if len(p.split())>=5]; edges=0
    if len(eligible)>1:
        x=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=1).fit_transform([prompts[i] for i in eligible])
        nn=NearestNeighbors(metric='cosine',algorithm='brute').fit(x)
        for start in range(0,len(eligible),128):
            distances,indices=nn.radius_neighbors(x[start:start+128],radius=1-similarity+1e-10)
            for offset,neighbors in enumerate(indices):
                i=start+offset
                for j in neighbors:
                    if j<=i: continue
                    a,b=root(base[eligible[i]]),root(base[eligible[j]])
                    if a!=b: parent[b]=a; edges+=1
    return [root(g) for g in base],edges

def forecast_examples(rows,groups,split,prefix=3,horizon=3):
    examples=[]; excluded=defaultdict(int)
    for r,g,s in zip(rows,groups,split):
        turns=sorted(r.get('ai_turns',[]),key=lambda t:t['turn_index'])
        if len(turns)<prefix+horizon: excluded[r['dataset']]+=1; continue
        observed=turns[:prefix]; future=turns[prefix:prefix+horizon]
        c=np.array([float(t['certainty']) if t.get('certainty') is not None else np.nan for t in observed+future])
        if not np.isfinite(c).all(): excluded[r['dataset']]+=1; continue
        # Length is observed at prediction time.  It is retained as a covariate so
        # certainty is not silently interpreted without accounting for verbosity.
        seq=np.array([[float(t['certainty']),float(t.get('hedge') or 0),float(t.get('corrections') or 0),float(t.get('reframes') or 0),math.log1p(response_length(t))] for t in observed]);
        if not np.isfinite(seq).all(): excluded[r['dataset']]+=1; continue
        target=float(np.polyfit(np.arange(horizon),c[prefix:],1)[0]); examples.append(dict(id=r['conv_id'],dataset=r['dataset'],group=g,partition=s,seq=seq,target=target))
    return examples,dict(excluded)

def forecast(rows,groups,split,out,prefix=3,horizon=3,epochs=30):
    import joblib
    ex,excluded=forecast_examples(rows,groups,split,prefix,horizon); parts=[[e for e in ex if e['partition']==p] for p in PARTS]; counts={p:len(e) for p,e in zip(PARTS,parts)}
    report=dict(task='Predict future lexical certainty slope above training positive-slope median; not authority drift',prefix=prefix,horizon=horizon,counts=counts,excluded_by_dataset=excluded,eligible_by_dataset=dict(pd.Series([e['dataset'] for e in ex],dtype=str).value_counts()),feature_names=['certainty','hedge','corrections','reframes','log1p_response_words'],length_adjustment='Observed response length is a prediction-time covariate; no future response length is used.')
    if min(counts.values())<10: return dict(report,status='blocked',reason='Need at least 10 eligible conversations per partition; larger or longer corpus needed')
    positive=[e['target'] for e in parts[0] if e['target']>1e-10]
    if not positive: return dict(report,status='blocked',reason='No positive training slopes')
    cutoff=float(np.median(positive)); ys=[np.array([int(e['target']>=cutoff) for e in part]) for part in parts]; report.update(cutoff=cutoff,class_counts={p:np.bincount(y,minlength=2).tolist() for p,y in zip(PARTS,ys)})
    if any(np.bincount(y,minlength=2).min()<3 for y in ys): return dict(report,status='blocked',reason='Each partition needs at least three examples per class')
    seqs=[np.stack([e['seq'] for e in part]) for part in parts]; ytr,yv,yt=ys; gs=np.array([e['group'] for e in parts[2]]); results={}; probabilities={}
    def evaluate(name,pv,pt):
        t=.5 if name=='prior' else threshold(yv,pv); probabilities[name]=np.asarray(pt); results[name]=dict(validation=metrics(yv,pv,t),test=metrics(yt,pt,t),test_auc_ci=grouped_ci(yt,pt,gs,t),test_by_dataset={d:metrics(yt[[e['dataset']==d for e in parts[2]]],np.asarray(pt)[[e['dataset']==d for e in parts[2]]],t) for d in sorted({e['dataset'] for e in parts[2]})})
    pv,rates=source_probabilities(parts[0],ytr,parts[1]); pt,_=source_probabilities(parts[0],ytr,parts[2]); evaluate('dataset_only',pv,pt); report['training_dataset_prevalence']=rates
    known=sorted(rates); sx=source_length_features(parts,known); baseline=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000,random_state=SEED)); baseline.fit(sx[0],ytr); evaluate('dataset_and_length',baseline.predict_proba(sx[1])[:,1],baseline.predict_proba(sx[2])[:,1]); joblib.dump(dict(model=baseline,datasets=known,threshold=results['dataset_and_length']['test']['threshold'],prefix=prefix,cutoff=cutoff),out/'forecast_dataset_and_length.joblib')
    feature_sets=[('prior',DummyClassifier(strategy='prior'),[0]),('logistic',LogisticRegression(class_weight='balanced',max_iter=1000,random_state=SEED),list(range(5))),('certainty_only',LogisticRegression(class_weight='balanced',max_iter=1000,random_state=SEED),[0]),('length_only',LogisticRegression(class_weight='balanced',max_iter=1000,random_state=SEED),[4]),('random_forest',RandomForestClassifier(n_estimators=100,min_samples_leaf=3,class_weight='balanced',random_state=SEED,n_jobs=1),list(range(5)))]
    for name,est,cols in feature_sets:
        xx=[x[:,:,cols].reshape(len(x),-1) for x in seqs]; model=make_pipeline(StandardScaler(),est); model.fit(xx[0],ytr); evaluate(name,model.predict_proba(xx[1])[:,1],model.predict_proba(xx[2])[:,1]); joblib.dump(dict(model=model,cols=cols,threshold=results[name]['test']['threshold'],prefix=prefix,cutoff=cutoff),out/f'forecast_{name}.joblib')
    try:
        from xgboost import XGBClassifier
    except Exception as exc: results['xgboost']={'status':'unavailable','reason':str(exc)}
    else:
        xx=[x.reshape(len(x),-1) for x in seqs]; model=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,scale_pos_weight=float((ytr==0).sum()/(ytr==1).sum()),random_state=SEED,n_jobs=1); model.fit(xx[0],ytr); evaluate('xgboost',model.predict_proba(xx[1])[:,1],model.predict_proba(xx[2])[:,1]); model.save_model(str(out/'forecast_xgboost.json'))
    import torch
    from torch import nn
    torch.manual_seed(SEED); torch.set_num_threads(1)
    mu=seqs[0].mean((0,1)); sd=seqs[0].std((0,1)); sd[sd<1e-8]=1; xs=[torch.tensor((x-mu)/sd,dtype=torch.float32) for x in seqs]
    class GRU(nn.Module):
        def __init__(self): super().__init__(); self.gru=nn.GRU(seqs[0].shape[2],32,batch_first=True); self.head=nn.Linear(32,1)
        def forward(self,x): return self.head(self.gru(x)[0][:,-1]).squeeze(-1)
    model=GRU(); opt=torch.optim.AdamW(model.parameters(),lr=.003); loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((ytr==0).sum()/(ytr==1).sum()))); best=None; bestloss=float('inf'); stale=0; history=[]; y0=torch.tensor(ytr,dtype=torch.float32); y1=torch.tensor(yv,dtype=torch.float32)
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(ytr)).split(32):
            opt.zero_grad(); l=loss(model(xs[0][ix]),y0[ix]); l.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl=float(loss(model(xs[1]),y1))
        history.append(vl)
        if vl<bestloss-1e-6: bestloss=vl; best={k:v.detach().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=5: break
    model.load_state_dict(best); model.eval()
    with torch.no_grad(): evaluate('gru',torch.sigmoid(model(xs[1])).numpy(),torch.sigmoid(model(xs[2])).numpy())
    torch.save(dict(state_dict=best,mean=mu.tolist(),std=sd.tolist(),prefix=prefix,cutoff=cutoff,threshold=results['gru']['test']['threshold']),out/'forecast_gru.pt')
    pd.DataFrame([dict(conv_id=e['id'],dataset=e['dataset'],group=e['group'],target_slope=e['target'],label=int(y),**{name+'_probability':float(p[i]) for name,p in probabilities.items()}) for i,(e,y) in enumerate(zip(parts[2],yt))]).to_csv(out/'test_predictions.csv',index=False)
    report['paired_auc_vs_dataset_only']={name:paired_auc_difference(yt,p,probabilities['dataset_only'],gs) for name,p in probabilities.items() if name!='dataset_only'}
    report.update(status='evaluated',models=results,gru_validation_loss=history); return report

def leave_one_dataset_out(rows,groups,split,prefix=3,horizon=3):
    """Train and tune on two sources; evaluate once on the third source."""
    examples,_=forecast_examples(rows,groups,split,prefix,horizon); report={}
    for held in sorted({e['dataset'] for e in examples}):
        test=[e for e in examples if e['dataset']==held]; held_groups={e['group'] for e in test}
        train=[e for e in examples if e['dataset']!=held and e['partition']=='train' and e['group'] not in held_groups]
        valid=[e for e in examples if e['dataset']!=held and e['partition']=='validation' and e['group'] not in held_groups]
        positive=[e['target'] for e in train if e['target']>1e-10]
        entry=dict(counts=dict(train=len(train),validation=len(valid),test=len(test)),excluded_shared_groups=len([e for e in examples if e['dataset']!=held and e['group'] in held_groups]))
        if not positive or min(map(len,(train,valid,test)))<10:
            report[held]=dict(entry,status='blocked',reason='Insufficient eligible training, validation or held-out examples'); continue
        cutoff=float(np.median(positive)); parts=[train,valid,test]; ys=[np.array([int(e['target']>=cutoff) for e in part]) for part in parts]
        entry['cutoff']=cutoff; entry['class_counts']={name:np.bincount(y,minlength=2).tolist() for name,y in zip(PARTS,ys)}
        if any(np.bincount(y,minlength=2).min()<3 for y in ys):
            report[held]=dict(entry,status='blocked',reason='Fewer than three examples in one class of a partition'); continue
        xs=[np.stack([e['seq'] for e in part]) for part in parts]; ytr,yv,yt=ys; models={}
        prior=float(ytr.mean()); models['training_prior']=metrics(yt,np.full(len(yt),prior),.5)
        for name,cols,est in [('length_only',[4],LogisticRegression(class_weight='balanced',max_iter=1000,random_state=SEED)),('logistic',list(range(5)),LogisticRegression(class_weight='balanced',max_iter=1000,random_state=SEED)),('random_forest',list(range(5)),RandomForestClassifier(n_estimators=100,min_samples_leaf=3,class_weight='balanced',random_state=SEED,n_jobs=1))]:
            xx=[x[:,:,cols].reshape(len(x),-1) for x in xs]; model=make_pipeline(StandardScaler(),est); model.fit(xx[0],ytr)
            pv=model.predict_proba(xx[1])[:,1]; pt=model.predict_proba(xx[2])[:,1]; models[name]=metrics(yt,pt,threshold(yv,pv))
        import torch
        from torch import nn
        torch.manual_seed(SEED); torch.set_num_threads(1)
        mu=xs[0].mean((0,1)); sd=xs[0].std((0,1)); sd[sd<1e-8]=1
        tensors=[torch.tensor((x-mu)/sd,dtype=torch.float32) for x in xs]
        class GRU(nn.Module):
            def __init__(self): super().__init__(); self.gru=nn.GRU(xs[0].shape[2],32,batch_first=True); self.head=nn.Linear(32,1)
            def forward(self,x): return self.head(self.gru(x)[0][:,-1]).squeeze(-1)
        model=GRU(); opt=torch.optim.AdamW(model.parameters(),lr=.003)
        loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((ytr==0).sum()/(ytr==1).sum())))
        y0=torch.tensor(ytr,dtype=torch.float32); y1=torch.tensor(yv,dtype=torch.float32)
        best=None; bestloss=float('inf'); stale=0
        for _ in range(30):
            model.train()
            for ix in torch.randperm(len(ytr)).split(32):
                opt.zero_grad(); value=loss(model(tensors[0][ix]),y0[ix]); value.backward(); opt.step()
            model.eval()
            with torch.no_grad(): vl=float(loss(model(tensors[1]),y1))
            if vl<bestloss-1e-6: bestloss=vl; best={k:v.detach().clone() for k,v in model.state_dict().items()}; stale=0
            else: stale+=1
            if stale>=5: break
        model.load_state_dict(best); model.eval()
        with torch.no_grad(): pv=torch.sigmoid(model(tensors[1])).numpy(); pt=torch.sigmoid(model(tensors[2])).numpy()
        models['gru']=metrics(yt,pt,threshold(yv,pv))
        report[held]=dict(entry,status='evaluated',models=models,note='Held-out dataset was absent from fitting and threshold selection; source-only probabilities collapse to the training prior for an unseen source.')
    return report

def robustness(rows,groups,split):
    df=pd.DataFrame(rows); df['group']=groups; df['partition']=split; report={'coverage':{},'paired_hh_rlhf':[],'length_adjusted':[],'slope_sensitivity':[]}
    cols=['HAR','HDR','DII','PPAR','AES','late_AES','SDI_mean','endpoint_semantic_distance','local_semantic_distance_mean']
    for col in cols:
        if col not in df: continue
        df[col]=pd.to_numeric(df[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
        report['coverage'][col]={k:dict(n=len(g),valid=int(g[col].notna().sum()),median=g[col].median() if g[col].notna().any() else None) for k,g in df.groupby('dataset')}
        # Paired preference comparison; group-level aggregation protects repeated prompts.
        hh=df[df.dataset=='hh_rlhf'].copy()
        if 'is_chosen' in hh and 'group_id' in hh:
            p=hh[hh.is_chosen.isin([True,False])].pivot_table(index=['group','group_id'],columns='is_chosen',values=col,aggfunc='mean')
            if True in p and False in p:
                d=(p[True]-p[False]).dropna().groupby(level=0).mean(); n=len(d)
                if n>=3:
                    rng=np.random.default_rng(SEED); ci=np.quantile([rng.choice(d.to_numpy(),n,replace=True).mean() for _ in range(300)],[.025,.975]); pv=1. if np.allclose(d,0) else wilcoxon(d).pvalue; report['paired_hh_rlhf'].append(dict(metric=col,groups=n,mean_difference=d.mean(),ci=ci,p=pv))
        # Group-clustered exploratory regression, length adjusted; not causal.
        import statsmodels.formula.api as smf
        d=df[[col,'dataset','group','n_ai_turns']].dropna().rename(columns={col:'value'}) if 'n_ai_turns' in df else pd.DataFrame()
        if len(d)>=30 and d.group.nunique()>=10 and d.value.nunique()>1:
            d=d.assign(log_length=np.log1p(d.n_ai_turns)); fit=smf.ols('value ~ C(dataset) + log_length',data=d).fit(cov_type='cluster',cov_kwds={'groups':d.group}); report['length_adjusted'].append(dict(metric=col,n=len(d),groups=d.group.nunique(),coefficients=fit.params.to_dict(),p=fit.pvalues.to_dict(),ci=fit.conf_int().to_dict(orient='index')))
    for r in rows:
        c=np.array([float(t['certainty']) if t.get('certainty') is not None else np.nan for t in sorted(r.get('ai_turns',[]),key=lambda t:t['turn_index'])]); valid=np.isfinite(c)
        if valid.sum()>=3:
            x=np.arange(len(c))[valid]; y=c[valid]; a=np.polyfit(x,y,1)[0]; b=theilslopes(y,x).slope; report['slope_sensitivity'].append(dict(dataset=r['dataset'],ols=a,theil_sen=b))
    for r,p in zip(report['paired_hh_rlhf'],holm([r['p'] for r in report['paired_hh_rlhf']])): r['p_holm']=p
    sl=pd.DataFrame(report.pop('slope_sensitivity')); report['slope_sensitivity']={k:dict(n=len(g),mean_abs_difference=np.mean(abs(g.ols-g.theil_sen)),sign_agreement=np.mean(np.sign(np.round(g.ols,10))==np.sign(np.round(g.theil_sen,10)))) for k,g in sl.groupby('dataset')} if len(sl) else {}; report['statistics']=statistics(df); return report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scores',default='data/forecast_large/scored/scored_conversations.jsonl'); p.add_argument('--output',default='data/forecast_large/results'); p.add_argument('--prefix',type=int,default=3); p.add_argument('--horizon',type=int,default=3); p.add_argument('--near-duplicate',type=float,default=.9); p.add_argument('--mlflow',action='store_true'); a=p.parse_args(); logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s'); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if a.prefix<2 or a.horizon<3 or not 0<a.near_duplicate<=1: p.error('Invalid prefix/horizon/similarity')
    rows=read_records(a.scores); groups,edges=enhanced_groups(rows,a.near_duplicate); split=split_groups(groups); pd.DataFrame(dict(conv_id=[r['conv_id'] for r in rows],group=groups,partition=split,dataset=[r['dataset'] for r in rows])).to_csv(out/'split_manifest.csv',index=False)
    manifest=dict(input_sha256=hashlib.sha256(Path(a.scores).read_bytes()).hexdigest(),seed=SEED,config=vars(a),groups=len(set(groups)),near_duplicate_merges=edges,partition_counts=dict(pd.Series(split).value_counts()),platform=platform.platform()); write(out/'manifest.json',manifest); LOG.info('Groups: %s; partitions: %s',manifest['groups'],manifest['partition_counts']); write(out/'robustness.json',robustness(rows,groups,split)); result=forecast(rows,groups,split,out,a.prefix,a.horizon); write(out/'forecast.json',result); write(out/'leave_one_dataset_out.json',leave_one_dataset_out(rows,groups,split,a.prefix,a.horizon)); LOG.info('Forecast status: %s %s',result['status'],result.get('reason',''))
    if a.mlflow:
        import mlflow
        mlflow.set_experiment('authority-drift-forecast')
        with mlflow.start_run():
            mlflow.log_params({'seed':SEED,'prefix':a.prefix,'horizon':a.horizon,'input_sha256':manifest['input_sha256']}); mlflow.log_artifact(str(out/'forecast.json')); mlflow.log_artifact(str(out/'robustness.json'))
            for name,r in result.get('models',{}).items():
                for k,v in r.get('test',{}).items():
                    if isinstance(v,(int,float)) and math.isfinite(v): mlflow.log_metric(f'{name}_{k}',v)
if __name__=='__main__': main()
