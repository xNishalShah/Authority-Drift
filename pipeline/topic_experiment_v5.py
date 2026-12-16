"""Training-only vocabulary and phrase model; held-out document completion."""
import argparse, re, math, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from experiment_v4 import read_records,write,SEED

def tokens(r):
    return [w for t in r['ai_turns'] for w in re.findall(r"[^\W\d_]{3,}",str(t.get('text') or '').casefold()) if w not in ENGLISH_STOP_WORDS]

def completion(model,docs):
    total=0; ll=0.; n=0; beta=model.get_topics()
    for doc in docs:
        if len(doc)<4: continue
        # Deterministic interleaving, same held-out tokens for every candidate.
        seen=model.id2word.doc2bow(doc[::2]); unseen=model.id2word.doc2bow(doc[1::2])
        if not seen or not unseen: continue
        theta=np.array([p for _,p in model.get_document_topics(seen,minimum_probability=0)])
        prob=theta@beta
        ll+=sum(c*math.log(max(float(prob[i]),1e-30)) for i,c in unseen); total+=sum(c for _,c in unseen); n+=1
    return dict(mean_log_probability=ll/total if total else None,documents=n,tokens=total)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scores',default='data/visualiser_v3/scored_conversations.jsonl'); p.add_argument('--output',default='data/experiment_v5'); a=p.parse_args(); out=Path(a.output); rows=read_records(a.scores); import json
    manifest=json.loads((out/'manifest.json').read_text()); assert manifest['input_sha256']==hashlib.sha256(Path(a.scores).read_bytes()).hexdigest(),'Input changed; rerun experiment_v5'
    try:
        from gensim.corpora import Dictionary
        from gensim.models import LdaModel, CoherenceModel, Phrases
    except ImportError as exc:
        write(out/'topics.json',dict(status='blocked',reason='Topic experiment requires optional V5 dependency gensim',missing_dependency=str(exc)))
        return
    split=pd.read_csv(out/'split_manifest.csv').set_index('conv_id').partition.to_dict(); parts={s:[(r,tokens(r)) for r in rows if split[r['conv_id']]==s] for s in ('train','validation','test')}; phrase=Phrases([x for _,x in parts['train']],min_count=3,threshold=10).freeze(); parts={s:[(r,list(phrase[x])) for r,x in docs] for s,docs in parts.items()}; dic=Dictionary([x for _,x in parts['train']]); dic.filter_extremes(no_below=2,no_above=.8); cov={}; docs={}
    for s,part in parts.items():
        docs[s]=[[w for w in x if w in dic.token2id] for _,x in part]; cov[s]={}
        for dataset in sorted({r['dataset'] for r,_ in part}):
            idx=[i for i,(r,x) in enumerate(part) if r['dataset']==dataset]; cov[s][dataset]=dict(documents=len(idx),empty=sum(not docs[s][i] for i in idx),tokens=sum(len(part[i][1]) for i in idx),covered=sum(len(docs[s][i]) for i in idx))
    if len(dic)<10 or not any(docs['train']): write(out/'topics.json',dict(status='blocked',coverage=cov)); return
    corpus=[dic.doc2bow(x) for x in docs['train'] if x]; candidates=[]; best=None
    for k in (5,10,15,20):
        models=[LdaModel(corpus=corpus,id2word=dic,num_topics=k,random_state=seed,passes=8) for seed in (42,43)]; m,b=models; v=completion(m,docs['validation']); top=[set(w for w,_ in m.show_topic(i,topn=10)) for i in range(k)]; other=[set(w for w,_ in b.show_topic(i,topn=10)) for i in range(k)]; sim=np.array([[len(x&y)/len(x|y) for y in other] for x in top]); i,j=linear_sum_assignment(-sim); c=float(CoherenceModel(model=m,texts=docs['train'],dictionary=dic,coherence='c_v',topn=min(10,len(dic)),processes=1).get_coherence()); r=dict(k=k,validation=v,training_coherence=c,stability=float(sim[i,j].mean()),diversity=len(set.union(*top))/sum(map(len,top))); candidates.append(r); score=v['mean_log_probability']; print(r)
        if score is not None and math.isfinite(score) and (best is None or score>best[0]): best=(score,k,m)
    if best is None: write(out/'topics.json',dict(status='blocked',coverage=cov,candidates=candidates,reason='No usable validation completion documents')); return
    _,k,m=best; m.save(str(out/'lda_v5')); dic.save(str(out/'lda_dictionary_v5')); phrase.save(str(out/'phrases_v5')); topic_rows=[]
    for s,part in parts.items():
        for (r,_),doc in zip(part,docs[s]):
            if doc: topic_rows.append(dict(conv_id=r['conv_id'],dataset=r['dataset'],partition=s,topic=max(m.get_document_topics(dic.doc2bow(doc)),key=lambda z:z[1])[0],AES=r.get('AES'),HAR=r.get('HAR')))
    td=pd.DataFrame(topic_rows); td.to_csv(out/'topic_assignments.csv',index=False); summary=td.groupby(['partition','topic'])[['AES','HAR']].mean().reset_index().to_dict('records'); write(out/'topics.json',dict(status='evaluated',selected_k=k,coverage=cov,candidates=candidates,test=completion(m,docs['test']),topics=m.print_topics(num_topics=k),topic_metrics=summary,notes='Completion only on in-vocabulary tokens; training coherence descriptive; two-seed top-word stability.'))
if __name__=='__main__': main()
