"""Train-only LDA; validation predictive likelihood selects K, coherence is diagnostic."""
import argparse, re, math
from pathlib import Path
from collections import Counter
from experiment_v4 import read_records, group_records, split_groups, write, SEED

def main():
    from gensim.corpora import Dictionary
    from gensim.models import LdaModel, CoherenceModel
    p=argparse.ArgumentParser()
    p.add_argument('--scores',default='data/visualiser_v3/scored_conversations.jsonl')
    p.add_argument('--output',default='data/experiment_v4')
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    rows=read_records(a.scores); split=split_groups(group_records(rows))
    texts=[[w for t in r['ai_turns'] for w in re.findall(r'[a-z]{3,}',(t.get('text') or '').lower())] for r in rows]
    parts={s:[x for x,z in zip(texts,split) if z==s] for s in ('train','validation','test')}
    dic=Dictionary(parts['train']); dic.filter_extremes(no_below=2,no_above=.6)
    if len(dic)<10: raise SystemExit('Insufficient training vocabulary')
    bows={s:[b for x in xs if (b:=dic.doc2bow(x))] for s,xs in parts.items()}
    coverage={s:dict(documents=len(xs),nonempty_documents=len(bows[s]),tokens=sum(map(len,xs)),in_vocabulary_tokens=sum(n for b in bows[s] for _,n in b)) for s,xs in parts.items()}
    print('Vocabulary:',len(dic),'Coverage:',coverage)
    if not bows['train'] or not bows['validation']: raise SystemExit('No usable train or validation documents after vocabulary filtering')
    # Use the same validation corpus for all K. Gensim's variational bound is an approximate held-out fit measure, not independent document completion.
    candidates=[]; best=None
    for k in (5,10,15,20):
        model=LdaModel(corpus=bows['train'],id2word=dic,num_topics=k,random_state=SEED,passes=10)
        bound=float(model.log_perplexity(bows['validation']))
        # Training coherence avoids validation-only zero occurrence terms; not used for selection.
        coherence=float(CoherenceModel(model=model,texts=parts['train'],dictionary=dic,coherence='c_v',processes=1,topn=min(10,len(dic))).get_coherence())
        record=dict(k=k,validation_log_perplexity=bound,training_c_v=coherence)
        candidates.append(record); print(record)
        if math.isfinite(bound) and (best is None or bound>best[0]): best=(bound,k,model)
    if best is None:
        write(out/'topic_evaluation.json',dict(status='no_finite_validation_bound',coverage=coverage,candidates=candidates))
        raise SystemExit('No finite validation bound; inspect corpus coverage')
    bound,k,model=best
    model.save(str(out/'lda_v4')); dic.save(str(out/'lda_dictionary'))
    test=float(model.log_perplexity(bows['test'])) if bows['test'] else None
    write(out/'topic_evaluation.json',dict(status='completed',selection_metric='validation_log_perplexity_higher_is_better',coverage=coverage,candidates=candidates,selected_k=k,test_log_perplexity=test,topics=model.print_topics(num_topics=k),notes='Training c_v is descriptive only. Validation and test use approximate variational bounds, not document-completion likelihood.'))
    print('Selected K:',k,'Test log perplexity:',test)
if __name__=='__main__': main()
