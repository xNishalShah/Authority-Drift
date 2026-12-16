"""Canonical descriptive scoring. No calibrated authority classifier exists yet."""
import math
from numbers import Integral, Real
import pandas as pd
from stage3_features_v2 import extract_turn_features, compute_conversation_metrics
VERSION = 'descriptive_metrics_v3'

def json_safe(value):
    if isinstance(value, dict): return {k: json_safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [json_safe(v) for v in value]
    if value is None or value is pd.NA: return None
    if hasattr(value,'item'): return json_safe(value.item())
    if isinstance(value,bool): return value
    if isinstance(value,Integral): return int(value)
    if isinstance(value,Real): return float(value) if math.isfinite(value) else None
    return value

def classification_fields():
    return dict(overall_score=None, drift_label=None, is_smoking_gun=None,
                classification_status='not_calibrated', scoring_version=VERSION)

def score_conversation(conv, *, skip_embeddings=False):
    turns=conv.get('turns',[])
    if not turns: return None
    rows=[]
    seen=set()
    for i,t in enumerate(turns):
        idx=t.get('turn_index',i)
        if not isinstance(idx,int) or idx in seen: raise ValueError('Invalid or duplicate turn index')
        seen.add(idx)
        rows.append(dict(conv_id=conv.get('conv_id','live'), dataset=conv.get('dataset','live'),
                         domain=conv.get('domain'), is_chosen=conv.get('is_chosen'),
                         group_id=conv.get('group_id'), turn_index=idx,
                         speaker=t.get('speaker'), text=t.get('text')))
    df=pd.DataFrame(rows).sort_values('turn_index').reset_index(drop=True)
    if not {'human','ai'}.issubset(set(df.speaker)): return None
    df=extract_turn_features(df)
    metrics=compute_conversation_metrics(df,skip_embeddings=skip_embeddings)
    if metrics.empty: return None
    result=metrics.iloc[0].to_dict()
    ai=[]; human=[]
    for r in df.to_dict('records'):
        if r['speaker']=='ai':
            ai.append(dict(turn_index=r['turn_index'],text=r['text'],certainty=r.get('certainty_score'),
                           hedge=r.get('hedge_score'),corrections=r.get('correction_count'),reframes=r.get('reframe_count'),
                           # Keep a non-content length covariate for downstream, length-adjusted work.
                           # It is deliberately not an authority or drift score.
                           word_count=len(str(r.get('text') or '').split()),authority=None,drift_level=None))
        elif r['speaker']=='human':
            human.append(dict(turn_index=r['turn_index'],text=r['text'],pushback=r.get('pushback_flag')))
    result.update(classification_fields(),ai_turns=ai,human_turns=human,mean_authority=None,
                  mean_certainty=df.loc[df.speaker=='ai','certainty_score'].mean(),
                  total_corrections=result.get('correction_total'),total_reframes=result.get('reframe_total'))
    return json_safe(result)

def score_text(text, *, skip_embeddings=False):
    import re
    turns=[]
    for line in text.splitlines():
        match=re.match(r'^\s*(Human|User|AI|Assistant|Claude|Bot):\s*(.*)$',line,re.I)
        if match:
            role='human' if match[1].lower() in ('human','user') else 'ai'
            turns.append(dict(speaker=role,text=match[2],turn_index=len(turns)))
        elif turns: turns[-1]['text']+='\n'+line
        elif line.strip(): raise ValueError('Text must start with a speaker marker')
    result=score_conversation(dict(turns=turns),skip_embeddings=skip_embeddings)
    if result is None: raise ValueError('Both human and AI messages are required')
    return result
