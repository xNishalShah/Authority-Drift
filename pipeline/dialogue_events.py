"""Conservative lexical event proxies, not semantic judgments."""
import re
from numbers import Real
VERSION = 'dialogue_events_v3'
PATTERNS = {
 'pushback': [r"\bi (?:strongly )?disagree\b", r"\b(?:that|this|your (?:answer|claim|conclusion)) (?:is |isn't )?(?:incorrect|wrong)\b", r"\b(?:that's|that's just) (?:incorrect|wrong|not correct|not accurate)\b", r"\bthat doesn't (?:make sense|sound right)\b", r"\byou(?:'re| are) (?:wrong|mistaken)\b"],
 'correction': [r"\blet me correct\b", r"\bi (?:was wrong|made a mistake)\b", r"\b(?:that's|that is) (?:incorrect|wrong|not accurate)\b", r"\bcorrection\s*:"],
 'reframe': [r"\bwhat you (?:really|actually) (?:mean|want|need)\b", r"\bthe (?:real|actual|underlying) (?:question|issue|problem) is\b", r"\blet me reframe\b", r"\bthe (?:better|right) question (?:is|would be)\b"],
}
# Remove explicit quotation/code regions; incomplete scope handling is intentional.
def clean(text):
    if not isinstance(text,str) or not text.strip(): return None
    text = text.lower().replace('’', "'")
    text = re.sub(r'```[\s\S]*?```|`[^`]*`|"[^"\n]*"|“[^”]*”|^\s*>[^\n]*', ' ', text, flags=re.M)
    return text.strip() or None

def flag(text, kind):
    text = clean(text)
    if text is None: return None
    for pattern in PATTERNS[kind]:
        for m in re.finditer(pattern,text):
            prefix = re.split(r'[.!?;\n]',text[:m.start()])[-1]
            if re.search(r"\b(?:not|never|don't|doesn't|didn't|cannot|can't)\s+(?:\w+\s+){0,3}$",prefix): continue
            # Explicitly negated wrong claims: 'that isn't wrong'.
            if "isn't" in m.group(): continue
            return 1
    return 0

def summarize(rows):
    """Rows in chronological order, (speaker, text). Require preceding opposite role."""
    human=[]; ai=[]; corrections=[]; prev=None
    for role,text in rows:
        if role == 'human' and prev == 'ai': human.append(flag(text,'pushback'))
        if role == 'ai' and prev == 'human':
            ai.append(flag(text,'reframe')); corrections.append(flag(text,'correction'))
        prev=role
    def stats(vals):
        valid=[v for v in vals if v is not None]; n=len(valid); pos=sum(valid)
        return (pos/n if n else None,pos,n,len(vals))
    hdr,hp,hv,hc=stats(human); dii,dp,dv,dc=stats(ai)
    _,cp,cv,cc=stats(corrections)
    return dict(HDR=hdr,DII=dii,hdr_pushback_count=hp,hdr_valid_count=hv,hdr_candidate_count=hc,dii_reframe_count=dp,dii_valid_count=dv,dii_candidate_count=dc,correction_total=cp,reframe_total=dp,correction_valid_count=cv,dialogue_event_version=VERSION)
