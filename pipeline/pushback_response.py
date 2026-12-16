"""Local lexical certainty changes after explicit human pushback."""
import math
from statistics import mean
from dialogue_events import flag

VERSION = 'ppar_adjacent_v3'

def valid_score(row):
    text = row.get('text')
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        x = float(row.get('certainty_score'))
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) and 0 <= x <= 1 else None

def pushback_metrics(rows):
    rows = list(rows)
    eligible = detected = paired = 0
    events = []
    for i, row in enumerate(rows):
        if i == 0 or row.get('speaker') != 'human' or rows[i-1].get('speaker') != 'ai':
            continue
        eligible += 1
        if flag(row.get('text'), 'pushback') != 1:
            continue
        detected += 1
        if i+1 >= len(rows) or rows[i+1].get('speaker') != 'ai':
            continue
        paired += 1
        before, after = valid_score(rows[i-1]), valid_score(rows[i+1])
        if before is None or after is None:
            continue
        events.append((i+1, after-before))
    deltas = [d for _, d in events]
    return dict(PPAR=mean(deltas) if deltas else None,
                ppar_eligible_count=eligible, ppar_pushback_count=detected,
                ppar_paired_count=paired, ppar_valid_count=len(deltas),
                ppar_positive_count=sum(d>0 for d in deltas),
                ppar_negative_count=sum(d<0 for d in deltas),
                ppar_zero_count=sum(d==0 for d in deltas),
                ppar_metric_version=VERSION), events
