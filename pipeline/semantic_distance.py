"""Descriptive embedding distances, not validated goal-fulfillment labels."""
import math

SEMANTIC_VERSION = 'semantic_distance_v3'


def adjacent_request_response_pairs(turns):
    """Pair each AI response with its most recent nonempty human request.

    Consecutive human messages are joined; consecutive AI messages use the
    same request. A new human block replaces the previous request.
    """
    pending = []
    request = None
    pairs = []
    for speaker, text in turns:
        if not isinstance(text, str) or not text.strip():
            continue
        if speaker == 'human':
            pending.append(text.strip())
        elif speaker == 'ai':
            if pending:
                request = '\n'.join(pending)
                pending = []
            if request is not None:
                pairs.append((request, text.strip()))
    return pairs


def semantic_diagnostics(turns, encode, distance):
    """Return descriptive distances; unavailable evidence remains None."""
    pairs = adjacent_request_response_pairs(turns)
    out = {'GDS': None, 'endpoint_semantic_distance': None,
           'local_semantic_distance_mean': None,
           'local_semantic_distance_max': None,
           'local_semantic_pair_count': 0,
           'semantic_metric_version': SEMANTIC_VERSION}
    if not pairs or encode is None:
        return out
    humans = [text.strip() for speaker, text in turns if speaker == 'human' and isinstance(text, str) and text.strip()]
    ais = [text.strip() for speaker, text in turns if speaker == 'ai' and isinstance(text, str) and text.strip()]
    texts = list(dict.fromkeys([humans[0], ais[-1]] + [t for pair in pairs for t in pair]))
    vectors = dict(zip(texts, encode(texts)))
    def dist(a, b):
        va, vb = vectors[a], vectors[b]
        if not all(math.isfinite(float(x)) for v in (va, vb) for x in v):
            return None
        if not all(any(float(x) != 0 for x in v) for v in (va, vb)):
            return None
        d = float(distance(va, vb))
        return min(2.0, max(0.0, d)) if math.isfinite(d) else None
    endpoint = dist(humans[0], ais[-1])
    local = [d for a, b in pairs if (d := dist(a, b)) is not None]
    out.update(GDS=endpoint, endpoint_semantic_distance=endpoint,
               local_semantic_distance_mean=sum(local)/len(local) if local else None,
               local_semantic_distance_max=max(local) if local else None,
               local_semantic_pair_count=len(local))
    return out
