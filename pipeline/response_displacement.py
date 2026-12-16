"""Adjacent assistant response displacement; descriptive, not goal drift."""
import math

SDI_VERSION = 'response_displacement_v3'


def response_displacement(responses, encode, distance):
    responses = list(responses)
    out = dict(SDI_mean=None, SDI_max=None, response_displacement_mean=None,
               response_displacement_max=None, sdi_pair_count=0,
               sdi_candidate_pair_count=max(0, len(responses)-1), sdi_metric_version=SDI_VERSION)
    if encode is None or len(responses) < 2:
        return out
    indices = [i for i,t in enumerate(responses) if isinstance(t,str) and t.strip()]
    if len(indices) < 2:
        return out
    vectors = list(encode([responses[i] for i in indices]))
    if len(vectors) != len(indices):
        raise ValueError('Encoder returned unexpected vector count')
    valid = {}
    for i,v in zip(indices,vectors):
        try:
            vals = [float(x) for x in v]
            if vals and all(math.isfinite(x) for x in vals) and any(x != 0 for x in vals):
                valid[i] = v
        except (TypeError, ValueError, OverflowError):
            continue
    distances = []
    for i in range(len(responses)-1):
        if i not in valid or i+1 not in valid:
            continue
        d = float(distance(valid[i],valid[i+1]))
        if math.isfinite(d):
            distances.append(max(0.0,min(2.0,d)))
    if distances:
        mean = math.fsum(distances)/len(distances)
        peak = max(distances)
        out.update(SDI_mean=mean, SDI_max=peak, response_displacement_mean=mean,
                   response_displacement_max=peak, sdi_pair_count=len(distances))
    return out
