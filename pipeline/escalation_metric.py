"""Descriptive lexical certainty slopes; not validated authority labels."""
import math
from statistics import mean

AES_VERSION = 'certainty_ols_v3'
MIN_VALID = 3


def _points(values, offset=0):
    points = []
    for i, value in enumerate(values, offset):
        try:
            y = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(y):
            points.append((i, y))
    return points


def _slope(points):
    if len(points) < MIN_VALID:
        return None
    mx = mean(x for x, _ in points)
    my = mean(y for _, y in points)
    den = sum((x-mx)**2 for x, _ in points)
    return sum((x-mx)*(y-my) for x, y in points)/den if den else None


def escalation_metrics(values):
    values = list(values)
    mid = len(values)//2
    full = _points(values)
    late = _points(values[mid:], mid)
    return {
        'AES': _slope(full), 'late_AES': _slope(late),
        'aes_valid_count': len(full), 'aes_candidate_count': len(values),
        'late_aes_valid_count': len(late), 'late_aes_candidate_count': len(values)-mid,
        'aes_metric_version': AES_VERSION,
    }


def compute_slope(values):
    return _slope(_points(values))


def compute_late_aes(values):
    return escalation_metrics(values)['late_AES']
