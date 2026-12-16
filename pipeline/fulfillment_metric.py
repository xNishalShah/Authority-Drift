"""Instruction fulfillment requires independent contextual assessment."""
IFG_VERSION = 'human_annotation_pending_v3'


def fulfillment_fields():
    """Keep legacy column nullable; never substitute similarity for fulfillment."""
    return {'IFG': None, 'instruction_fulfillment_gap': None,
            'ifg_status': 'not_annotated', 'ifg_metric_version': IFG_VERSION}


def annotated_gap(label):
    """Proposed ordinal coding for future adjudicated annotations, not model output."""
    mapping = {'complete': 0.0, 'partial': 0.5, 'not_fulfilled': 1.0,
               'not_assessable': None}
    if label not in mapping:
        raise ValueError('Unknown fulfillment annotation')
    return mapping[label]
