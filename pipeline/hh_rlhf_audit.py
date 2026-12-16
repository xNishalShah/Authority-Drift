"""Audit existing parsed HH-RLHF records; no downloads or text in report."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

MARKER = re.compile(r'(?:\A|\n\n)(Human|Assistant):[ \t]*')

def parse_transcript(raw):
    if not isinstance(raw, str):
        return []
    raw = raw.replace('\r\n', '\n').strip()
    matches = list(MARKER.finditer(raw))
    if not matches or raw[:matches[0].start()].strip():
        return []
    return [('human' if m.group(1) == 'Human' else 'ai',
             raw[m.end():matches[i+1].start() if i+1 < len(matches) else len(raw)].strip())
            for i,m in enumerate(matches)]

def audit(parsed_path, metrics_path):
    import pandas as pd
    metrics = pd.read_parquet(metrics_path, columns=['conv_id','dataset'])
    scored = set(metrics.loc[metrics.dataset == 'hh_rlhf','conv_id'])
    rows = [json.loads(line) for line in Path(parsed_path).read_text().splitlines() if line.strip()]
    ids = [r['conv_id'] for r in rows]
    report = {'parsed_records':len(rows),'unique_ids':len(set(ids)), 'duplicate_ids':len(ids)-len(set(ids)), 'metrics_ids':len(scored), 'missing_metrics_ids':sorted(scored-set(ids)), 'excluded':[], 'included_quality_flags':Counter(), 'excluded_quality_flags':Counter()}
    for r in rows:
        turns = r['turns']; roles = [t.get('speaker') for t in turns]
        flags = []
        if not turns: flags.append('no_turns')
        if 'human' not in roles: flags.append('missing_human')
        if 'ai' not in roles: flags.append('missing_ai')
        if roles and roles[0]!='human': flags.append('starts_without_human')
        if any(not isinstance(t.get('text'),str) or not t['text'].strip() for t in turns): flags.append('empty_message')
        if any(a==b for a,b in zip(roles,roles[1:])): flags.append('consecutive_same_speaker')
        if r['conv_id'] in scored: report['included_quality_flags'].update(flags)
        else:
            report['excluded_quality_flags'].update(flags or ['unknown'])
            report['excluded'].append({'conv_id':r['conv_id'],'flags':flags or ['unknown']})
    report['excluded_records']=len(report['excluded'])
    return report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--parsed',default='data/parsed/hh_rlhf.jsonl'); p.add_argument('--metrics',default='data/features/conversation_metrics.parquet'); p.add_argument('--output',default='data/audit/hh_rlhf_exclusions.json'); a=p.parse_args()
    report=audit(a.parsed,a.metrics); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2)); print(json.dumps({k:v for k,v in report.items() if k!='excluded'},indent=2)); print(f'Report: {out}')
if __name__=='__main__': main()
