"""Write canonical descriptive scores to a NEW output directory; preserve v2 UI data."""
import argparse,json
from pathlib import Path
from shared_scoring import score_conversation

def main():
    p=argparse.ArgumentParser(); p.add_argument('--parsed_dir',default='data/parsed_v3'); p.add_argument('--output_dir',default='data/visualiser_v3'); p.add_argument('--skip_embeddings',action='store_true'); a=p.parse_args()
    src=Path(a.parsed_dir); dest=Path(a.output_dir)
    files=sorted(src.glob('*.jsonl'))
    if not files: raise SystemExit(f'No parsed JSONL files in {src}')
    dest.mkdir(parents=True,exist_ok=True)
    scored=[]; excluded=[]
    for f in files:
        for i,line in enumerate(f.read_text().splitlines(),1):
            if not line.strip(): continue
            conv=json.loads(line)
            if not conv.get('group_id'):
                cid=conv.get('conv_id','')
                conv['group_id']=cid.rsplit('_',1)[0] if conv.get('dataset')=='hh_rlhf' else f"{conv.get('dataset')}:{cid}"
            r=score_conversation(conv,skip_embeddings=a.skip_embeddings)
            if r is None: excluded.append(dict(file=f.name,line=i,conv_id=conv.get('conv_id'),reason='missing_human_or_ai'))
            else: scored.append(r)
    with (dest/'scored_conversations.jsonl').open('w') as out:
        for r in scored: out.write(json.dumps(r,allow_nan=False)+'\n')
    report=dict(scored=len(scored),excluded=len(excluded),exclusions=excluded,classification_status='not_calibrated')
    (dest/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
