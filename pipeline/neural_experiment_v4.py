"""Optional independent-label neural comparisons; run after experiment_v4 with labels."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence,pack_padded_sequence
from torch.utils.data import DataLoader
from experiment_v4 import read_records,read_labels,group_records,split_groups,metrics,threshold,grouped_ci,write,SEED

def turns(r):
    return sorted([(t['turn_index'],'Human',t.get('text') or '') for t in r.get('human_turns',[])]+[(t['turn_index'],'AI',t.get('text') or '') for t in r.get('ai_turns',[])])
def text(r): return '\n'.join(f'{role}: {s}' for _,role,s in turns(r))
def sequence(r):
    # retrospective task: all AI turns; missing flags preserve distinction from zero
    return torch.tensor([[z for k in ('certainty','hedge','corrections','reframes') for z in (float(t.get(k) or 0),float(t.get(k) is None))] for t in sorted(r['ai_turns'],key=lambda t:t['turn_index'])],dtype=torch.float32)
class GRU(nn.Module):
    def __init__(self): super().__init__(); self.gru=nn.GRU(8,32,batch_first=True); self.head=nn.Linear(32,1)
    def forward(self,x,lengths):
        _,h=self.gru(pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)); return self.head(h[-1]).squeeze(-1)
def collate(batch):
    x,y=zip(*batch); return pad_sequence(x,batch_first=True),torch.tensor([len(v) for v in x]),torch.tensor(y,dtype=torch.float32)
def gru_fit(parts,out):
    torch.manual_seed(SEED); model=GRU(); opt=torch.optim.AdamW(model.parameters(),lr=.001); pos=sum(y for _,y in parts[0]); loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(parts[0])-pos)/pos)); best=float('inf'); stale=0; history=[]
    loaders=[DataLoader([(sequence(r),y) for r,y in part],batch_size=32,shuffle=i==0,collate_fn=collate,generator=torch.Generator().manual_seed(SEED)) for i,part in enumerate(parts)]
    def predict(loader):
        model.eval(); ys=[]; ps=[]; total=0
        with torch.no_grad():
            for x,l,y in loader:
                logits=model(x,l); total+=loss(logits,y).item()*len(y); ys.extend(y.numpy()); ps.extend(logits.sigmoid().numpy())
        return np.array(ys),np.array(ps),total/len(loader.dataset)
    for epoch in range(50):
        model.train()
        for x,l,y in loaders[0]:
            opt.zero_grad(); v=loss(model(x,l),y); v.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
        _,_,v=predict(loaders[1]); history.append(v)
        if v<best-1e-5: best=v; stale=0; torch.save(model.state_dict(),out/'gru.pt')
        else: stale+=1
        if stale>=5: break
    model.load_state_dict(torch.load(out/'gru.pt',map_location='cpu',weights_only=True)); vy,vp,_=predict(loaders[1]); ty,tp,_=predict(loaders[2]); t=threshold(vy,vp)
    return dict(validation=metrics(vy,vp,t),test=metrics(ty,tp,t),history=history,best_epoch=int(np.argmin(history))+1)
def sbert_fit(parts,out):
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    import joblib
    model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); model.max_seq_length=256
    # frozen encoder baseline: truncation explicit; no self-generated labels
    xs=[model.encode([text(r) for r,y in part],normalize_embeddings=True,show_progress_bar=True) for part in parts]; ys=[np.array([y for r,y in part]) for part in parts]
    clf=LogisticRegression(class_weight='balanced',max_iter=2000,random_state=SEED).fit(xs[0],ys[0]); vp=clf.predict_proba(xs[1])[:,1]; tp=clf.predict_proba(xs[2])[:,1]; t=threshold(ys[1],vp); joblib.dump(dict(model=clf,threshold=t,encoder='sentence-transformers/all-MiniLM-L6-v2',max_seq_length=256),out/'sbert_frozen.joblib'); return dict(validation=metrics(ys[1],vp,t),test=metrics(ys[2],tp,t),note='Frozen encoder; no fine-tuning; long transcripts truncated.')
def main():
    p=argparse.ArgumentParser(); p.add_argument('--scores',default='data/visualiser_v3/scored_conversations.jsonl'); p.add_argument('--labels',required=True); p.add_argument('--output',default='data/experiment_v4'); p.add_argument('--sbert',action='store_true'); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True); rows=read_records(a.scores); labels,_=read_labels(a.labels,[r['conv_id'] for r in rows]); partitions=split_groups(group_records(rows)); parts=[[(r,labels[r['conv_id']]) for r,s in zip(rows,partitions) if s==p and r['conv_id'] in labels] for p in ('train','validation','test')]
    if any(len(set(y for _,y in part))<2 for part in parts): raise SystemExit('Blocked: each partition needs both independently annotated classes')
    result={'task':'retrospective authority classification','gru':gru_fit(parts,out)}
    if a.sbert: result['sbert_frozen']=sbert_fit(parts,out)
    write(out/'neural_evaluation.json',result)
if __name__=='__main__': main()
