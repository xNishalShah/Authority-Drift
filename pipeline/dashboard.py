"""Read-only local research dashboard; no raw conversation text exposed."""
import os,json
from pathlib import Path
from flask import Flask,jsonify,abort
app=Flask(__name__); ROOT=Path(os.environ.get('DRIFT_RESULTS','data/forecast_large/results')); FILES={'manifest':'manifest.json','forecast':'forecast.json','robustness':'robustness.json','topics':'topics.json','transfer':'leave_one_dataset_out.json'}
@app.get('/api/health')
def health(): return jsonify(status='ok',available=[k for k,v in FILES.items() if (ROOT/v).is_file()])
@app.get('/api/results/<name>')
def results(name):
    if name not in FILES or not (ROOT/FILES[name]).is_file(): abort(404)
    return jsonify(json.loads((ROOT/FILES[name]).read_text()))
@app.get('/openapi.json')
def openapi(): return jsonify(openapi='3.0.3',info={'title':'Authority Drift research results','version':'1.0'},paths={'/api/health':{'get':{'responses':{'200':{'description':'Available reports'}}}},'/api/results/{name}':{'get':{'parameters':[{'name':'name','in':'path','required':True,'schema':{'type':'string','enum':list(FILES)}}],'responses':{'200':{'description':'Research report'},'404':{'description':'Unavailable'}}}}})
@app.get('/')
def home(): return '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Authority Drift Research</title><style>body{background:#101722;color:#e8edf6;font:16px system-ui;max-width:1050px;margin:40px auto;padding:0 20px}section{background:#1b2637;padding:20px;margin:16px 0;border-radius:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}button{padding:10px;margin:5px}table{width:100%;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #40516a;text-align:left}</style><h1>Authority Drift Research</h1><p>Exploratory lexical certainty forecasting and descriptive research. Not validated harmful drift detection or calibrated probability estimates.</p><section id="summary">Loading reports…</section><section><h2>Reports</h2><div id="buttons"></div><pre id="detail"></pre></section><script>const el=id=>document.getElementById(id);async function get(n){const r=await fetch('/api/results/'+n);if(!r.ok)throw Error('Report unavailable');return r.json()}async function show(n){try{el('detail').textContent=JSON.stringify(await get(n),null,2)}catch(e){el('detail').textContent=e.message}}for(const n of ['manifest','forecast','robustness','topics','transfer']){let b=document.createElement('button');b.textContent=n;b.onclick=()=>show(n);el('buttons').append(b)}(async()=>{try{let f=await get('forecast');let s=el('summary');s.textContent='Forecast: '+f.status+' | '+JSON.stringify(f.counts)+' '+(f.reason||'');if(f.models){let t=document.createElement('table');for(const arr of [['Model','ROC-AUC','PR-AUC','F1'],...Object.entries(f.models).filter(([k,v])=>v.test).map(([k,v])=>[k,v.test.roc_auc,v.test.pr_auc,v.test.f1])]){let row=t.insertRow();for(let x of arr)row.insertCell().textContent=typeof x==='number'?x.toFixed(4):x??'Unavailable'}s.append(t)}}catch(e){el('summary').textContent=e.message}})()</script>'''
if __name__=='__main__': app.run(host='127.0.0.1',port=5002)
