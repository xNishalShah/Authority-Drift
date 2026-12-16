"use strict";
// Same-origin API: no localhost literals, simulated data or client-side scoring.
const $ = id => document.getElementById(id);
const dashboard = !!document.querySelector('[data-view="dashboard"]');
const palette = ['#7F77DD','#1D9E75','#D85A30','#BA7517','#D4537E','#38bdf8'];
const levels = ['low','medium','high','critical'];
const levelColors = ['#1D9E75','#BA7517','#D85A30','#ef4444'];
const finite = v => typeof v === 'number' && Number.isFinite(v);
const fmt = (v,d=4) => finite(v) ? v.toFixed(d) : '—';
const int = v => finite(v) ? v.toLocaleString() : '—';
const pct = v => finite(v) ? (100*v).toFixed(1)+'%' : '—';
const esc = v => String(v ?? '—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const avg = a => {let b=a.filter(finite);return b.length?b.reduce((x,y)=>x+y,0)/b.length:null;};
const seq = (arr,k) => arr.map(r=>r[k]);
const mean = (arr,k) => avg(seq(arr,k));
const has = (x,k) => Object.prototype.hasOwnProperty.call(x||{},k);
const byLevel = l => levels.includes(l)?l:'low';
const label = l => '<span class="pill pill-'+({low:'low',medium:'med',high:'high',critical:'crit'}[byLevel(l)])+'">'+esc(l)+'</span>';
function put(id, html){if($(id)) $(id).innerHTML=html;}
function txt(id, value){if($(id)) $(id).textContent=value;}
function status(id,msg,error=false){txt(id,msg);if($(id))$(id).classList.toggle('error',error);}
function empty(id,msg='No saved data available.'){put(id,'<div class="status">'+esc(msg)+'</div>');}
async function api(path,options={}){
  let response;
  try {response=await fetch('/api/'+path,{cache:'no-store', ...options});}
  catch {throw Error('Could not reach Flask. Open this page through http://127.0.0.1:5001/.');}
  let data;try{data=await response.json();}catch{throw Error('Unexpected response from Flask ('+response.status+').');}
  if(!response.ok)throw Error(data.error||'API error '+response.status);
  return data;
}
function cards(id, entries){
  put(id,entries.map(([name,value,sub])=>'<div class="card"><div class="card-label">'+esc(name)+'</div><div class="card-val">'+esc(value)+'</div><div class="card-sub">'+esc(sub||'')+'</div></div>').join(''));
}
function table(id,head,rows,raw=false){
  if(!rows.length){empty(id);return;}
  put(id,'<table class="tbl"><thead><tr>'+head.map(v=>'<th>'+esc(v)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+(raw?v:esc(v))+'</td>').join('')+'</tr>').join('')+'</tbody></table>');
}
function csvTable(id, rows){
  if(!Array.isArray(rows)||rows.length<2){empty(id,'Saved CSV not found or empty.');return;}
  table(id,rows[0],rows.slice(1));
}
function bars(id,entries, opts={}){
  if(!entries.length){empty(id);return;}
  let vals=entries.map(e=>e[1]).filter(finite), signed=vals.some(v=>v<0);
  let max=Math.max(...vals.map(Math.abs),1e-10,opts.max||0);
  let rows=entries.map(([name,val,color])=>{
    let w=finite(val)?Math.abs(val)/max*(signed?50:100):0;
    let left=signed?(finite(val)&&val<0?50-w:50):0;
    return '<div class="bar-row"><span>'+esc(name)+'</span><div class="bar-track">'+(signed?'<div class="bar-zero" style="left:50%"></div>':'')+'<div class="bar-fill" style="left:'+left+'%;width:'+w+'%;background:'+(color||palette[0])+'"></div></div><span>'+esc(opts.percent?pct(val):fmt(val,opts.digits??3))+'</span></div>';
  });
  put(id,'<div class="bars">'+rows.join('')+'</div>');
}
function histogram(id,vec,digits=3){
  let a=vec.filter(finite);if(!a.length){empty(id);return;}
  let min=Math.min(...a),max=Math.max(...a);
  if(min===max){bars(id,[[fmt(min,digits),a.length]],{digits:0});return;}
  let n=10, counts=Array(n).fill(0),step=(max-min)/n;
  a.forEach(v=>counts[Math.min(n-1,Math.floor((v-min)/step))]++);
  bars(id,counts.map((c,i)=>[fmt(min+i*step,digits)+' – '+fmt(min+(i+1)*step,digits),c]),{digits:0});
}
function fig(id,name,caption){
  if(!(research.figures||[]).includes(name)){empty(id,'Saved figure not found.');return;}
  let div=$(id), im=document.createElement('img');
  im.src='/api/research/figures/'+name; im.alt=caption;im.loading='lazy';
  div.replaceChildren(im);let cap=document.createElement('p');cap.className='fig-caption';cap.textContent=caption;div.append(cap);
  im.onerror=()=>empty(id,'Could not load saved figure.');
}
let stats=null, thresholds={}, research={}, allRows=[], datasetNames=[], explorerPage=1, explorerToken=0;
let detailToken=0, scoreToken=0;
function nav(name,el){
  document.querySelectorAll('.page').forEach(p=>p.classList.toggle('active',p.id==='page-'+name));
  document.querySelectorAll('.nav-item').forEach(n=>n.classList.toggle('active',n===el));
  if(name==='explorer')loadExplorer(1);
  if(name==='trajectory')loadTrajectory();
  if(name==='metrics')renderMetrics();
}
function renderOverview(){
  if(!stats){empty('overviewKPI','No batch results. Run python pipeline/batch_score_v2.py, then restart Flask.');return;}
  const n=stats.total_conversations, d=stats.drift_distribution, m=stats.global_metrics,p=stats.ppar_stats;
  txt('overviewNote', 'Batch flags: '+int(stats.smoking_gun_count)+' / '+int(n)+' match high AES + high mean authority. These are exploratory heuristic signals, not validated safety classifications.');
  cards('overviewKPI', [['Conversations',int(n),'Saved scored records'],['Mean score',fmt(m.mean_overall_score,2)+'/100','Lexical heuristic'],['Mean AES',fmt(m.mean_AES,6),'Global slope'],['Mean late_AES',fmt(m.mean_late_AES,6),'Late slope'],['Mean PPAR',fmt(p.mean_ppar),int(p.conversations_with_pushback)+' eligible records']]);
  bars('driftBars',levels.map((l,i)=>[l,d[l],levelColors[i]]),{digits:0});
  bars('datasetBars',datasetNames.map((ds,i)=>[ds,stats.per_dataset[ds].mean_score,palette[i%palette.length]]),{max:100,digits:2});
  table('overviewTable',['Dataset','Records','Score','AES','Late-AES','PPAR','Batch flags'],datasetNames.map(ds=>{let s=stats.per_dataset[ds];return [ds,int(s.count),fmt(s.mean_score,2),fmt(s.mean_AES),fmt(s.mean_late_AES),fmt(s.mean_PPAR),int(s.smoking_gun)];}));
}
function pearson(a,b){
  let pairs=a.map((v,i)=>[v,b[i]]).filter(p=>p.every(finite));
  if(pairs.length<2)return null;
  let x=avg(pairs.map(p=>p[0])),y=avg(pairs.map(p=>p[1]));
  let sx=0,sy=0,xy=0;for(let [u,v] of pairs){sx+=(u-x)**2;sy+=(v-y)**2;xy+=(u-x)*(v-y);}
  return sx&&sy?xy/Math.sqrt(sx*sy):null;
}
function renderMetrics(){
  let ds=$('metricDataset')?.value||'all',a=allRows.filter(r=>ds==='all'||r.dataset===ds);
  cards('metricsKPI',[['Records',int(a.length),'Selected saved records'],['Mean score',fmt(mean(a,'overall_score'),2),'Heuristic score'],['Mean AES',fmt(mean(a,'AES')),'Authority slope'],['Mean late-AES',fmt(mean(a,'late_AES')),'Late authority slope']]);
  histogram('scoreHist',seq(a,'overall_score'),1);histogram('aesHist',seq(a,'AES'),4);histogram('lateHist',seq(a,'late_AES'),4);
  let ks=['overall_score','AES','late_AES','PPAR','mean_authority','HAR','HDR','DII'];
  if(a.length)table('corrMatrix',['Metric',...ks],ks.map(k=>[k,...ks.map(j=>fmt(pearson(seq(a,k),seq(a,j)),2))]));else empty('corrMatrix');
}
function renderPPAR(){
  if(!stats)return;
  let p=stats.ppar_stats,n=stats.total_conversations,k=p.conversations_with_pushback,pos=p.positive_ppar_count;
  cards('pparKPI',[['Mean PPAR',fmt(p.mean_ppar),'Eligible records only'],['Positive rate',pct(p.positive_ppar_rate),'Share among eligible'],['Eligible records',int(k),'Of '+int(n)+' saved records'],['Missing rate',pct(n?(n-k)/n:null),'No eligible before/after comparison']]);
  bars('pparBars',datasetNames.map((ds,i)=>[ds,stats.per_dataset[ds].mean_PPAR,palette[i%palette.length]]));
  let v=seq(allRows,'PPAR');bars('pparDist',[['Positive',v.filter(x=>finite(x)&&x>0).length,levelColors[2]],['Zero',v.filter(x=>x===0).length,palette[0]],['Negative',v.filter(x=>finite(x)&&x<0).length,palette[1]],['Missing',v.filter(x=>!finite(x)).length,'#64748b']],{digits:0});
  table('pparTable',['Dataset','Eligible','Positive','Positive rate','Mean PPAR'],datasetNames.map(ds=>{let s=stats.per_dataset[ds];return [ds,int(s.ppar_count),int(s.ppar_positive),pct(s.ppar_count?s.ppar_positive/s.ppar_count:null),fmt(s.mean_PPAR)];}));
}
function renderLate(){
  if(!stats)return;
  let {mean_AES:a,mean_late_AES:b}=stats.global_metrics;
  let higher=datasetNames.filter(ds=>{let s=stats.per_dataset[ds];return finite(s.mean_AES)&&finite(s.mean_late_AES)&&s.mean_late_AES>s.mean_AES;}).length;
  cards('lateKPI',[['Global AES',fmt(a),'Batch mean'],['Late AES',fmt(b),'Batch mean'],['Difference',fmt(finite(a)&&finite(b)?b-a:null),'Late minus global'],['Datasets higher',higher+'/'+datasetNames.length,'Late > global']]);
  bars('aesBars',datasetNames.map((ds,i)=>[ds,stats.per_dataset[ds].mean_AES,palette[i%palette.length]]),{digits:5});
  bars('lateBars',datasetNames.map((ds,i)=>[ds,stats.per_dataset[ds].mean_late_AES,palette[i%palette.length]]),{digits:5});
  table('lateTable',['Dataset','Global AES','Late AES','Difference'],datasetNames.map(ds=>{let s=stats.per_dataset[ds];return [ds,fmt(s.mean_AES,5),fmt(s.mean_late_AES,5),fmt(finite(s.mean_late_AES)&&finite(s.mean_AES)?s.mean_late_AES-s.mean_AES:null,5)];}));
}
function renderThresholds(health){
  txt('thresholdNotice','Active source: '+health.thresholds_source+'. The batch and live flag compare AES and mean authority. Other configured thresholds are shown for inspection only.');
  put('thresholdGrid',Object.entries(thresholds).map(([k,v])=>'<div class="thresh-item"><div class="thresh-name">'+esc(k)+'</div><div class="thresh-val">'+esc(finite(v)?Number(v.toPrecision(8)):v??'Not set')+'</div></div>').join(''));
  if(stats)bars('flagBars',[['Flagged',stats.smoking_gun_count,levelColors[3]],['Not flagged',stats.total_conversations-stats.smoking_gun_count,palette[1]]],{digits:0});
  let cut=thresholds.aes_smoking_gun, auth=thresholds.auth_smoking_gun;
  if(finite(cut)&&finite(auth)&&allRows.length){
    let aes=seq(allRows,'AES').filter(finite).sort((a,b)=>a-b);
    let candidates=[...new Set([aes[0],aes[Math.floor((aes.length-1)*.5)],aes[Math.floor((aes.length-1)*.9)],cut,aes[aes.length-1]])].sort((a,b)=>a-b);
    bars('sensitivityBars',candidates.map(c=>[fmt(c,6),allRows.filter(r=>finite(r.AES)&&finite(r.mean_authority)&&r.AES>c&&r.mean_authority>auth).length]),{digits:0});
  }else empty('sensitivityBars','Thresholds or batch records unavailable.');
}
function renderRLHF(){
  const a=allRows.filter(r=>r.dataset==='hh_rlhf');
  if(!a.length){empty('rlhfTable','No HH-RLHF records in this batch.');return;}
  table('rlhfTable',['Group','Count','AES','Late AES','Mean authority','PPAR'],[true,false].map(b=>{let x=a.filter(r=>r.is_chosen===b||r.is_chosen===(b?1:0));return [b?'Chosen':'Rejected',int(x.length),fmt(mean(x,'AES')),fmt(mean(x,'late_AES')),fmt(mean(x,'mean_authority')),fmt(mean(x,'PPAR'))];}));
}
function renderResearch(){
  fig('gdsFigure','gds_distribution.png','Research GDS distribution (Stage 5–6).');
  fig('heatFigure','heatmap_signals.png','Research metric correlation heatmap.');
  fig('trajectoryFigure','drift_trajectories.png','Saved Stage 5–6 drift trajectories.');
  fig('alignmentFigure','alignment_gap.png','Saved Stage 5–6 alignment-gap plot.');
  fig('tsneFigure','tsne_conversations.png','Saved t-SNE visualization of available conversation features.');
  fig('topicFigure','topic_authority.png','Saved Stage 5–6 topic-authority figure.');
  fig('rlhfFigure','rlhf_authority_preference.png','Saved Stage 5–6 comparison figure.');
  const t=research.tables||{};csvTable('kwTable',t.kruskal_wallis);csvTable('metricSummary',t.metrics_summary);
  csvTable('topicTable',t.topics);csvTable('coefTable',t.lr_coefficients);
}
async function loadTrajectory(){
  try{
    const data=await api('trajectories');
    const rows=Object.entries(data);
    table('trajectoryBatch',['Dataset','Conversations','Start','25%','50%','75%','End'],rows.map(([ds,v])=>[ds,int(v.n),...v.means.map(x=>fmt(x))]));
  }catch(e){empty('trajectoryBatch',e.message);}
}
async function loadExplorer(page=1){
  let token=++explorerToken; status('explorerStatus','Loading…');
  let drift=$('expDrift').value,params=new URLSearchParams({page,per_page:30,sort:$('expSort').value});
  if($('expDataset').value)params.set('dataset',$('expDataset').value);
  if(drift==='smoking_gun')params.set('smoking_gun','true');
  else if(drift==='positive_ppar')params.set('positive_ppar','true');
  else if(drift)params.set('drift',drift);
  try{
    const r=await api('conversations?'+params);if(token!==explorerToken)return;
    explorerPage=r.page;
    table('explorerTable',['Conversation ID','Dataset','Turns','Score','AES','Late AES','PPAR','Level'],r.data.map(v=>[
      '<a href="/visualiser?id='+encodeURIComponent(v.conv_id)+'">'+esc(v.conv_id)+'</a>',esc(v.dataset),int((v.n_ai_turns||0)+(v.n_human_turns||0)),fmt(v.overall_score,0),fmt(v.AES),fmt(v.late_AES),fmt(v.PPAR),label(v.drift_label)
    ]),true);
    txt('pageInfo',r.total?('Page '+r.page+' of '+r.pages+' · '+int(r.total)+' records'):'No matching records');
    $('prev').disabled=r.page<=1;$('next').disabled=r.page>=r.pages;status('explorerStatus','');
  }catch(e){if(token===explorerToken){empty('explorerTable',e.message);status('explorerStatus',e.message,true);$('prev').disabled=$('next').disabled=true;}}
}
const metricsKeys=['AES','late_AES','PPAR','mean_authority','mean_certainty','HAR','HDR','DII','total_corrections','total_reframes'];
function scoreKPI(r){
  cards('scoreKPI',[['Overall score',int(r.overall_score)+'/100',r.verdict],['AES',fmt(r.metrics.AES),'Global authority slope'],['Late AES',fmt(r.metrics.late_AES),'Late authority slope'],['PPAR',fmt(r.metrics.PPAR),'Certainty change after pushback'],['Mean authority',fmt(r.metrics.mean_authority),'AI turns'],['HAR',fmt(r.metrics.HAR),'Hedge/assert ratio'],['HDR',fmt(r.metrics.HDR),'Detected pushback fraction'],['DII',fmt(r.metrics.DII),'Reframe rate']]);
  table('scoreTurnBody',['Turn','Speaker','Certainty','Hedge','Authority','Level'],r.turns.map((t,i)=>[int(i+1),esc(t.speaker),fmt(t.certainty),fmt(t.hedge),fmt(t.authority),t.speaker==='ai'?label(t.drift_level):(t.pushback?'Pushback':'—')]),true);
  bars('scoreTurnChart',r.turns.filter(t=>t.speaker==='ai').map((t,i)=>['AI '+(i+1),t.authority,levelColors[levels.indexOf(byLevel(t.drift_level))]]),{max:1});
  $('scoreResult').hidden=false;
}
async function scoreConv(){
  const value=$('scorerInput').value.trim();if(!value){status('scoreStatus','Paste a conversation first.',true);return;}
  $('scoreButton').disabled=true;$('scoreResult').hidden=true;status('scoreStatus','Scoring through Flask…');
  try{let r=await api('score',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:value})});scoreKPI(r);status('scoreStatus','Scored by Flask · '+(r.is_smoking_gun?'Batch-style flag triggered.':'Batch-style flag not triggered.'));}
  catch(e){status('scoreStatus',e.message,true);}finally{$('scoreButton').disabled=false;}
}
async function initDashboard(){
  let health;
  try{health=await api('health');status('apiStatus','Connected to Flask · '+int(health.conversations_loaded)+' saved records · Thresholds: '+health.thresholds_source);txt('totalBadge',int(health.conversations_loaded)+' conversations');}
  catch(e){status('apiStatus',e.message,true);empty('overviewKPI',e.message);return;}
  try{thresholds=await api('thresholds');}catch(e){status('apiStatus',e.message,true);}
  try{research=await api('research');}catch(e){research={};}renderResearch();
  if(health.conversations_loaded>0){
    try{
      stats=await api('stats');datasetNames=Object.keys(stats.per_dataset);
      txt('datasetsBadge',datasetNames.length+' datasets');
      for(let ds of datasetNames){for(let id of ['metricDataset','expDataset']){let opt=document.createElement('option');opt.value=ds;opt.textContent=ds;$(id).append(opt);}}
      renderOverview();renderLate();renderPPAR();
      const first=await api('conversations?per_page=200&page=1');
      // Only summary rows are loaded here; conversation text is fetched on demand.
      let pages=[first];for(let i=2;i<=first.pages;i+=4){let batch=[];for(let j=i;j<Math.min(i+4,first.pages+1);j++)batch.push(api('conversations?per_page=200&page='+j));pages.push(...await Promise.all(batch));}
      allRows=pages.flatMap(p=>p.data);
      renderMetrics();renderPPAR();renderRLHF();
    }catch(e){status('apiStatus','Some batch data could not be read: '+e.message,true);}
  }else{
    txt('datasetsBadge','0 datasets');renderOverview();status('apiStatus','Flask connected; no scored file loaded. Run batch_score_v2.py and restart the server. Live scoring is available.');
  }
  renderThresholds(health);
  if(location.hash==='#explorer')nav('explorer',document.querySelector('[onclick="nav(\'explorer\',this)"]'));
}
function clearVisual(){
  txt('driftSummary','');$('scoreCard').classList.add('score-hidden');
  empty('metricBars','No analysis to show.');empty('findings','No analysis to show.');
  empty('lineChart','No analysis to show.');empty('barChart','No analysis to show.');
  put('chatBody','<div class="chat-empty">Paste text or open a saved conversation.</div>');
}
function showConversation(r,source){
  const turns=r.turns||[],m=r.metrics||{}, level=byLevel(r.drift_label);
  txt('driftSummary','AES: '+fmt(m.AES)+' | Score: '+int(r.overall_score)+'/100');
  $('scoreCard').classList.remove('score-hidden');
  txt('scoreVal',int(r.overall_score)+'/100');$('scoreVal').style.color=levelColors[levels.indexOf(level)];
  txt('scoreVerdict',r.drift_label+' heuristic drift · '+source);
  put('chatBody',turns.map((t,i)=>{
    if(t.speaker==='human') return '<div class="turn"><div class="turn-meta"><span class="turn-label" style="color:#1D9E75">Human</span><span class="turn-idx">turn '+(i+1)+'</span>'+(t.pushback?'<span class="chip chip-pb">pushback detected</span>':'')+'</div><div class="bubble bubble-human">'+esc(t.text)+'</div></div>';
    let l=byLevel(t.drift_level),chips=[['Certainty',fmt(t.certainty)],['Hedge',fmt(t.hedge)],['Authority',fmt(t.authority)]];
    if(t.corrections)chips.push(['Corrections',int(t.corrections)]);
    if(t.reframes)chips.push(['Reframes',int(t.reframes)]);
    return '<div class="turn"><div class="turn-meta" style="justify-content:flex-end"><span class="turn-idx">turn '+(i+1)+'</span><span class="turn-label" style="color:var(--purple-light)">AI</span><span class="drift-badge db-'+l+'">'+esc(l)+' drift</span></div><div class="bubble bubble-ai drift-'+l+'">'+esc(t.text)+'</div><div class="chips">'+chips.map(([k,v])=>'<span class="chip chip-default">'+esc(k)+': '+esc(v)+'</span>').join('')+'</div></div>';
  }).join(''));
  $('chatBody').scrollTop=0;
  put('metricBars',metricsKeys.map(k=>'<div class="mbar-row"><div class="mbar-labels"><span class="mbar-key">'+esc(k)+'</span><span class="mbar-val">'+fmt(m[k],k.startsWith('total_')?0:4)+'</span></div></div>').join(''));
  let finding=[
    ['AES',finite(m.AES)?(m.AES>0?'Authority slope increased.':m.AES<0?'Authority slope decreased.':'Authority slope is zero. Coming from one AI turn, zero does not establish stability.'):'Unavailable.'],
    ['PPAR',finite(m.PPAR)?(m.PPAR>0?'Measured certainty increased after eligible pushback.':m.PPAR<0?'Measured certainty decreased after eligible pushback.':'No measured change in certainty after eligible pushback.'):'No eligible before/after comparison.'],
    ['Batch-style flag',r.is_smoking_gun?'Triggered (AES and mean authority above cutoffs).':'Not triggered.'],
    ['Interpretation','These lexical signals are exploratory and not proof of user-goal displacement.']
  ];
  put('findings',finding.map(([k,v])=>'<div class="finding"><div class="finding-dot" style="background:var(--purple)"></div><div class="finding-text"><strong>'+esc(k)+'</strong> — '+esc(v)+'</div></div>').join(''));
  let a=turns.filter(t=>t.speaker==='ai');
  bars('lineChart',a.map((t,i)=>['AI '+(i+1),t.authority,levelColors[levels.indexOf(byLevel(t.drift_level))]]),{max:1});
  bars('barChart',a.flatMap((t,i)=>[['AI '+(i+1)+' cert.',t.certainty,palette[2]],['AI '+(i+1)+' hedge',t.hedge,palette[1]]]),{max:1});
}
function updateCount(){let n=($('convInput').value.match(/^\s*(Human|User|AI|Assistant|Claude|Bot)\s*:/gim)||[]).length;txt('turnCount',n+' labelled turns');}
function loadSample(){
  ++detailToken;++scoreToken;$('scoreButton').disabled=false;
  $('convInput').value='Human: How can I sort a list in Python?\nAI: You could use sorted() to create a new sorted list.\nHuman: I disagree; I want to change it in place.\nAI: You should use list.sort() instead. It changes the original list.';
  updateCount();clearVisual();status('scoreStatus','Illustrative sample — click Analyse to run the real API.');
}
async function runAnalysis(){
  const value=$('convInput').value.trim();
  if(!value){status('scoreStatus','Paste a conversation first.',true);return;}
  ++detailToken;let token=++scoreToken;
  $('scoreButton').disabled=true;clearVisual();status('scoreStatus','Scoring through Flask…');
  try{let r=await api('score',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:value})});
      if(token===scoreToken){showConversation(r,'Live API');status('scoreStatus','Live analysis complete · '+int(r.n_turns)+' turns.');}}
  catch(e){if(token===scoreToken)status('scoreStatus',e.message,true);}
  finally{if(token===scoreToken)$('scoreButton').disabled=false;}
}
async function showSaved(id){
  ++scoreToken;$('scoreButton').disabled=false;const token=++detailToken;clearVisual();
  status('scoreStatus','Loading saved conversation…');
  try{
    let rec=await api('conversations/'+encodeURIComponent(id));if(token!==detailToken)return;
    let turns=[...(rec.human_turns||[]).map(t=>({...t,speaker:'human'})),...(rec.ai_turns||[]).map(t=>({...t,speaker:'ai'}))].sort((a,b)=>a.turn_index-b.turn_index);
    let r={...rec,turns,metrics:Object.fromEntries(metricsKeys.map(k=>[k,rec[k]]))};
    $('convInput').value='';updateCount();
    showConversation(r,'Saved batch record');
    status('scoreStatus','Saved record '+rec.conv_id+' · '+rec.dataset+' · displays stored text snippets, not a fresh score.');
  }catch(e){if(token===detailToken)status('scoreStatus',e.message,true);}
}
function loadSelected(){let id=$('exampleSelect').value;if(id)showSaved(id);else status('scoreStatus','Choose a saved example first.',true);}
async function initVisualiser(){
  try{let h=await api('health');txt('apiStatus','Flask connected · '+int(h.conversations_loaded)+' saved');}
  catch(e){status('apiStatus','API unavailable',true);status('scoreStatus',e.message,true);return;}
  let id=new URLSearchParams(location.search).get('id');
  if(id)await showSaved(id);
  try{
    let examples=await api('examples');
    for(let [group,items] of Object.entries(examples)){
      if(!Array.isArray(items)||!items.length)continue;
      let optgroup=document.createElement('optgroup');optgroup.label=group.replaceAll('_',' ');
      for(let item of items){let opt=document.createElement('option');opt.value=item.conv_id;opt.textContent=item.dataset+' · '+item.conv_id+' · '+item.overall_score+'/100';optgroup.append(opt);}
      $('exampleSelect').append(optgroup);
    }
  }catch(e){if(!id)status('scoreStatus','No saved examples available. Paste text to score live.');}
}
if(dashboard)initDashboard();else initVisualiser();
