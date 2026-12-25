"use strict";
const $=id=>document.getElementById(id);
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct=v=>(100*Number(v)).toFixed(1)+"%";
const num=v=>Number(v).toLocaleString(undefined,{maximumFractionDigits:2});
const band=v=>'<span class="pill '+esc(String(v).toLowerCase())+'">'+esc(v)+'</span>';
let report=null, schema=[], currentPage="overview", currentCase=null;
async function api(path,options={}){
  const r=await fetch(path,{...options,headers:{"Content-Type":"application/json",...(options.headers||{})}});
  if(!r.ok){let d;try{d=await r.json()}catch{d={detail:r.statusText}}throw Error(typeof d.detail==="string"?d.detail:JSON.stringify(d.detail));}
  return r.json();
}
function post(path,body){return api(path,{method:"POST",body:JSON.stringify(body)})}
function note(message,error=false){$("notice").hidden=!message;$("notice").textContent=message||"";$("notice").classList.toggle("error",error)}
function kpi(label,value,sub=""){return '<div class="kpi"><div class="muted">'+esc(label)+'</div><b>'+esc(value)+'</b><small>'+esc(sub)+'</small></div>'}
function line(label,value){return '<div class="metric-row"><span>'+esc(label)+'</span><b>'+esc(value)+'</b></div>'}
function table(headers,rows){return rows.length?'<div class="table-wrap"><table><thead><tr>'+headers.map(h=>'<th>'+esc(h)+'</th>').join("")+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join("")+'</tr>').join("")+'</tbody></table></div>':'<div class="empty">No records yet.</div>'}
function bars(label,value,max,colour,display){return '<div class="bar-line"><span>'+esc(label)+'</span><div class="track"><div class="fill" style="width:'+Math.max(0,Math.min(100,value/Math.max(max,1e-9)*100))+'%;background:'+colour+'"></div></div><span class="number">'+esc(display)+'</span></div>'}
const names={overview:"Risk overview",live:"Live fraud monitor",score:"Score a transaction",cases:"Case queue",batch:"Batch scoring & drift",model:"Model laboratory"};
async function navigate(page){
  if(currentPage==="live"&&page!=="live")stopLiveView();
  currentPage=page;document.querySelectorAll(".page").forEach(el=>el.classList.toggle("active",el.id===page));
  document.querySelectorAll(".nav").forEach(el=>el.classList.toggle("active",el.dataset.page===page));
  $("page-title").textContent=names[page];note("");
  try{if(page==="live")startLiveView();if(page==="overview")await overview();if(page==="cases")await loadCases();if(page==="model")await modelPage();}catch(e){note(e.message,true)}
}
document.querySelectorAll("[data-page]").forEach(b=>b.onclick=()=>navigate(b.dataset.page));
document.querySelectorAll("[data-go]").forEach(b=>b.onclick=()=>navigate(b.dataset.go));
$("refresh").onclick=()=>navigate(currentPage);
async function getReport(){return report||(report=await api("/api/report"))}
function caseRows(rows,short=false){
 return table(["Case","Recorded (local)","Risk","Probability","Status","Review"],rows.map(r=>[
   esc(r.id),esc(new Date(r.created_at).toLocaleString()),band(r.band),esc(pct(r.probability)),esc(r.status.replaceAll("_"," ")),
   '<button class="link case-open" data-id="'+esc(r.id)+'">Open →</button>'
 ]))
}
function bindCaseButtons(){document.querySelectorAll(".case-open").forEach(b=>b.onclick=async()=>{if(currentPage!=="cases")await navigate("cases");await openCase(b.dataset.id)})}
async function overview(){
 const data=await api("/api/cases?limit=6"),r=await getReport(),s=data.stats;
 $("ops-kpis").innerHTML=[kpi("Transactions scored",num(s.total),"All saved cases"),kpi("High priority",num(s.bands.HIGH),"Priority analyst review"),kpi("Review candidates",num(s.bands.HIGH+s.bands.MEDIUM),"All medium / high cases"),kpi("Open cases",num(s.statuses.OPEN||0),"Awaiting disposition")].join("");
 $("distribution").innerHTML=["HIGH","MEDIUM","LOW"].map((b,i)=>bars(b,s.bands[b],s.total||1,["#ff8585","#f9cb80","#65d9b2"][i],num(s.bands[b]))).join("");
 $("holdout-kpis").innerHTML=line("Average precision (PR-AUC)",r.holdout.pr_auc.toFixed(3))+line("Recall at review threshold",pct(r.holdout.recall))+line("Precision at review threshold",pct(r.holdout.precision))+line("Model test observations",num(r.splits[3].rows));
 $("recent").innerHTML=caseRows(data.cases);bindCaseButtons();
 drawHero();
}
function drawHero(){
 const c=$("heroCanvas");if(!c)return;const ctx=c.getContext("2d");ctx.clearRect(0,0,c.width,c.height);
 for(let i=0;i<5;i++){ctx.beginPath();ctx.strokeStyle="rgba(56,214,192,.15)";ctx.arc(180,90,20+i*22,0,Math.PI*2);ctx.stroke()}
 const nodes=[[50,27],[80,125],[115,55],[180,90],[235,37],[245,138],[320,80],[318,148],[176,16]];
 ctx.strokeStyle="#32616b";for(let i=0;i<nodes.length-1;i++){ctx.beginPath();ctx.moveTo(...nodes[i]);ctx.lineTo(...nodes[(i+2)%nodes.length]);ctx.stroke()}
 for(let i=0;i<nodes.length;i++){ctx.beginPath();ctx.fillStyle=i===3?"#38d6c0":"#5e94ac";ctx.arc(...nodes[i],i===3?11:4,0,Math.PI*2);ctx.fill()}
 ctx.font="bold 11px sans-serif";ctx.fillStyle="#bcd0dd";ctx.fillText("RISK SIGNALS",150,166);
}
async function initForm(){
 const res=await api("/api/schema");schema=res.fields;
 $("feature-fields").innerHTML=schema.map(f=>'<label>'+esc(f.label)+'<input required name="'+esc(f.name)+'" type="number" step="'+(f.integer?"1":"any")+'" min="'+f.min+'" max="'+f.max+'" value="'+f.default+'"></label>').join("");
}
$("reset-input").onclick=()=>{for(const f of schema)$("scoring-form").elements[f.name].value=f.default};
function renderScore(result){
 const factors=result.factors||[];
 return '<div class="score-big"><div><span class="muted">Estimated fraud probability</span><strong>'+pct(result.probability)+'</strong></div>'+band(result.band)+'</div><div class="summary">'+esc(result.ai_summary)+'</div><div class="metric-row"><span>Recommendation</span><b style="font-size:13px">'+esc(result.action)+'</b></div>'
 +(result.case_id?'<p class="muted">Saved case: '+esc(result.case_id)+'</p>':'')
 +'<h3 style="margin-top:18px">Local model sensitivities</h3><p class="muted">Probability change when this feature is replaced by a typical training value. Not causal attribution; effects are not additive.</p>'
 +(factors.length?factors.map(f=>'<div class="factor"><b>'+esc(f.label)+'</b><b class="'+(f.delta_pp>0?"high":"low")+'">'+(f.delta_pp>0?"+":"")+num(f.delta_pp)+' pp</b><small>Observed '+num(f.value)+' · comparison '+num(f.reference)+'</small></div>').join(""):'<div class="empty">No factors available for this result.</div>');
}
$("scoring-form").onsubmit=async e=>{
 e.preventDefault();const b=e.submitter;b.disabled=true;note("");
 try{const transaction=Object.fromEntries(schema.map(f=>[f.name,Number(e.target.elements[f.name].value)]));
 const result=await post("/api/predict",{transaction,save_case:$("save-case").checked});
 $("score-result").className="";$("score-result").innerHTML=renderScore(result);
 }catch(err){note(err.message,true)}finally{b.disabled=false}
};
async function loadCases(){
 const params=new URLSearchParams({limit:"200"});if($("band-filter").value)params.set("band",$("band-filter").value);if($("status-filter").value)params.set("status",$("status-filter").value);
 const d=await api("/api/cases?"+params);$("case-table").innerHTML=caseRows(d.cases);bindCaseButtons();
}
for(const id of ["band-filter","status-filter"])$(id).onchange=()=>loadCases().catch(e=>note(e.message,true));
async function openCase(id){
 try{const d=await api("/api/cases/"+encodeURIComponent(id));currentCase=id;
 let detail=$("case-detail");detail.hidden=false;detail.innerHTML='<div class="panel-title"><h3>Case '+esc(id)+'</h3><span class="muted">'+esc(d.status)+'</span></div><div class="two"><div>'+renderScore(d.result)+'</div><div><h3>Observed transaction</h3>'+Object.entries(d.features).map(([k,v])=>line(schema.find(f=>f.name===k)?.label||k,num(v))).join("")+'</div></div><h3>Analyst disposition</h3><div class="case-controls"><select id="review-status"><option>OPEN</option><option>CONFIRMED_FRAUD</option><option>FALSE_POSITIVE</option><option>INCONCLUSIVE</option></select><button class="primary" id="review-save">Save decision</button></div><h3 style="margin-top:18px">Audit history</h3>'+table(["When","From","To"],d.events.map(x=>[esc(new Date(x.created_at).toLocaleString()),esc(x.old_status||"—"),esc(x.new_status)]));
 $("review-status").value=d.status;$("review-save").onclick=async()=>{try{await post("/api/cases/"+encodeURIComponent(id)+"/review",{status:$("review-status").value});await loadCases();await openCase(id);note("Analyst decision saved.")}catch(e){note(e.message,true)}};
 detail.scrollIntoView({behavior:"smooth",block:"start"});
 }catch(e){note(e.message,true)}
}
async function runBatch(csv,b){
 b.disabled=true;note("");$("batch-state").textContent="Scoring transactions…";
 try{const result=await post("/api/batch",{csv,save_cases:$("batch-save").checked});$("batch-state").textContent=result.rows.length+" transactions scored.";
 $("batch-results").hidden=false;$("batch-table").innerHTML=table(["Row","Probability","Risk","Recommended action"],result.rows.map(x=>[esc(x.row_number),esc(pct(x.probability)),band(x.band),esc(x.action)]));
 $("drift-panel").hidden=false;$("drift-results").innerHTML=result.drift.length?table(["Feature","PSI"],result.drift.map(x=>[esc(x.label),esc(x.psi.toFixed(4))])):'<p class="empty">At least 100 rows are needed to calculate the demo drift report.</p>';
 }catch(e){$("batch-state").textContent="";note(e.message,true)}finally{b.disabled=false}
}
$("batch-run").onclick=async()=>{const file=$("csv-file").files[0];if(!file){note("Select a CSV file first.",true);return}if(file.size>2_000_000){note("CSV exceeds 2 MB.",true);return}try{await runBatch(await file.text(),$("batch-run"))}catch(e){note(e.message,true)}};
$("batch-example").onclick=async()=>{try{const response=await fetch("/api/sample");if(!response.ok)throw Error("Demo sample unavailable");await runBatch(await response.text(),$("batch-example"))}catch(e){note(e.message,true)}};
function chart(id,points,xlabel,ylabel,diagonal=false){
 const canvas=$(id),width=Math.max(290,canvas.clientWidth||360),height=240,dpr=window.devicePixelRatio||1;
 canvas.width=width*dpr;canvas.height=height*dpr;const ctx=canvas.getContext("2d");ctx.scale(dpr,dpr);
 const l=60,r=12,t=13,b=44,w=width-l-r,h=height-t-b;ctx.clearRect(0,0,width,height);ctx.font="11px sans-serif";ctx.fillStyle="#9eb0c5";ctx.strokeStyle="#2c4054";ctx.lineWidth=1;
 for(let i=0;i<=4;i++){let v=i/4;let x=l+v*w,y=t+(1-v)*h;ctx.beginPath();ctx.moveTo(l,y);ctx.lineTo(width-r,y);ctx.stroke();ctx.fillText(v.toFixed(2),25,y+4);ctx.fillText(v.toFixed(2),x-10,t+h+17)}
 ctx.fillText(xlabel,l+w/2-ctx.measureText(xlabel).width/2,height-5);ctx.save();ctx.translate(10,t+h/2);ctx.rotate(-Math.PI/2);ctx.fillText(ylabel,-ctx.measureText(ylabel).width/2,0);ctx.restore();
 if(diagonal){ctx.setLineDash([4,4]);ctx.strokeStyle="#8293a7";ctx.beginPath();ctx.moveTo(l,t+h);ctx.lineTo(l+w,t);ctx.stroke();ctx.setLineDash([])}
 ctx.beginPath();ctx.strokeStyle="#38d6c0";ctx.lineWidth=2.5;points.forEach(([x,y],i)=>{const px=l+x*w,py=t+(1-y)*h;i?ctx.lineTo(px,py):ctx.moveTo(px,py)});ctx.stroke();
}
async function modelPage(){
 const r=await getReport(),m=r.holdout,p=r.policy;
 $("ml-kpis").innerHTML=[kpi("PR-AUC / AP",m.pr_auc.toFixed(3),"Rare-event performance"),kpi("ROC-AUC",m.roc_auc.toFixed(3),"Discrimination"),kpi("Recall",pct(m.recall),"Fraud flagged for review"),kpi("Precision",pct(m.precision),"Flagged cases actually fraud"),kpi("F1 score",m.f1.toFixed(3),"Precision–recall balance"),kpi("Accuracy",pct(m.accuracy),"Correct labels at review threshold")].join("");
 chart("pr",r.curves.pr,"Recall","Precision");chart("roc",r.curves.roc,"False-positive rate","True-positive rate",true);
 chart("calibration",r.calibration.map(x=>[x.predicted,x.observed]),"Mean predicted risk","Observed rate",true);
 $("matrix").innerHTML='<div class="matrix"><div></div><b>Predicted clean</b><b>Review</b><b>Actual clean</b><div class="cell"><b>'+num(m.tn)+'</b><small>True negative</small></div><div class="cell err"><b>'+num(m.fp)+'</b><small>False positive</small></div><b>Actual fraud</b><div class="cell err"><b>'+num(m.fn)+'</b><small>False negative</small></div><div class="cell"><b>'+num(m.tp)+'</b><small>True positive</small></div></div>';
 $("policy").innerHTML=line("Review threshold",pct(p.review_threshold))+line("Priority threshold",pct(p.priority_threshold))+line("Policy-validation review rate",pct(p.validation_review_rate))+line("Validation review-capacity limit",pct(p.max_validation_review_rate))+line("Holdout review rate",pct(p.test_review_rate))+line("Illustrative holdout cost",num(p.test_cost))+line("No-review baseline cost",num(p.test_no_review_cost));
 $("compare").innerHTML=table(["Model","PR-AUC/AP","ROC-AUC","Accuracy","Recall","Precision","F1","Brier"],r.models.map(x=>[esc(x.model),esc(x.pr_auc.toFixed(3)),esc(x.roc_auc.toFixed(3)),esc(pct(x.accuracy)),esc(pct(x.recall)),esc(pct(x.precision)),esc(x.f1.toFixed(3)),esc(x.brier.toFixed(3))]));
 const max=Math.max(...r.importance.map(x=>Math.abs(x.ap_drop)),.001);
 $("importance").innerHTML=r.importance.map(x=>bars(schema.find(f=>f.name===x.feature)?.label||x.feature,Math.abs(x.ap_drop),max,x.ap_drop>=0?"#38d6c0":"#ff8585",x.ap_drop.toFixed(3))).join("");
 $("splits").innerHTML=table(["Partition","Transactions","Fraud labels","Start","End"],r.splits.map(x=>[esc(x.name),esc(num(x.rows)),esc(num(x.fraud)),esc(x.start),esc(x.end)]));
}
// The feed uses bounded, incremental polling, not a busy loop or an open-ended
// browser socket. The API independently scores and commits events at arrival.
let liveEpoch=0, liveActive=false, liveCursor=null, liveRows=[], livePollTimer=null;
let demoEpoch=0, demoTimer=null, demoRunning=false, demoInFlight=false;
function liveConnection(text,connected=false){
 $("live-connection").classList.toggle("connected",connected);
 $("live-connection").lastElementChild.textContent=text;
}
function startLiveView(){
 if(liveActive)return;
 liveActive=true;liveCursor=null;liveRows=[];
 $("live-start").disabled=true;liveConnection("Connecting…");
 pollLive(++liveEpoch);
}
function stopLiveView(){
 liveActive=false;liveEpoch++;clearTimeout(livePollTimer);stopDemo();
}
function renderLive(stats,changed){
 $("live-kpis").innerHTML=[kpi("Events scored",num(stats.total),"All live workspace events"),kpi("Review alerts",num(stats.high+stats.medium),num(stats.high)+" high priority"),kpi("Events / last min",num(stats.last_minute),"Rolling arrival count"),kpi("Avg. scoring latency",num(stats.avg_latency_ms)+" ms","Model evaluation, not network time")].join("");
 $("live-distribution").className="";
 $("live-distribution").innerHTML=[['HIGH',stats.high,'#ff8585'],['MEDIUM',stats.medium,'#f9cb80'],['LOW',stats.low,'#65d9b2']].map(([b,n,c])=>bars(b,n,stats.total||1,c,num(n))).join("");
 if(!changed)return;
 $("live-table").className="";
 $("live-table").innerHTML=table(["Received (UTC)","Event ID","Source","Amount","Fraud risk","Band","Score time","Investigation"],liveRows.map(x=>[esc(x.received_at.replace('T',' ').slice(0,19)),esc(x.event_id.slice(0,8)),esc(x.source==="synthetic"?"Synthetic demo":"API ingestion"),esc(num(x.amount)),esc(pct(x.probability)),band(x.band),esc(num(x.latency_ms)+" ms"),x.case_id?'<button class="link case-open" data-id="'+esc(x.case_id)+'">Review →</button>':'<span class="muted">Monitor</span>']));
 const alerts=liveRows.filter(x=>x.case_id).slice(0,5);
 $("live-alerts").className="";
 $("live-alerts").innerHTML=alerts.length?alerts.map(x=>'<div class="live-alert"><div>'+band(x.band)+' <b>'+esc(pct(x.probability))+'</b><small>'+esc(x.source==="synthetic"?"Synthetic demo":"API ingestion")+' · '+esc(x.event_id.slice(0,8))+'</small></div><button class="link case-open" data-id="'+esc(x.case_id)+'">Open →</button></div>').join(""):'<div class="empty">No review alerts in the recent feed.</div>';
 bindCaseButtons();
}
async function pollLive(epoch){
 let delay=1000;
 try{
  const query=liveCursor===null?"?limit=50":"?limit=100&after="+liveCursor;
  const response=await api("/api/live/events"+query);
  if(!liveActive||epoch!==liveEpoch)return;
  const changed=liveCursor===null||response.reset||response.events.length>0;
  if(response.reset)liveRows=[];
  const seen=new Set(liveRows.map(x=>x.seq));
  liveRows=[...response.events.filter(x=>!seen.has(x.seq)).reverse(),...liveRows].slice(0,50);
  liveCursor=response.cursor;
  renderLive(response.stats,changed);liveConnection("Feed online",true);
  $("live-updated").textContent="Updated "+new Date().toLocaleTimeString();
  $("live-start").disabled=demoRunning||demoInFlight;
  if(response.has_more)delay=150;
 }catch(e){
  if(!liveActive||epoch!==liveEpoch)return;
  liveConnection("Feed reconnecting");$("live-updated").textContent=e.message;delay=3000;
 }finally{if(liveActive&&epoch===liveEpoch)livePollTimer=setTimeout(()=>pollLive(epoch),delay)}
}
function stopDemo(){
 demoRunning=false;demoEpoch++;clearTimeout(demoTimer);
 $("live-start").disabled=!liveActive||demoInFlight;$("live-stop").disabled=true;
 $("live-demo-status").textContent="Demo stopped. Incoming API events will still appear here.";
}
async function nextDemo(epoch){
 if(!demoRunning||epoch!==demoEpoch||!liveActive||demoInFlight)return;
 demoInFlight=true;
 try{
  await post("/api/live/demo",{scenario:$("live-scenario").value});
  if(demoRunning&&epoch===demoEpoch)$("live-demo-status").textContent="Synthetic traffic running. Review candidates are saved automatically.";
 }catch(e){
  if(epoch===demoEpoch){stopDemo();$("live-demo-status").textContent="Demo paused: "+e.message;}
 }finally{
  demoInFlight=false;
  if(demoRunning&&epoch===demoEpoch)demoTimer=setTimeout(()=>nextDemo(epoch),Number($("live-speed").value));
  else if(liveActive)$("live-start").disabled=false;
 }
}
$("live-start").onclick=()=>{
 if(!liveActive||demoRunning||demoInFlight)return;
 demoRunning=true;$("live-start").disabled=true;$("live-stop").disabled=false;
 $("live-demo-status").textContent="Starting synthetic traffic…";nextDemo(++demoEpoch);
};
$("live-stop").onclick=stopDemo;
// Close the generator when the browser tab goes away. No server-side perpetual task.
window.addEventListener("pagehide",()=>{if(liveActive)stopLiveView()});
window.addEventListener("resize",()=>{if(currentPage==="model"&&report)modelPage()});
(async()=>{try{await initForm();await navigate("overview")}catch(e){note(e.message,true)}})();
