'use strict';
const $ = id => document.getElementById(id);
const palettes = {
 studio:['#008270','#bf5d42','#505999','#ad8700','#406d94','#743e7d','#496131','#9b4c63','#3f817d','#6d6859','#946e22','#875153'],
 contrast:['#1f77b4','#e6550d','#2ca02c','#d62728','#9467bd','#8c564b','#d65a9b','#5f6368','#a4a518','#17a3b8','#514db1','#b35900','#6b912c','#bd3f74','#307974','#8a7e28','#604a92','#547bad','#933a12','#496225'],
 okabe:['#0072b2','#e69f00','#009e73','#cc79a7','#d55e00','#56b4e9','#f0e442','#222222'],
 viridis:['#440154','#31688e','#35b779','#b8de29','#482878','#21918c','#6ece58','#3e4989','#26828e','#1f9e89','#fde725','#355f8d'],
 plasma:['#0d0887','#9c179e','#ed7953','#fbd524','#5302a3','#cc4778','#fdb32f','#7e03a8','#db5c68','#f89540','#f0f921','#b12a90'],
 turbo:['#30123b','#3f9bfd','#77fe69','#fac626','#c92903','#4962dc','#18d5cc','#b6f536','#f36b19','#7a0403','#4657c9','#c8ef34']
};
const labels = {method:'2D map method',umap_neighbors:'Neighbors',umap_min_dist:'Minimum distance',umap_metric:'Metric',n_msts:'Spanning trees',gravity_strength:'Gravity strength',mean_shift_iterations:'Mean-shift iterations',
 n_epochs:'Optimisation epochs',num_tries:'Num tries',tuning_scope:'Tuning scope',n_components:'IMSTE output dimensions',mst_neighbors:'MST neighbors',reference_components:'SVD components per block',reference_kind:'Text baseline',alpha:'Question weight (α)',
 algorithm:'Method',n_clusters:'Number of clusters',n_clusters_increment:'Cluster increment',mst_min_size:'Minimum cluster size',min_cluster_size:'Min cluster size',min_samples:'Min samples',cluster_selection_method:'Selection method',workers:'Workers',
 question_cap:'Question cap',packets:'Comparison packets',questions_per_packet:'Questions per packet',
 scoring_mode:'Document scoring',scoring_top_k:'Shortlist size per question',scoring_semantic_weight:'Semantic share of ranking',
 merge_threshold:'Merge cosine threshold'};
let config, credentials, key, state, viewNumber=null, compareNumber=null, readerDocument=null, hoverToken=0, timer=null, editId=null;
let preferredPreset=false, selectedDataset=null, editorVersion=0;
let readerScores=[], readerPoint=null, readerPinned=false, pointClickVersion=0;
const clusterByRound=new Map();
const el = (tag, text, icon) => { const n=document.createElement(tag); if(text!==undefined)n.textContent=text; if(icon)n.dataset.icon=icon; return n; };
const safe = s => String(s ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function get(path, data) {
  const opt = data===undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(data)};
  const r=await fetch(path,opt), body=await r.json();
  if(!r.ok)throw Error(body.error ?? r.statusText);
  return body;
}
const api = (path, workspace=key) => `/api/workspaces/${workspace}${path?'/'+path:''}`;

// Selection intent and workspace identity are separate: a pending open can
// be superseded, and reopening the same ID still creates a new UI session.
let selectionIntent=0, workspaceSession=0, refreshRequest=0;
const isCurrentWorkspace=session=>session===workspaceSession;
function activateWorkspace(next){
  clearTimeout(timer);
  if($('job-details').open)$('job-details').close();
  workspaceSession++;
  key=next.id;state=next;
}
async function workspaceResult(path,data,session=workspaceSession){
  try{
    const result=await get(api(path),data);
    return isCurrentWorkspace(session)?result:undefined;
  }catch(error){
    if(isCurrentWorkspace(session))throw error;
  }
}
function notify(text,error=false,{setupProgress=false}={}){
  const notice=$('notice');
  notice.textContent=text;
  notice.hidden=!text;
  notice.classList.toggle('error',error);
  notice.classList.toggle('setup-progress',setupProgress);
}
function action(id,fn){$(id).addEventListener('click',()=>Promise.resolve().then(fn).catch(e=>notify(e.message,true)));}
function field(section,k,value){
  const node=el('label',labels[k]??k);
  const choices={reference_kind:[['hybrid','TF-IDF + model embeddings'],['lexical_only','TF-IDF only']],scoring_mode:[['exhaustive','Exhaustive'],['lexical','Lexical shortlist'],['hybrid','Hybrid shortlist']],tuning_scope:[['all','Tune all layout parameters'],['internal','Keep manual settings fixed']],method:[['imste','IMSTE'],['umap','UMAP']],umap_metric:[['euclidean','Euclidean'],['cosine','Cosine'],['manhattan','Manhattan']],cluster_selection_method:[['eom','eom'],['leaf','leaf']],algorithm:[['hdbscan','HDBSCAN'],['mst','MST cut'],['density_tree','Density tree'],['density_tree_hierarchical','Density tree (hierarchical)'],['density_tree_hierarchical_local','Density tree (hierarchical, local density)']]};
  const input=choices[k]?el('select'):el('input');
  input.id=`${section}-${k}`;
  if(k==='reference_components')input.setAttribute('aria-describedby','reference-components-help');
  if(choices[k]) for(const [value,name] of choices[k])input.add(new Option(name,value));
  else{input.type='number';input.step=Number.isInteger(value)&&!['gravity_strength','merge_threshold'].includes(k)?'1':'.01';}
  if(['n_clusters','mst_min_size'].includes(k)){input.min=1;input.max=25000;input.required=true;}
  if(k==='n_clusters_increment'){input.min=0;input.max=25000;input.required=true;input.setAttribute('aria-describedby','cluster-increment-help');}
  if(k==='alpha'){input.min=0;input.max=1;input.step=.01;input.required=true;input.setAttribute('aria-describedby','alpha-help');}
  if(k==='n_epochs'){input.min=1;input.step=1;input.required=true;}
  if(k==='scoring_top_k'){input.min=1;input.step=1;input.required=true;}
  if(k==='scoring_semantic_weight'){input.min=0;input.max=1;input.step=.01;input.required=true;}
  if(k==='scoring_mode')input.setAttribute('aria-describedby','scoring-help');
  if(k==='reference_kind')input.setAttribute('aria-describedby','reference-components-help');
  if(k==='num_tries'){input.min=1;input.max=100;input.required=true;}
  if(k==='umap_neighbors'){input.min=2;input.max=300;input.required=true;}
  if(k==='umap_min_dist'){input.min=0;input.max=1;input.step=.01;input.required=true;}
  input.value=value;node.append(input);return node;
}
function applyDocumentLimit(){
  const mode=$('document-limit-mode').value;
  $('document-limit-value').hidden=mode==='none';
  for(const name of ['max_documents','per_class']){
    const input=$(name);input.disabled=input.hidden=name!==mode;
  }
}
function syncDisplayMethod(){
  const method=$('display-method');
  if(!method){$('umap-help').hidden=true;return;} // The static page can refresh before the server.
  const umap=method.value==='umap';
  for(const key of Object.keys(config.defaults.display)){
    if(key==='method')continue;
    const input=$(`display-${key}`);
    if(!input)continue;
    const visible=key.startsWith('umap_')===umap;
    input.parentElement.hidden=!visible;
  }
  $('imste-help').hidden=umap;
  $('umap-help').hidden=!umap;
}
function syncClusterMethod(){
  const method=$('cluster-algorithm').value, tree=method!=='hdbscan';
  const locked=Boolean(state?.review&&state.round_batch?.cluster_schedule);
  $('cluster-algorithm').disabled=locked;
  for(const [k,show] of [['n_clusters',tree],['mst_min_size',tree],['n_clusters_increment',tree],['min_cluster_size',!tree],['min_samples',!tree],['cluster_selection_method',!tree]]){
    const input=$(`cluster-${k}`);
    if(!input)continue; // Static assets can update before the worker restarts.
    input.parentElement.hidden=!show;
    input.disabled=locked||!show;
  }
  $('cluster-increment-help').hidden=!tree||!$('cluster-n_clusters_increment');
  $('mst-help').hidden=method!=='mst';
  $('density-tree-help').hidden=method!=='density_tree';
  if($('hierarchical-density-help'))$('hierarchical-density-help').hidden=method!=='density_tree_hierarchical';
  if($('local-hierarchical-density-help'))$('local-hierarchical-density-help').hidden=method!=='density_tree_hierarchical_local';
}
function syncScoringMode(){
  const selector=$('discovery-scoring_mode');
  if(!selector)return;
  const lexicalOnly=$('analysis-reference_kind')?.value==='lexical_only';
  const hybrid=Array.from(selector.options).find(option=>option.value==='hybrid');
  if(hybrid)hybrid.disabled=lexicalOnly;
  if(lexicalOnly&&selector.value==='hybrid')selector.value='lexical';
  const mode=selector.value;
  for(const [key,visible] of [['scoring_top_k',mode!=='exhaustive'],['scoring_semantic_weight',mode==='hybrid']]){
    const input=$(`discovery-${key}`);
    input.parentElement.hidden=!visible;input.disabled=!visible;
  }
}
function copyForm(section, values){
  for(const [k,v] of Object.entries(values)){
    const input=section==='filters'||['allow_hosted','review_questions','title_representatives'].includes(k)?$(k):$(`${section}-${k}`);
    if(!input)continue;
    if(typeof v==='boolean')input.checked=v; else input.value=k==='reference_kind'&&v==='lexical'?'hybrid':v;
  }
  if(section==='discovery')syncScoringMode();
  if(section==='cluster')syncClusterMethod();
  if(section==='display')syncDisplayMethod();
  if(section==='filters'){
    // Older snapshots can contain both; keep their saved result, but prefer the total cap for future edits.
    $('document-limit-mode').value=values.max_documents?'max_documents':values.per_class?'per_class':'none';
    applyDocumentLimit();
  }
}
function readForm(section) {
  return Object.fromEntries(Object.entries(config.defaults[section]).map(([k,v])=>{
    if(section==='filters'&&k==='mode')return [k,state?.filters?.mode??v]; // Running pre-update server.
    const input=section==='filters'||['allow_hosted','review_questions','title_representatives'].includes(k)?$(k):$(`${section}-${k}`);
    if(section==='discovery'&&k==='profile')return [k,currentProvider()];
    if(section==='discovery'&&k==='tier')return [k,$('tier').value];
    if(section==='discovery'&&input.disabled)return [k,v];
    if(section==='cluster'&&input.disabled)return [k,v];
    if(section==='display'&&input.parentElement.hidden&&!input.checkValidity())return [k,v];
    if(section==='filters'&&['max_documents','per_class'].includes(k)&&input.disabled)return [k,0];
    return [k,typeof v==='boolean'?input.checked:typeof v==='number'?Number(input.value||0):input.value];
  }));
}
function payload(){return Object.fromEntries(Object.keys(config.defaults).map(s=>[s,readForm(s)]));}
function currentProvider(){
  return $('run-location').value==='local'?'ollama':$('online-provider').value;
}
function credentialProvider(){
  return currentProvider()==='openai'?$('credential-provider').value:currentProvider();
}
function modelSelection(){
  return {profile:currentProvider(),tier:$('tier').value};
}
function syncModel({credentialsChanged=false}={}){
  const {profile,tier}=modelSelection(), online=profile!=='ollama', m=config.presets[profile][tier];
  for(const id of ['online-provider-row','api-credentials','hosted-permission'])$(id).hidden=!online;
  $('allow_hosted').disabled=!online;
  $('online-consent-text').textContent=profile==='openai'
    ? 'Allow text to go to OpenAI for writing and embeddings, and OpenRouter for Jev decisions'
    : 'Allow text to go to OpenRouter for writing, embeddings and Jev decisions';
  $('credential-provider-row').hidden=profile!=='openai';
  if(!online)$('allow_hosted').checked=false;
  $('model-note').replaceChildren(...[['Questions',m.question],['Decisions',m.decision],['Embeddings',m.embedding]]
    .flatMap(([role,model])=>[el('dt',role+':'),el('dd',model)]));
  $('preset-help').textContent=online
    ? (tier==='fast'?'Faster question generation. Jev scores every answer.':'A stronger question generator. Jev still scores every answer.')
    : (tier==='fast'?'Smaller local models for quick iterations.':'Larger local models. Uses more memory and takes longer.');
  $('active-model-note').textContent=`${online?(profile==='openai'?'OpenAI':'OpenRouter'):'Ollama'} · ${tier==='fast'?'Fast':'Accurate'} · ${m.decision}`;
  if(credentialsChanged){$('credential-provider').value='openrouter';renderCredentials();}
}
function setModelPreset(provider,tier,{preserveConsent=false}={}){
  const before=currentProvider();
  $('run-location').value=provider==='ollama'?'local':'online';
  if(provider!=='ollama')$('online-provider').value=provider;
  $('tier').value=tier;
  if(!preserveConsent||before!==provider)$('allow_hosted').checked=false;
  syncModel({credentialsChanged:true});
}
function changeModel(resetConsent){
  const {profile,tier}=modelSelection();
  preferredPreset=true;
  localStorage.setItem('sfd-model-preset',JSON.stringify({profile,tier}));
  $('discovery-workers').value=config.workers[profile][tier];
  if(resetConsent)$('allow_hosted').checked=false;
  syncModel({credentialsChanged:resetConsent});
}
function showSetup(){
  $('studio').hidden=true;
  $('setup').hidden=false;$('open-setup').hidden=true;$('top-summary').hidden=true;
  document.body.classList.remove('has-workspace');
  window.scrollTo(0,0);$('setup').focus({preventScroll:true});
}
function showWorkspace(){
  $('setup').hidden=true;$('studio').hidden=false;$('open-setup').hidden=false;$('top-summary').hidden=false;
  document.body.classList.add('has-workspace');
  window.scrollTo(0,0);
}
const NEW_RUN='new-run';
const runTimestamp=new Intl.DateTimeFormat(undefined,{
  year:'numeric',month:'short',day:'numeric',hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'
});
function runLabel(run){
  return `${runTimestamp.format(new Date(run.created*1000))} · ${run.name} · ${run.count.toLocaleString()}`;
}
let runListRequest=0;
async function loadWorkspaces(){
  const request=++runListRequest;
  const dataset=selectedDataset?.workspace??state;
  const selector=$('workspace'), note=$('resume-note');
  selector.disabled=true;
  selector.replaceChildren(new Option(dataset?'Loading runs…':'2. New or Previous',''));
  note.hidden=!dataset;
  $('setup-dataset-name').textContent=dataset?.name??'';
  $('setup-dataset-count').textContent=dataset?.count.toLocaleString()??'';
  const classes=dataset?.class_count??0;
  $('setup-dataset-classes-label').hidden=$('setup-dataset-classes').hidden=classes===0;
  $('setup-dataset-classes').textContent=classes?classes.toLocaleString():'';
  if(!dataset)return;
  let items;
  try{items=await get(api('related-runs',dataset.id));}
  catch(error){
    if(request!==runListRequest)return;
    selector.options[0].text='Could not load runs';
    throw error;
  }
  if(request!==runListRequest)return;
  selector.replaceChildren(new Option('2. New or Previous',''),new Option('New run…',NEW_RUN));
  for(const run of items){
    if(selectedDataset&&!selectedDataset.reused&&run.id===dataset.id)continue;
    selector.add(new Option(runLabel(run),run.id));
  }
  selector.disabled=false;
}
function initControls(s){
  const saved=s.options?.discovery??config.defaults.discovery;
  const chosen=preferredPreset?modelSelection():{profile:saved.profile,tier:saved.tier??'fast'};
  const consent=preferredPreset&&$('allow_hosted').checked;
  for(const [section,defaults] of Object.entries(config.defaults)){
    const values=section==='filters'?s.filters:(s.options??{})[section];
    copyForm(section,{...defaults,...values});
  }
  setModelPreset(chosen.profile,chosen.tier);
  $('allow_hosted').checked=consent&&chosen.profile!=='ollama';
  if(chosen.profile!==saved.profile||chosen.tier!==(saved.tier??'fast'))
    $('discovery-workers').value=config.workers[chosen.profile][chosen.tier];
}
async function selectWorkspace(id, initial=null, intent=++selectionIntent){
  if(!id)return false;
  let next;
  try{next=initial??await get(api('',id));}
  catch(error){if(intent===selectionIntent)throw error;return false;}
  if(intent!==selectionIntent)return false;
  selectedDataset=null;
  activateWorkspace(next);
  const session=workspaceSession;
  resetWorkspaceViews();
  showWorkspace();
  $('dataset').textContent=`${state.name} · ${state.count} documents`;
  $('preview-result').replaceChildren();$('questions').replaceChildren();
  renderLengthHistogram([]);
  $('bank-card').open=!state.frames.length||Boolean(state.review);
  if(state.summary)renderPreview(state.summary);
  initControls(state);await loadWorkspaces();
  if(!isCurrentWorkspace(session)||intent!==selectionIntent)return false;
  notify(state.warnings.length?state.warnings.join(' · '):state.job.phase?'':'Workspace ready.');
  await refresh(true);
  return isCurrentWorkspace(session)&&intent===selectionIntent;
}
function renderPreview(p){
  const dst=$('preview-result');
  const showCounts=dst.querySelector('.class-counts')?.open??true;
  dst.replaceChildren(el('p',`${p.included} of ${p.total} included. ${Object.entries(p.exclude_counts).map(([k,v])=>`${v} excluded by ${k}`).join('; ')}`));
  if(p.notice)dst.append(el('p',p.notice));
  if(p.unusual_count)dst.append(el('p',`${p.unusual_count} flagged as unusual. ${$('outliers_on').checked?'Exclusion is enabled.':'Preview only.'}`));
  const list = (title,items) => {if(!items.length)return;
    const d=el('details'),u=el('ul');d.append(el('summary',title,'exclamation-circle'),u);for(const item of items)u.append(el('li',item));dst.append(d);};
  if(p.classes.length){
    const counts=el('details');counts.className='class-counts';counts.open=showCounts;
    const rows=el('ul');rows.className='class-count-list';
    for(const c of p.classes){
      const row=el('li'),head=el('div');head.className='class-count-head';
      const label=el('span',c.label);label.title=c.label;
      const count=el('strong',`${c.included} / ${c.original}`);
      head.append(label,count);
      const track=el('div');track.className='class-count-track';track.setAttribute('aria-hidden','true');
      const fill=el('div');fill.style.width=`${c.original?100*c.included/c.original:0}%`;
      track.append(fill);row.append(head,track);rows.append(row);
    }
    counts.append(el('summary','Class counts','bar-chart'),el('p','Included / total documents'),rows);
    dst.append(counts);
  }
  list('Unusual examples',p.unusual.map(c=>`${c.id} · distance ${c.distance.toFixed(2)}`));
  renderLengthHistogram(p.lengths);
}
function renderLengthHistogram(lengths){
  const bins=Array(16).fill(0);
  const max=lengths.reduce((peak,n)=>Math.max(peak,n),0);
  const width=Math.max(1,Math.ceil((max+1)/bins.length));
  for(const n of lengths)bins[Math.floor(n/width)]++;
  const peak=Math.max(...bins);
  $('length-chart').hidden=!lengths.length;
  $('histogram-peak').textContent=peak.toLocaleString();
  $('histogram-mid').textContent=(width*bins.length/2).toLocaleString();
  $('histogram-max').textContent=(width*bins.length).toLocaleString();
  $('histogram').replaceChildren(...bins.map((n,i)=>{
    const bar=el('span');bar.style.height=`${peak?n/peak*100:0}%`;
    bar.title=`${(i*width).toLocaleString()}–${((i+1)*width-1).toLocaleString()} words: ${n.toLocaleString()} ${n===1?'document':'documents'}`;
    return bar;
  }));
}

function paintProgress(bar,job){
  const measured=job.total>0&&job.done!=null;
  const percent=measured?Math.min(100,Math.max(0,Math.round(100*job.done/job.total))):0;
  bar.classList.toggle('indeterminate',!measured);
  bar.firstElementChild.style.width=measured?`${percent}%`:'';
  if(measured)bar.setAttribute('aria-valuenow',percent);
  else bar.removeAttribute('aria-valuenow');
}
function elapsedLabel(seconds){
  const t=Math.max(0,Math.floor(seconds));
  const h=Math.floor(t/3600), m=Math.floor(t/60)%60;
  return [h?`${h}h`:'',h||m?`${m}m`:'',`${t%60}s`].filter(Boolean).join(' ');
}
let phaseTiming;
function phaseEta(job){
  if(job.status!=='running'||!(job.total>0)||!(job.done<job.total)||job.done==null)return null;
  if(job.eta>0)return job.eta;
  // Estimate only a measured phase, not later requests or steps with unknown cost.
  const id=JSON.stringify([key,job.started,job.action,job.phase,job.total]);
  if(phaseTiming?.id!==id||job.done<phaseTiming.done)
    phaseTiming={id,firstDone:job.done,firstElapsed:job.elapsed??0,done:job.done,eta:null};
  if(job.done>phaseTiming.done){
    const seconds=(job.elapsed??0)-phaseTiming.firstElapsed;
    const done=job.done-phaseTiming.firstDone;
    phaseTiming.eta=done>=2&&seconds>0?seconds*(job.total-job.done)/done:null;
    phaseTiming.done=job.done;
  }
  return phaseTiming.eta;
}
function renderProgressTimes(prefix,job,visible){
  $(`${prefix}-times`).hidden=!visible;
  if(!visible)return;
  $(`${prefix}-elapsed`).textContent=`${elapsedLabel(job.elapsed??0)} elapsed`;
  const remaining=phaseEta(job);
  $(`${prefix}-eta`).textContent=remaining>0?`Step ETA ~${elapsedLabel(Math.ceil(remaining))}`:'ETA not yet available';
}
const jobStageDescriptions={
  baseline:['Baseline','Filter the dataset and build its starting representation before using semantic questions.'],
  prepare:['Prepare analysis','Build or reuse the analysis embedding and groups used for question discovery.'],
  questions:['Discover questions','Propose questions from comparisons, check them on separate examples, and prepare the question bank.'],
  score:['Score documents','Apply the selected questions to the included documents. Reuse saved answers when available.'],
  cluster:['Update clusters','Place documents in the analysis space and group nearby documents.'],
  map:['Draw the map','Build the 2D display without changing the analysis clusters.'],
  save:['Save results','Save the current map and question bank, and evaluate held-out labels when available.'],
  titles:['Name clusters','Summarize each cluster and propose a distinct title from its questions and example documents.']
};
const jobActions={
  'dataset-preview':'Preview dataset',baseline:'Build baseline',display:'Redraw map',cluster:'Cluster documents',
  features:'Discover features',round:'Finish round',advance:'Discovery run',titles:'Name clusters',
  'class-questions':'Generate class questions'
};
let jobDetails=null;
function jobStepPlan(job){
  if(job.phase_plan?.length)return job.phase_plan;
  // Reflection for saved jobs and servers started before phase plans were recorded.
  const fixed={'dataset-preview':['baseline','map'],baseline:['baseline'],display:['map','save'],cluster:['cluster'],
    titles:['titles'],'class-questions':['prepare','questions']};
  if(fixed[job.action])return fixed[job.action];
  const discovery=['prepare','questions','score','cluster','map','save','titles'];
  if(['advance','features','round'].includes(job.action)){
    if(!job.phase_count)return discovery;
    const plan=job.phase_count===8||job.phase_key==='baseline'?['baseline',...discovery]:discovery;
    if(plan[job.phase_index-1]===job.phase_key)return plan.slice(0,job.phase_count);
  }
  return Array.from({length:job.phase_count??0},(_,i)=>i+1===job.phase_index?job.phase_key:null);
}
function remainingTime(seconds){
  const units=[[86400,'day'],[3600,'hour'],[60,'minute'],[1,'second']];
  const [scale,unit]=units.find(([divisor])=>seconds>=divisor)??units.at(-1);
  return new Intl.NumberFormat(undefined,{style:'unit',unit,unitDisplay:'short',
    maximumFractionDigits:scale===1?0:1}).format(scale===1?Math.ceil(seconds):seconds/scale);
}
function estimatedFinish(job,scope,now=new Date()){
  if(job.status!=='running')return '';
  const timestamp=job.finish_estimates?.[scope];
  const seconds=timestamp-now.getTime()/1000;
  if(!(seconds>0))return job.manual_review_eta&&scope!=='step'?'Unavailable with review pauses':'Not enough timing data yet';
  const finish=new Date(timestamp*1000);
  const time={hour:'numeric',minute:'2-digit',...(seconds<60?{second:'2-digit'}:{})};
  const format=finish.toDateString()===now.toDateString()?time:{
    month:'short',day:'numeric',...(finish.getFullYear()!==now.getFullYear()?{year:'numeric'}:{}),...time
  };
  return `~${remainingTime(seconds)} left · finishes ${new Intl.DateTimeFormat(undefined,format).format(finish)}`;
}
const discoveryActions=new Set(['advance','features','round']);
const discoveryOutputSteps=['score','cluster','map','save','titles'];
function progressGroups(job,reviewPause){
  const plan=jobStepPlan(job);
  const steps=plan.map((id,index)=>({id,number:index+1}));
  if(discoveryActions.has(job.action)){
    // The worker runs only question preparation when review is enabled. Show what follows, without
    // treating those steps as queued work or including them in a countdown during a review.
    const questionOnly=plan.at(-1)==='questions'&&(job.manual_review_eta||reviewPause);
    if(questionOnly)steps.push(...discoveryOutputSteps.map((id,index)=>({id,number:plan.length+index+1})));
    const split=steps.findIndex(step=>['cluster','map','save','titles'].includes(step.id));
    if(split>0)return [
      {name:'Discover and score',description:'Prepare the analysis, discover useful questions, and score the selected documents.',steps:steps.slice(0,split)},
      {name:'Build and publish the map',description:'Update the groups, draw the map, and save the results with cluster names.',steps:steps.slice(split)}
    ];
    return [{name:'Discover and score',description:'Prepare the analysis, discover useful questions, and score the selected documents.',steps}];
  }
  const descriptions={
    'dataset-preview':'Filter the collection and draw an initial map without semantic scoring.',
    baseline:'Build the starting representation for the selected documents.',
    display:'Draw and save a new 2D view from the existing analysis.',
    cluster:'Group documents using the current analysis embedding.',
    titles:'Summarize clusters and give each one a descriptive title.',
    'class-questions':'Prepare labeled examples and create questions that distinguish classes.'
  };
  return [{name:jobActions[job.action]??'Studio job',description:descriptions[job.action],steps}];
}
function stepStatus(step,job,busy,reviewPause){
  if(step.number<=(job.phases_done??0)){
    // Older saved jobs have positions but no measurements. Do not invent timings for them.
    return job.phase_durations&&step.id&&!Object.hasOwn(job.phase_durations,step.id)?'not-needed':'completed';
  }
  if(step.number===job.phase_index){
    if(job.status==='failed')return 'failed';
    if(job.status==='cancelled')return 'cancelled';
    if(busy&&!reviewPause)return 'current';
  }
  return 'upcoming';
}
const stepStatuses={completed:'Completed',current:'Current',upcoming:'Upcoming','not-needed':'Not needed',
  failed:'Failed',cancelled:'Cancelled','in-progress':'In progress'};
function progressStatus(status){
  const label=el('span',stepStatuses[status]);
  label.className='job-step-status';
  return label;
}
function renderProgressGroup(group,groupIndex,groupCount,job,busy,reviewPause){
  const statuses=group.steps.map(step=>stepStatus(step,job,busy,reviewPause));
  const phaseStatus=statuses.includes('failed')?'failed':statuses.includes('cancelled')?'cancelled':
    statuses.includes('current')?'in-progress':!statuses.length||statuses.every(value=>value==='upcoming')?'upcoming':
    statuses.includes('upcoming')?'in-progress':statuses.includes('completed')?'completed':'not-needed';
  const phase=el('section'); phase.className=`job-phase is-${phaseStatus}`;
  const head=el('div');head.className='job-card-heading';
  const title=el('h4');
  const sequence=el('span',`Phase ${groupIndex+1} of ${groupCount}`);sequence.className='job-card-number';
  title.append(sequence,document.createTextNode(' ' + group.name));head.append(title,progressStatus(phaseStatus));
  phase.append(head);
  if(group.description)phase.append(el('p',group.description));
  const items=el('ol');items.className='job-step-list';items.setAttribute('aria-label',`${group.name} steps`);
  for(const [i,step] of group.steps.entries()){
    const status=statuses[i];
    const [label,description]=jobStageDescriptions[step.id]??['Step details unavailable'];
    const card=el('li');card.className=`job-step is-${status}`;
    if(status==='current')card.setAttribute('aria-current','step');
    const heading=el('div');heading.className='job-card-heading';
    const title=el('h5');
    const number=el('span',`Step ${step.number}`);number.className='job-card-number';
    title.append(number,document.createTextNode(' ' + label));heading.append(title,progressStatus(status));card.append(heading);
    if(description)card.append(el('p',description));
    const seconds=job.phase_durations?.[step.id];
    if(status==='completed'){
      const measured=Number.isFinite(seconds)&&seconds>=0;
      const elapsed=el('small',measured?`Took ${seconds<1?'<1s':elapsedLabel(seconds)}`:'Time not recorded');
      elapsed.className='job-step-duration';
      elapsed.title=measured?'Measured elapsed time':'This run did not record a duration for this step.';
      card.append(elapsed);
    }
    items.append(card);
  }
  if(group.steps.length)phase.append(items);
  return phase;
}
function renderJobDetails(){
  if(!jobDetails)return;
  const {job,busy,starting}=jobDetails;
  const batch=state?.review?state.round_batch:null;
  const total=job.round_count??batch?.count;
  const index=job.round_index??(batch?.completed??0)+1;
  const reviewPause=Boolean(state?.review&&!busy&&discoveryActions.has(job.action));
  const groups=progressGroups(job,reviewPause);
  const groupIndex=groups.findIndex(group=>group.steps.some(step=>step.number===job.phase_index));
  const result=job.status==='failed'?'Failed':job.status==='cancelled'?'Cancelled':
    reviewPause?'Paused for question review':busy?(job.status==='cancelling'?'Cancelling':'In progress'):'Finished';
  const round=job.discovery_round>0?` · Round ${job.discovery_round}`:'';
  const batchLabel=total>1?` · ${index} of ${total} in this batch`:'';
  const phaseLabel=groups.length>1&&groupIndex>=0?` · Phase ${groupIndex+1} of ${groups.length}`:'';
  const summary=el('section');summary.className='job-overview';
  const heading=el('div');heading.className='job-card-heading';
  heading.append(el('h3',`${jobActions[job.action]??'Studio job'}${round}${batchLabel}${phaseLabel}`));
  const stepCount=groups.reduce((n,group)=>n+group.steps.length,0);
  const chip=el('span',busy&&job.phase_index>0?`Step ${job.phase_index} of ${stepCount}`:result);
  chip.className='job-overview-badge';heading.append(chip);summary.append(heading);
  const measured=busy&&job.total>0&&Number.isFinite(job.done);
  const detail=measured?`${Math.floor(job.done).toLocaleString()} of ${job.total.toLocaleString()} complete.`:
    reviewPause?'Choose Finish round to continue with the reviewed questions.':'';
  const operationText=[job.phase??(starting?'Starting this job…':''),detail].filter(Boolean).join(' · ');
  if(operationText){
    const operation=el('div',operationText);operation.className='job-operation';summary.append(operation);
  }
  const estimates=el('div');estimates.className='job-estimates';
  const elapsed=Number.isFinite(job.elapsed)?`Elapsed: ${elapsedLabel(job.elapsed)}`:'';
  if(elapsed)estimates.append(el('span',elapsed));
  if(job.status==='running'){
    const opSeconds=phaseEta(job);
    if(opSeconds>0)estimates.append(el('span',`Operation ETA ~${remainingTime(opSeconds)}`));
    const scopes=total>1?[['Batch ETA','batch'],['Round ETA','round'],['Step ETA','step']]:
      [[round?'Round ETA':'Job ETA','round'],['Step ETA','step']];
    for(const [label,scope] of scopes){
      const estimate=el('span');estimate.className='job-estimate';
      estimate.append(el('strong',label+':'),document.createTextNode(' '+estimatedFinish(job,scope)));
      estimates.append(estimate);
    }
  }
  if(estimates.childElementCount)summary.append(estimates);
  const roadmap=el('section');roadmap.className='job-roadmap';roadmap.append(el('h3','What to expect'));
  const grid=el('div');grid.className='job-roadmap-grid';
  if(groups.length===1)grid.classList.add('single-phase');
  groups.forEach((group,i)=>grid.append(renderProgressGroup(group,i,groups.length,job,busy,reviewPause)));
  roadmap.append(grid);
  const note=el('p','The lowest progress bar tracks the current operation and may reset at the next one. Its ETA is not the time left for the full run. Times shown on completed steps are measured, not estimated.');
  note.className='job-timing-note';
  $('job-details-content').replaceChildren(summary,roadmap,note);
}
function renderJob(job,starting=false){
  const busy=starting||['running','cancelling'].includes(job.status);
  jobDetails={job,busy,starting};
  if($('job-details').open)renderJobDetails();
  const step=job.status==='cancelling'?'Cancelling…':job.phase??'';
  const elapsed=!busy&&job.elapsed?` · ${elapsedLabel(job.elapsed)} elapsed`:'';
  const overall=busy&&job.phase_count>1;
  const pausedBatch=!busy&&state?.review?state.round_batch:null;
  const roundTotal=busy?job.round_count:pausedBatch?.count;
  const showRounds=roundTotal>1;
  const roundsDone=busy?(job.round_index??1)-1:pausedBatch?.completed??0;
  const count=overall?`${job.phase_index} of ${job.phase_count}`:'';
  const batchPosition=busy&&job.round_count>1?`Round ${job.round_index} of ${job.round_count}`:'';
  const position=[batchPosition,overall?`Step ${count}`:''].filter(Boolean).join(' · ');
  const hasComment=Boolean(position||step);
  $('phase-position').textContent=position;
  $('phase-operation').textContent=step+elapsed;
  $('phase').hidden=!hasComment;
  $('job-info').hidden=!hasComment;
  $('phase').classList.toggle('error',job.status==='failed');
  $('job').hidden=!busy&&!hasComment&&!showRounds;
  $('job-rounds').hidden=!showRounds;
  if(showRounds){
    const bar=$('job-round-progress');
    const progress=`${roundsDone} of ${roundTotal} rounds complete`;
    bar.setAttribute('aria-valuetext',progress);
    bar.title=progress;
    paintProgress(bar,{done:roundsDone,total:roundTotal});
  }
  $('job-progress').hidden=!busy;
  $('job-phases').hidden=!overall;
  if(overall){
    $('job-overall-progress').setAttribute('aria-valuetext',`Phase ${count}`);
    paintProgress($('job-overall-progress'),{done:job.phases_done,total:job.phase_count});
  }
  $('cancel').hidden=!busy;
  $('cancel').disabled=starting||job.status==='cancelling';
  renderProgressTimes('job',job,busy);
  if(busy)paintProgress($('job-progress'),job);
}
let startingJob=false;
let redrawPending=false, redrawPreview=null;
const jobBusy=()=>startingJob||['running','cancelling'].includes(state.job.status);
function renderState(){
  const latest=state.frames.at(-1);
  $('top-summary').textContent=`${state.count.toLocaleString()} documents${latest?` · ${latest.selected.length.toLocaleString()} included · ${latest.lexical_preview?'TF-IDF preview':`round ${latest.number}`}`:''}`;
  const busy=jobBusy();
  if(!startingJob)renderJob(state.job);
  syncClusterMethod();
  const classQuestionsAvailable=(state.class_count??0)>=2||$('folder_labels').checked;
  const classQuestions=$('add-class-questions');
  classQuestions.disabled=busy||savingQuestion||!classQuestionsAvailable;
  classQuestions.title=classQuestionsAvailable?'':'Requires at least two labeled classes';
  for(const id of ['preview','reset'])$(id).disabled=busy;
  for(const id of ['advance','add-question'])$(id).disabled=busy||savingQuestion;
  $('estimate').disabled=busy||!state.review;
  $('display').disabled=!latest||redrawPending||(busy&&!config.concurrent_redraw);
  $('frame').replaceChildren(...state.frames.map(f=>new Option(f.lexical_preview?'TF-IDF preview':f.number===0?'Baseline':`Round ${f.number}`,f.number)));
  if(latest){ if(viewNumber===null||!state.frames.some(f=>f.number===viewNumber))viewNumber=latest.number;
    $('frame').value=viewNumber; }
  $('compare').replaceChildren(new Option('None',''),...state.frames.filter(f=>f.number!==viewNumber).map(f=>new Option(f.lexical_preview?'TF-IDF preview':f.number===0?'Baseline':`Round ${f.number}`,f.number)));
  $('compare').value=compareNumber??'';
  const viewed=state.frames.find(f=>f.number===viewNumber);
  const previousFailure=viewed===latest&&state.job.phase?.includes('Cluster titles could not be saved');
  const retry=Boolean(!busy&&viewed?.number>0&&viewed.clustered&&viewed.bank?.length&&
    !viewed.titles&&(viewed.title_failed||previousFailure));
  $('titles').hidden=!retry;
  $('titles').disabled=!retry;
  if(retry)$('job').hidden=false;
  $('title_representatives').disabled=busy;
  $('round-count').disabled=busy||Boolean(state.review&&state.round_batch);
  $('advance').textContent=state.review?'Finish round':'Next';
  $('advance').dataset.icon=state.review?'check2-circle':'play';
  renderBank(busy);
  syncClusterPreview().catch(error=>notify(error.message,true));
}
let savingQuestion=false;
let evidenceDocuments=null;
function labelEvidenceLink(link){
  const id=evidenceDocuments?.workspace===key
    ?evidenceDocuments.ids.get(Number(link.dataset.evidenceRow)):null;
  link.textContent=id??'Document';
  link.title=id??'Open source document';
}
let bankRenderKey;
function renderBank(busy){

  const frame=state.frames.find(f=>f.number===viewNumber)??state.frames.at(-1);
  const atLatest=frame===state.frames.at(-1);
  const drafts=atLatest&&busy?state.question_preview:null;
  const review=atLatest&&!drafts?state.review:null, dst=$('questions');
  const used=new Set((frame?.bank??[]).map(q=>q.id)), frameRows=new Set(frame?.selected??[]);
  const original=drafts?.questions??review?.questions??frame?.candidate_review?.questions??frame?.bank??[];
  const merges=review?.merges??frame?.candidate_review?.merges??[];
  const mergeByReplacement=new Map(merges.map(m=>[m.replacement,m]));
  const editable=atLatest&&!drafts;
  const queued=editable&&!review?(state.next_questions??{}):{};
  const renderKey=JSON.stringify([key,frame?.file,busy,review?.round,drafts?.round,review?.notice,
    state.round_batch,original,merges,queued,[...used],$('discovery-question_cap').value]);
  if(bankRenderKey===renderKey)return;
  bankRenderKey=renderKey;
  const byId=new Map(original.map(q=>[q.id,q]));
  if(!review&&!drafts)for(const q of frame?.bank??[])if(!byId.has(q.id))byId.set(q.id,q);
  for(const [id,q] of Object.entries(queued))byId.set(id,q);
  const bank=[...byId.values()].sort((a,b)=>(Number(b.utility)||0)-(Number(a.utility)||0));
  let included=used;
  const card=$('bank-card'), reviewScope=review||drafts?`${key}/${(review??drafts).round}`:'';
  if(reviewScope&&card.dataset.reviewScope!==reviewScope)card.open=true;
  card.dataset.reviewScope=reviewScope;
  if(drafts){
    $('bank-summary').textContent=`${bank.length} questions so far`;
  }else if(review){
    const capInput=$('discovery-question_cap');
    const cap=Math.max(1,Math.min(100,Math.floor(capInput.valueAsNumber||config.defaults.discovery.question_cap)));
    const pinned=bank.filter(q=>q.pinned&&q.status!=='removed');
    const ready=bank.filter(q=>!q.pinned&&q.status==='ready').sort((a,b)=>
      (b.priority??0)-(a.priority??0)||(b.utility??0)-(a.utility??0)||(a.id<b.id?-1:a.id>b.id?1:0));
    const pins=pinned.length;
    included=new Set([...pinned,...ready.slice(0,Math.max(0,cap-pins))].map(q=>q.id));
    const selected=included.size;
    $('bank-summary').textContent=pins>cap
      ?`${bank.length} questions · too many pinned for the cap`
      :`${bank.length} questions · ${selected} selected · ${bank.length-selected} excluded`;
  }else{
    const waiting=Object.values(queued).filter(q=>q.status==='ready'&&!used.has(q.id)).length;
    $('bank-summary').textContent=bank.length
      ?[ `${bank.length} questions`, waiting?`${waiting} queued`:null ].filter(Boolean).join(' · '):'';
  }

  const open=new Set([...dst.querySelectorAll('details[data-question][open]')].map(d=>d.dataset.question));
  $('estimate').hidden=!review;
  if(!review)$('estimate-result').textContent='';
  $('review-note').textContent=drafts?
    `Round ${drafts.round} · Draft questions are available as they come in. The list can change before the bank is finalized.`:
    review&&busy?`Round ${review.round} · ${bank.length} questions. Inspect the bank while this round runs.`:
    review?
    `${review.notice?review.notice+' ':''}Round ${review.round} · ${bank.length} candidates. Review the questions, then use Finish round above the map.${state.round_batch?` Round ${state.round_batch.completed+1} of ${state.round_batch.count} in this run.`:''}`:
    (bank.length?`${frame?`Round ${frame.number} · ${used.size} used. `:''}${editable?'Changes apply to the next round.':'This round is read-only.'}`:
    'Add your own questions now, or use Next to build the map and generate questions.');
  const renderQuestion=q=>{
    const card=el('div');card.className=editable?'question editable-question':'question';
    const article=el('details');article.dataset.question=q.id;article.open=open.has(q.id);
    card.append(article);
    const head=el('summary'), name=el('span',q.text,'question-circle');
    let status=q.pinned&&included.has(q.id)?'Pinned':'';
    if(review&&!included.has(q.id)&&q.status==='ready')status='Over limit';
    if(!review&&Object.hasOwn(queued,q.id)){
      const next=queued[q.id].status==='ready';
      if(next!==used.has(q.id))status=next?'On next round':'Off next round';
    }
    head.className='question-row';name.className='question-text';
    head.append(name);
    if(status){
      const badge=el('span',status);
      badge.className=`badge ${status==='Pinned'?'pinned':status==='Over limit'?'excluded':''}`.trim();
      head.append(badge);
    }
    if(editable){
      const actions=el('div');actions.className='question-inline-actions';
      const use=el('input');use.type='checkbox';use.setAttribute('role','switch');
      use.setAttribute('aria-label',review?'Use this question':'Use this question in the next round');
      use.checked=review||Object.hasOwn(queued,q.id)?q.status==='ready'||q.pinned:used.has(q.id);
      use.disabled=busy;use.onchange=()=>{
        use.disabled=true;
        reviewAction(q.id,'use',{use:use.checked}).catch(e=>{use.checked=!use.checked;use.disabled=false;notify(e.message,true);});
      };
      const toggle=el('label');toggle.className='question-toggle';toggle.append(use);
      const edit=el('button');edit.dataset.icon='pencil';edit.className='question-pencil';edit.title='Edit question';
      edit.setAttribute('aria-label','Edit question');edit.disabled=busy;edit.onclick=()=>openQuestionEditor(q);
      actions.append(toggle,edit);card.append(actions);
    }
    const origin=q.target_class?`Class: ${q.target_class}`:({between_groups:'Boundary',within_group:'Within cluster',blind_spot:'Blind spot'})[q.origin]??q.origin??'Retained';
    const proof=q.validation;
    const detail=proof?`${proof.reason}${Number.isFinite(proof.gain)?` · held-out gain ${proof.gain.toFixed(3)}`:""}`:`utility ${(+q.utility||0).toFixed(3)}`;
    article.append(head,el('small',`${origin} · ${detail}`),el('p',q.decision_rule));
    if(q.yes_ids?.length || q.no_ids?.length){
      const evidence=el('div');
      evidence.className='question-evidence';
      for(const [name,ids,icon] of [['Yes',q.yes_ids,'check-lg'],['No',q.no_ids,'x-lg']]){
        const group=el('section'), links=el('ul');links.className='document-links';
        for(const id of ids??[]){
          const absolute=/^doc-(\d+)$/.exec(String(id));
          const relative=/^(?:row-)?(\d+)$/.exec(String(id));
          const row=absolute&&frameRows.has(Number(absolute[1]))?Number(absolute[1]):
            relative?frame?.selected?.[Number(relative[1])]:undefined;
          if(row===undefined)continue;
          const link=el('button',undefined,'file-earmark-text');
          link.type='button';link.dataset.evidenceRow=row;
          labelEvidenceLink(link);
          link.onclick=()=>revealDocument(row,frame?.number);
          const item=el('li');item.append(link);links.append(item);
        }
        if(links.childElementCount){
          group.append(el('h4',name,icon),links);evidence.append(group);
        }
      }
      if(evidence.childElementCount)article.append(evidence);
    }
    if(review){
      const bar=el('div');bar.className='actions';
      const buttons=q.status==='ready'?[['Promote','promote'],['Demote','demote'],[q.pinned?'Unpin':'Pin','pin']]:[];
      const merge=mergeByReplacement.get(q.id);
      if(merge&&merge.originals.some(id=>id!==q.id&&byId.has(id)&&byId.get(id).status!=='removed'))
        buttons.push(['Accept merge','merge']);
      for(const [text,cmd] of buttons){
        const b=el('button',text);b.dataset.icon={promote:'arrow-up',demote:'arrow-down',pin:q.pinned?'pin-angle-fill':'pin-angle',merge:'diagram-2'}[cmd];b.disabled=busy;b.onclick=()=>{
          if(cmd==='pin'&&!q.pinned&&q.status==='excluded'&&!confirm('Pin this question despite its screening result?'))return;
          reviewAction(q.id,cmd).catch(e=>notify(e.message,true));};
        bar.append(b);
      }
      if(buttons.length)article.append(bar);
    }
    const sources=[...new Set(mergeByReplacement.get(q.id)?.originals??[])]
      .filter(id=>id!==q.id&&byId.has(id)).map(id=>byId.get(id));
    if(sources.length){
      const related=el('div'), list=el('ul');
      related.className='question-sources';
      related.append(el('span','Similar questions'),list);
      for(const source of sources)list.append(el('li',source.text));
      card.append(related);
    }
    return card;
  };
  const shown=bank.filter(q=>included.has(q.id));
  const waiting=bank.filter(q=>!review&&!included.has(q.id)&&queued[q.id]?.status==='ready');
  const waitingIds=new Set(waiting.map(q=>q.id));
  const excluded=bank.filter(q=>!included.has(q.id)&&!waitingIds.has(q.id));
  const rows=[];
  for(const [kind,title,icon,questions] of [
    ['draft','Questions so far','question-circle',drafts?bank:[]],
    ['used',review?'Selected questions':'Used questions','check2-circle',drafts?[]:shown],
    ['queued','For the next round','clock-history',waiting],
    ['excluded','Excluded questions','slash-circle',drafts?[]:excluded],
  ]){
    if(!questions.length)continue;
    const section=el('section'), header=el('div'), heading=el('h3',title,icon);
    const count=el('span',questions.length.toLocaleString());
    section.className=`question-group ${kind}-questions`;
    header.className='question-group-heading';count.className='question-group-count';
    heading.id=`${kind}-questions-title`;count.id=`${kind}-questions-count`;
    section.setAttribute('aria-labelledby',heading.id);
    section.setAttribute('aria-describedby',count.id);
    header.append(heading,count);
    section.append(header,...questions.map(renderQuestion));
    rows.push(section);
  }
  dst.replaceChildren(...rows);
}
function editorNote(text,error=false){
  $('edit-note').textContent=text;$('edit-note').hidden=!text;$('edit-note').classList.toggle('error',error);
}
function openQuestionEditor(q=null){
  editorVersion++;editId=q?.id??null;
  $('edit-heading').textContent=q?'Edit question':'Add a question';
  $('edit-save').textContent=q?'Save new revision':'Add question';
  $('edit-text').value=q?.text??'';$('edit-rule').value=q?.decision_rule??'';
  $('edit-rewrite').disabled=false;$('edit-save').disabled=false;
  editorNote('');
  $('editor').showModal();$('edit-text').focus();
}
async function rewriteDraft(){
  const text=$('edit-text').value.trim(), decision_rule=$('edit-rule').value;
  if(!text){editorNote('Write a draft question first.',true);return;}
  const opening=editorVersion,session=workspaceSession, discovery=readForm('discovery');
  if(discovery.profile!=='ollama'&&!discovery.allow_hosted){
    editorNote('Allow online model calls in Setup before rewriting.',true);return;
  }
  $('edit-rewrite').disabled=true;$('edit-save').disabled=true;
  editorNote('Rewriting with the selected model…');
  try{
    const proposal=await get(api('rewrite-question'),{text,decision_rule,discovery});
    if(opening!==editorVersion||!isCurrentWorkspace(session)||!$('editor').open)return;
    if($('edit-text').value.trim()!==text||$('edit-rule').value!==decision_rule){
      editorNote('Your draft changed while rewriting. Run it again to use the latest version.');return;
    }
    $('edit-text').value=proposal.text;$('edit-rule').value=proposal.decision_rule;
    editorNote('Review the suggested wording before saving.');
  }catch(e){
    if(opening===editorVersion&&isCurrentWorkspace(session))editorNote(e.message,true);
  }finally{
    if(opening===editorVersion&&isCurrentWorkspace(session)){$('edit-rewrite').disabled=false;$('edit-save').disabled=false;}
  }
}
async function reviewAction(id,action,extra={}){
  if(savingQuestion)throw Error('Wait for the current question change to save.');
  const session=workspaceSession;
  savingQuestion=true;$('advance').disabled=true;
  try{
    const updated=await workspaceResult('review',{id,action,...extra},session);
    if(!isCurrentWorkspace(session))return;
    // A GET that started before the edit must not undo the new state.
    refreshRequest++;
    state=updated;$('estimate-result').textContent='';
  }finally{
    savingQuestion=false;
    if(state)renderState();
  }
}
function pinReader(pinned){
  readerPinned=pinned;
  $('reader-pinned').hidden=!pinned;
}
function clearDocument(){
  pinReader(false);
  readerDocument=null;readerPoint=null;readerScores=[];hoverToken++;
  $('doc-meta').hidden=true;$('doc-cluster').textContent='';
  $('doc-title').textContent='';$('doc-title').removeAttribute('title');
  $('doc-text').textContent='';
  $('doc-features').replaceChildren();
  $('doc-scores').hidden=true;
  $('reader-features-empty').hidden=false;
  $('reader-features-empty').textContent='Select a document to see its feature scores.';
  $('doc-word-count').textContent='';
  $('reader-empty').hidden=false;
}
function revealDocument(row,num){
  if(matchMedia('(max-width:650px)').matches)$('document').scrollIntoView({block:'start'});
  loadDocument(row,num).catch(e=>notify(e.message,true));
}
function renderDocumentScores(){
  const rank=q=>Number.isFinite(q.product)?q.product:-Infinity;
  const features=$('doc-sort').checked
    ? [...readerScores].sort((a,b)=>rank(a)===rank(b)?0:rank(a)>rank(b)?-1:1)
    : readerScores;
  $('doc-scores').hidden=!features.length;
  $('reader-features-empty').hidden=Boolean(features.length);
  $('reader-features-empty').textContent=readerPoint?'No feature scores for this round.':'Select a document to see its feature scores.';
  $('doc-features').replaceChildren(...features.map(q=>{
    const item=el('li');
    item.append(el('p',q.text));
    if(q.checked===false){item.append(el('p','Not checked · outside shortlist'));return item;}
    for(const [key,letter,label] of [['applicability','A','Applicability'],['product','P','Product (yes probability)']]){
      const row=el('div'), tag=el('span',letter), track=el('span'), fill=el('span');
      row.className=`doc-score ${key}`;tag.title=label;tag.setAttribute('aria-hidden','true');
      track.className='doc-score-track';track.append(fill);
      const available=Number.isFinite(q[key]), score=available?Math.min(1,Math.max(0,q[key])):null;
      const value=el('span',available?score.toFixed(2):'—');value.className='doc-score-value';
      value.setAttribute('aria-hidden','true');
      if(available){
        track.setAttribute('role','meter');track.setAttribute('aria-label',label);
        track.setAttribute('aria-valuemin','0');track.setAttribute('aria-valuemax','1');
        track.setAttribute('aria-valuenow',score);
        fill.style.width=`${100*score}%`;
      }else{
        track.classList.add('unavailable');track.setAttribute('role','img');
        track.setAttribute('aria-label',`${label} unavailable`);
      }
      row.append(tag,track,value);item.append(row);
    }
    return item;
  }));
}
function renderReaderCluster(){
  const name=readerPoint&&clusterByRound.get(readerPoint.num)?.get(readerPoint.row);
  const number=/^Cluster (\d+)$/.exec(name??'');
  $('doc-cluster').textContent=number?.[1]??(name||'Not assigned');
}
async function loadDocument(row,num){
  const selection=`${key}/${num}/${row}`;
  if(readerDocument===selection)return;
  readerDocument=selection;
  const token=++hoverToken;
  let item;
  try{item=await get(api(`doc?row=${row}&round=${num}`));}
  catch(error){if(token!==hoverToken)return;readerDocument=null;throw error;}
  if(token!==hoverToken)return;
  $('reader-empty').hidden=true;
  readerPoint={row,num};renderReaderCluster();
  const documentId=item.id||item.title||'';
  $('doc-title').textContent=documentId.split('/').at(-1);
  $('doc-title').title=documentId;
  const label=item.label?.trim()??'';
  $('doc-label').textContent=label;
  $('doc-label-key').hidden=$('doc-label').hidden=!label;
  $('doc-text').textContent=item.text;
  $('doc-word-count').textContent=item.words.toLocaleString();
  $('doc-meta').hidden=false;
  readerScores=item.features??[];renderDocumentScores();
  $('reader-document-scroll').scrollTop=0;
  $('reader-features-scroll').scrollTop=0;
}
function setLegendVisibility(plot,visible){
  const layout={};
  for(const axis of ['xaxis','yaxis']){
    const range=plot._fullLayout?.[axis]?.range;
    if(range?.length!==2)return Promise.resolve();
    layout[`${axis}.range`]=range.slice();
    layout[`${axis}.autorange`]=false;
  }
  // Apply both updates together so Plotly cannot autoscale to the remaining points.
  return Plotly.update(plot,{visible},layout);
}
function mapLegend(id, entries, mode, scope){
  const ui=$(id), selectors=$(`${id}-selectors`);
  const actions=$(`${id}-legend-actions`), reset=$(`${id}-show-all-labels`);
  selectors.hidden=actions.hidden=!mode;
  reset.onclick=null;
  if(!mode){selectors.replaceChildren();ui.mapLegend=null;return ()=>true;}
  selectors.dataset.mode=mode;
  selectors.setAttribute('aria-label',`Filter ${id==='comparison'?'comparison ':''}${mode==='cluster'?'clusters':'labels'}`);
  const previous=ui.mapLegend?.scope===scope?ui.mapLegend:null;
  const selection={scope, selected:previous?.selected??null, hidden:previous?.hidden??new Set()};
  const visible=group=>selection.selected===null?!selection.hidden.has(group):selection.selected.has(group);
  ui.mapLegend=selection;
  const updatePlot=()=>{
    updateButtons();
    setLegendVisibility(ui,ui.data.map(trace=>visible(trace.meta))).catch(e=>notify(e.message,true));
  };
  reset.onclick=()=>{
    if(ui.mapLegend!==selection||!ui.data)return;
    selection.selected=null;selection.hidden.clear();
    updatePlot();
  };
  const dot=color=>{const d=el('span');d.className='cluster-legend-dot';d.style.backgroundColor=color;
    d.setAttribute('aria-hidden','true');return d;};
  const buttons=entries.map(entry=>{
    const button=el('button');button.type='button';
    button.append(dot(entry.color));
    const title=mode==='cluster'?(entry.title||(entry.group<0?'Unassigned points':'')):entry.label;
    if(mode==='cluster'){
      const number=el('strong',entry.short);number.className='cluster-legend-number';
      button.append(number);
    }
    if(title){const caption=el('span',title);caption.className='cluster-legend-caption';button.append(caption);}
    button.title=mode==='cluster'&&title?`${entry.label}: ${title}`:entry.label;
    button.setAttribute('aria-label',button.title);
    button.title+=' · Shift-click to start or change a label selection';
    button.onclick=event=>{
      if(ui.mapLegend!==selection||!ui.data)return;
      if(event.shiftKey&&selection.selected===null)selection.selected=new Set([entry.group]);
      else{
        const active=selection.selected??selection.hidden;
        if(active.has(entry.group))active.delete(entry.group);else active.add(entry.group);
      }
      updatePlot();
    };
    return button;
  });
  function updateButtons(){
    reset.disabled=selection.selected===null&&!selection.hidden.size;
    for(const [i,b] of buttons.entries()){
      const shown=visible(entries[i].group);
      b.setAttribute('aria-pressed',String(shown));
      b.classList.toggle('muted',!shown);
    }
  }
  selectors.replaceChildren(...buttons);
  if(buttons.length){
    // The measuring grid has one column sized to its widest item.
    // CSS uses that width to fit as many complete captions as the pane allows.
    selectors.classList.add('measure-legend');
    const width=Math.ceil(buttons[0].getBoundingClientRect().width)+2;
    selectors.classList.remove('measure-legend');
    selectors.style.setProperty('--legend-item-width',`${width}px`);
  }
  updateButtons();
  return visible;
}
function documentLogLength(words){
  // A 200-word document stays at the reference size at every contrast.
  return Number.isFinite(words)&&words>=0?Math.log1p(words)/Math.log1p(200):1;
}
function markerDiameters(lengths,scale,contrast){
  // Bound the diameter before applying the independent overall size control.
  return lengths.map(length=>scale*Math.min(28,Math.max(3,8*length**contrast)));
}
function dotScale(){return $('dot-size').valueAsNumber/100;}
function dotContrast(){return $('dot-contrast').valueAsNumber;}
function showMarkerSizing(){
  const size=$('dot-size'), sizeText=`${size.value}%`;
  size.setAttribute('aria-valuetext',sizeText);
  const contrast=$('dot-contrast'), power=dotContrast().toFixed(1);
  contrast.setAttribute('aria-valuetext',dotContrast()===0?'Equal sizes':`Exponent ${power}`);
}
let markerSizeFrame=0;
function applyMarkerSizing(){
  showMarkerSizing();
  if(markerSizeFrame)return;
  markerSizeFrame=requestAnimationFrame(()=>{
    markerSizeFrame=0;
    const scale=dotScale(), contrast=dotContrast();
    for(const id of ['plot','comparison']){
      const plot=$(id);
      if(!plot.data?.length||plot.hidden)continue;
      const lengths=plot.data.map(trace=>plot.dotLengths?.get(trace.uid));
      if(lengths.every(Boolean))
        Plotly.restyle(plot,{'marker.size':lengths.map(values=>markerDiameters(values,scale,contrast))})
          .catch(e=>notify(e.message,true));
    }
  });
}
function markerOpacity(){return (100-$('dot-transparency').valueAsNumber)/100;}
function showMarkerTransparency(){
  const input=$('dot-transparency'), value=`${input.value}%`;
  input.setAttribute('aria-valuetext',`${value} transparent`);
}
let markerOpacityFrame=0;
function applyMarkerTransparency(){
  showMarkerTransparency();
  if(markerOpacityFrame)return;
  markerOpacityFrame=requestAnimationFrame(()=>{
    markerOpacityFrame=0;
    const opacity=markerOpacity();
    for(const id of ['plot','comparison']){
      const plot=$(id);
      if(plot.data?.length&&!plot.hidden)
        Plotly.restyle(plot,{'marker.opacity':opacity}).catch(e=>notify(e.message,true));
    }
  });
}
function initMapSlider(id,apply,decimals=0){
  const slider=$(id), number=$(`${id}-number`), setting=`sfd-${id}`;
  const saved=localStorage.getItem(setting);
  if(saved!==null&&saved.trim()!==''&&Number.isFinite(Number(saved)))slider.value=saved;
  const syncNumber=()=>{number.value=slider.valueAsNumber.toFixed(decimals);};
  const update=()=>{
    localStorage.setItem(setting,slider.value);
    apply();
  };
  syncNumber();
  slider.addEventListener('input',()=>{syncNumber();update();});
  number.addEventListener('input',()=>{
    // Allow blank, partial and off-step input while typing.
    if(number.value!==''&&number.validity.valid){slider.value=number.value;update();}
  });
  const commit=()=>{
    if(Number.isFinite(number.valueAsNumber)){
      const value=slider.value;
      slider.value=number.value;
      if(slider.value!==value)update();
    }
    syncNumber();
  };
  number.addEventListener('change',commit);
  number.addEventListener('blur',commit);
  number.addEventListener('keydown',event=>{
    if(event.key==='Enter'){event.preventDefault();commit();}
    if(event.key==='Escape'){event.preventDefault();syncNumber();}
  });
  for(const button of number.parentElement.querySelectorAll('[data-step]')){
    button.addEventListener('click',()=>{
      syncNumber();
      if(button.dataset.step==='1')number.stepUp();else number.stepDown();
      commit();
    });
  }
}
function markerOutline(){
  const color=$('marker-outline').value;
  return {color:color==='white'?'#ffffff':'#000000',width:color==='none'?0:1};
}
function applyMarkerOutline(){
  localStorage.setItem('sfd-marker-outline',$('marker-outline').value);
  const line=markerOutline();
  for(const id of ['plot','comparison']){
    const plot=$(id);
    if(plot.data?.length&&!plot.hidden)
      Plotly.restyle(plot,{'marker.line':line}).catch(e=>notify(e.message,true));
  }
}
function draw(id,frame,showTitle,isCurrent){
  const ui=$(id), groups=new Map();
  const kind=$('colors').value, byCluster=kind==='cluster'&&frame.clustered;
  const palette=palettes[$('color-palette').value]??palettes.studio;
  const titles=new Map((frame.cluster_profiles??[]).map(profile=>[profile.cluster,profile.title]));
  const pointClusters=new Map();
  if(frame.clustered)for(const p of frame.points)
    if(Number.isInteger(p.cluster))pointClusters.set(p.row,p.cluster<0?'Noise':titles.get(p.cluster)||`Cluster ${p.cluster+1}`);
  clusterByRound.delete(frame.number);clusterByRound.set(frame.number,pointClusters);
  if(clusterByRound.size>4)clusterByRound.delete(clusterByRound.keys().next().value);
  if(readerPoint?.num===frame.number)renderReaderCluster();
  for(const p of frame.points){
    const c=byCluster?p.cluster:kind==='label'?(p.label??'Unlabeled'):'Documents';
    if(!groups.has(c))groups.set(c,[]);
    groups.get(c).push(p);
  }
  const entries=[...groups].sort(([a],[b])=>byCluster?(a<0)-(b<0)||a-b:a.localeCompare(b))
    .map(([group,points],i)=>({group,points,label:byCluster?(group<0?'Noise':`Cluster ${group+1}`):group,
      short:byCluster?(group<0?'Noise':String(group+1)):group,
      title:byCluster?titles.get(group):null,
      color:byCluster&&group<0?'#a8ada5':palette[(byCluster?group:i)%palette.length]}));
  const legendMode=byCluster?'cluster':kind==='label'?'label':null;
  const showGroup=mapLegend(id,entries,legendMode,`${key}/${frame.number}/${legendMode}`);
  const line=markerOutline();
  const scale=dotScale(), contrast=dotContrast();
  const lengths=entries.map(entry=>entry.points.map(d=>documentLogLength(d.words)));
  const data=entries.map(({group,points:p,label,short,color},i)=>({
    type:'scattergl',mode:'markers',name:safe(byCluster?short:label),uid:`${kind}-${Array.from(String(group),c=>c.codePointAt(0).toString(16)).join("-")}`,
    meta:group,visible:showGroup(group),
    x:p.map(d=>d.x),y:p.map(d=>d.y),text:p.map(d=>[
      d.title,pointClusters.get(d.row),Number.isFinite(d.words)?`${d.words.toLocaleString()} ${d.words===1?'word':'words'}`:null
    ].filter(Boolean).map(safe).join('<br>')),customdata:p.map(d=>d.row),
    hovertemplate:'%{text}<extra></extra>',marker:{size:markerDiameters(lengths[i],scale,contrast),sizemode:'diameter',
    color,opacity:markerOpacity(),line}
  }));
  ui.dotLengths=new Map(data.map((trace,i)=>[trace.uid,lengths[i]]));
  // The CSS canvas and the axis area are square, with equal scales.
  Plotly.react(ui,data,{paper_bgcolor:'#ffffff',plot_bgcolor:'#ffffff',margin:{t:38,b:38,l:38,r:38,autoexpand:false},
    ...(showTitle?{title:{text:frame.lexical_preview?'TF-IDF preview':frame.number===0?'Baseline':`Round ${frame.number}`,font:{size:13}}}:{}),
    xaxis:{zeroline:false,showgrid:false,showticklabels:false,constrain:'range'},yaxis:{zeroline:false,showgrid:false,showticklabels:false,scaleanchor:'x',scaleratio:1},
    showlegend:false,hovermode:'closest',uirevision:`${key}/${frame.number}`},
    {responsive:true,displaylogo:false}).then(()=>{
    if(!isCurrent())return;
    if(ui.removeAllListeners)for(const name of ['plotly_hover','plotly_click'])
      ui.removeAllListeners(name);
    ui.on('plotly_hover',evt=>{
      if(!isCurrent()||readerPinned)return;
      loadDocument(evt.points[0].customdata,frame.number).catch(()=>{});
    });
    ui.on('plotly_click',evt=>{
      if(!isCurrent())return;
      const point=evt.points[0], event=evt.event;
      if(point?.customdata===undefined)return;
      // ScatterGL can emit a click for the last hovered dot even in empty space.
      const cursor=event?.changedTouches?.[0]??event;
      if(Number.isFinite(cursor?.clientX)&&Number.isFinite(cursor?.clientY)){
        const plot=ui.getBoundingClientRect(), {xaxis,yaxis}=point;
        const x=plot.left+xaxis._offset+xaxis.d2p(point.x);
        const y=plot.top+yaxis._offset+yaxis.d2p(point.y);
        const size=point.data.marker.size[point.pointNumber];
        if(Math.hypot(cursor.clientX-x,cursor.clientY-y)>Math.max(5,size/2+2))return;
      }
      pointClickVersion++;
      pinReader(true);
      revealDocument(point.customdata,frame.number);
    });
  }).catch(error=>{if(isCurrent())notify(error.message,true);});
}
function renderMetrics(m={}){
  const dst=$('metrics');dst.replaceChildren();
  const counts=m.clusters===undefined?'':`${m.clusters} clusters · ${(100*m.coverage).toFixed(1)}% assigned`;
  $('metrics-title').textContent=counts?counts+(m.evaluation?' · Evaluation':' · Details'):'Round metrics';

  if(m.clusters!==undefined)dst.append(el('p',`${m.clusters} clusters · ${(m.coverage*100).toFixed(1)}% assigned${m.transition_ari===undefined?'':` · transition ARI ${m.transition_ari.toFixed(3)}`}`));
  if(m.exploration){
    const x=m.exploration, names={between_groups:'boundary',within_group:'within-cluster',blind_spot:'blind spot'};
    const lanes=Object.keys(names).map(lane=>[names[lane],x.packets.filter(p=>p.lane===lane).length]);
    dst.append(el('p',`Discovery: ${x.kept} new distinctions kept · ${x.validated} validated · ${x.proposed} candidates`),
      el('p',lanes.map(([name,n])=>`${name}: ${n}`).join(' · ')));
  }
  if(m.evaluation?.notice)dst.append(el('p',m.evaluation.notice));
  if(m.evaluation?.representations){
    const table=el('table');const h=el('tr');for(const name of ['Representation','Balanced accuracy','Macro F1'])h.append(el('th',name));table.append(h);
    for(const [name,v] of Object.entries(m.evaluation.representations)){
      const r=el('tr');for(const n of [name,(100*v.balanced_accuracy).toFixed(1)+'%',v.macro_f1.toFixed(3)])r.append(el('td',n));table.append(r);}
    dst.append(el('p',`Held-out supervised evaluation · ${m.evaluation.holdout} test documents · ${(m.evaluation.holdout_coverage*100).toFixed(1)}% coverage`),table);
  }
  if(m.question_coverage?.length){
    const list=el('details'),ul=el('ul');list.append(el('summary','Assessable evidence by question','list-check'),ul);
    const bank=state.frames.find(f=>f.number===viewNumber)?.bank??[];
    for(const q of m.question_coverage)ul.append(el('li',`${bank.find(item=>item.id===q.id)?.text??q.id} · ${(100*q.assessable_fraction).toFixed(1)}% assessable${q.checked_documents===undefined?'':` · ${q.checked_documents.toLocaleString()} of ${q.total_documents.toLocaleString()} checked`}`));
    dst.append(list);
  }
  $('map-metrics').hidden=!dst.childElementCount;
}
let savedClusterView=null, liveClusterFile=null;
async function syncClusterPreview(){
  const preview=jobBusy()&&viewNumber===state.frames.at(-1)?.number?state.cluster_preview:null;
  if(!preview){
    if(liveClusterFile){liveClusterFile=null;renderClusterProfiles(savedClusterView);}
    return;
  }
  if(liveClusterFile===preview.file)return;
  const session=workspaceSession;
  liveClusterFile=preview.file;
  try{
    const result=await workspaceResult('cluster-preview',undefined,session);
    if(!result||!isCurrentWorkspace(session)||state.cluster_preview?.file!==result.file||
       liveClusterFile!==result.file||viewNumber!==state.frames.at(-1)?.number)return;
    renderClusterProfiles(result);
  }catch(error){
    if(isCurrentWorkspace(session)&&liveClusterFile===preview.file){
      liveClusterFile=null;
      throw error;
    }
  }
}
function renderClusterProfiles(frame){
  const target=$('cluster-profiles'), scope=`${key}/${frame?.number??''}`;
  const open=target.dataset.scope===scope
    ?new Set([...target.querySelectorAll('details[open]')].map(d=>d.dataset.cluster)):new Set();
  target.dataset.scope=scope;
  const profiles=frame?.cluster_profiles??[];
  const note=$('cluster-note');
  note.hidden=!frame?.stage||!profiles.length;
  note.textContent=frame?.stage==='proposal'?
    `Round ${frame.number} · Working clusters for question discovery.`:
    frame?.stage==='map'?`Round ${frame.number} · Clusters are ready; the map is still being drawn.`:'';
  $('cluster-titles').hidden=!profiles.length;
  $('cluster-summary').textContent=profiles.length?`${profiles.length.toLocaleString()} ${profiles.length===1?'cluster':'clusters'}`:'';
  target.replaceChildren(...profiles.map(profile=>{
    const card=el('details');card.className='cluster-profile';card.dataset.cluster=profile.cluster;
    card.open=open.has(card.dataset.cluster);
    const description=profile.title||(profile.title_status==='not_distinct'?'No distinct title found':'');
    const title=el('span',`Cluster ${profile.cluster+1}${description?': '+description:''}`), size=el('small',`${profile.size} documents`);
    title.dataset.icon='collection';
    const head=el('summary');head.append(title,size);card.append(head);
    if(profile.representatives.length){
      const docs=el('ul');docs.className='document-links';
      for(const example of profile.representatives){
        const row=el('li'), button=el('button',example.title||example.id);
        button.type='button';button.dataset.icon='file-earmark-text';button.onclick=()=>{
          revealDocument(example.row,frame.document_round??frame.number);
        };
        row.append(button);docs.append(row);
      }
      card.append(el('h4','Representative documents','files'),docs);
    }
    if(profile.questions.length){
      const questions=el('ul');questions.className='cluster-question-list';
      const directions={yes:'Leans yes',no:'Leans no',mixed:'Mixed',insufficient:'Insufficient evidence'};
      for(const q of profile.questions){
        const question=el('li'), scores=el('div');scores.className='cluster-scores';
        for(const [name,label] of [['yes','Yes'],['no','No'],['insufficient','Insufficient']]){
          const score=el('div');score.className=`cluster-score ${name}`;
          const value=q[name], available=Number.isFinite(value), pct=available?Math.max(0,Math.min(100,100*value)):0;
          const track=el('span'), fill=el('span');track.className='cluster-score-track';
          track.setAttribute('aria-hidden','true');fill.style.width=`${pct}%`;track.append(fill);
          score.append(el('span',`${label}: ${available?`${Math.round(pct)}%`:'unavailable'}`),track);scores.append(score);
        }
        const detail=el('small',[directions[q.direction],q.missing?`${q.missing} missing scores`:null].filter(Boolean).join(' · '));
        question.append(el('p',q.text),scores,detail);questions.append(question);
      }
      card.append(el('h4','Question profiles','card-list'),questions);
    }
    return card;
  }));
}
let mapRequestId=0;
function resetWorkspaceViews(){
  clearDocument();
  clusterByRound.clear();
  evidenceDocuments=null;
  viewNumber=null;compareNumber=null;
  redrawPreview=null;redrawPending=false;showRedrawNote('');
  clearMaps();
}
function clearMaps(){
  mapRequestId++;
  for(const id of ['plot','comparison']){
    if($(id).data)Plotly.purge($(id));
    $(id).replaceChildren();
    mapLegend(id,[],null,'');
  }
  $('comparison').hidden=$('comparison-pane').hidden=true;
  savedClusterView=null;liveClusterFile=null;
  renderMetrics();renderClusterProfiles();
}
async function renderMaps(){
  if(!state.frames.length){clearMaps();return;}
  const workspace=key, session=workspaceSession, request=++mapRequestId;
  const current=()=>request===mapRequestId&&isCurrentWorkspace(session);
  const loadMap=async round=>{
    try{
      const view=await workspaceResult(`view?round=${round}`,undefined,session);
      const source=state.frames.find(item=>item.number===round);
      if(view&&redrawPreview&&redrawPreview.number===round&&redrawPreview.source_file===source?.file){
        view.points=view.points.map((point,i)=>({...point,x:redrawPreview.coordinates[i][0],y:redrawPreview.coordinates[i][1]}));
      }
      return view;
    }
    catch(error){if(current())throw error;}
  };
  const frame=await loadMap(viewNumber);
  if(!frame||!current())return;
  evidenceDocuments={workspace,ids:new Map(frame.points.map(p=>[p.row,p.id]))};
  $('questions').querySelectorAll('[data-evidence-row]').forEach(labelEvidenceLink);
  const showCompare=compareNumber!==null&&compareNumber!==viewNumber;
  $('comparison').hidden=$('comparison-pane').hidden=!showCompare;
  draw('plot',frame,showCompare,current);
  renderMetrics(frame.metrics);savedClusterView=frame;liveClusterFile=null;renderClusterProfiles(frame);
  await syncClusterPreview();
  if(showCompare){
    const compare=await loadMap(compareNumber);
    if(compare&&current())draw('comparison',compare,true,current);
  }
}
async function refresh(redraw=false){
  clearTimeout(timer);
  if(!key)return;
  const session=workspaceSession, request=++refreshRequest;
  const current=()=>isCurrentWorkspace(session)&&request===refreshRequest;
  const previous=state?.frames?.at(-1);
  const lastView=state?.view?.file;
  const titleFiles=()=>[viewNumber,compareNumber].map(n=>state?.frames.find(f=>f.number===n)?.titles?.file??'').join('|');
  const previousTitles=titleFiles();
  const hadSummary=Boolean(state?.summary);
  let snapshot;
  try{snapshot=await workspaceResult('',undefined,session);}
  catch(error){if(current())throw error;return;}
  if(!current())return;
  state=snapshot;
  if(state.summary&&(!hadSummary||['dataset-preview','advance'].includes(state.job.action)&&state.frames.at(-1)?.file!==previous?.file))renderPreview(state.summary);
  else if(!state.summary&&['dataset-preview','baseline','advance'].includes(state.job.action)&&['failed','cancelled','interrupted'].includes(state.job.status))
    $('preview-result').replaceChildren(el('p',state.job.phase));
  const latest=state.frames.at(-1);
  const mapChanged=redraw||latest?.file!==previous?.file||latest?.number!==previous?.number||state.view?.file!==lastView;
  if(mapChanged){
    if(redrawPreview&&latest?.file!==redrawPreview.source_file){redrawPreview=null;showRedrawNote('');}
    viewNumber=latest?.number??null;if(compareNumber===viewNumber)compareNumber=null;
  }
  if(mapChanged||titleFiles()!==previousTitles)await renderMaps();
  if(!current())return;
  renderState();
  if(['running','cancelling'].includes(state.job.status))
    timer=setTimeout(()=>{if(current())refresh().catch(e=>{if(isCurrentWorkspace(session))notify(e.message,true);});},1000);
}
function showRedrawNote(message){
  $('redraw-note').textContent=message;
  $('redraw-note').hidden=!message;
}
function validDisplay(){
  return [...$('display-fields').querySelectorAll('label:not([hidden]) input')].every(field=>field.reportValidity());
}
async function redrawMap(){
  if(!key||redrawPending||!validDisplay())return;
  redrawPreview=null;
  if(!jobBusy()){showRedrawNote('');return start('display');}
  const frame=state.frames.find(item=>item.number===viewNumber)??state.frames.at(-1);
  if(!frame||!config.concurrent_redraw)return;
  const session=workspaceSession;
  redrawPending=true;
  renderState();
  showRedrawNote(`Drawing from ${frame.number?`round ${frame.number}`:'the baseline'} while discovery continues…`);
  try{
    const result=await workspaceResult('redraw-preview',{display:readForm('display'),round:frame.number},session);
    if(!result||!isCurrentWorkspace(session))return;
    const viewed=state.frames.find(item=>item.number===viewNumber);
    if(viewed?.number!==result.number||viewed.file!==result.source_file){
      showRedrawNote('A newer map is available. Redraw again to use it.');
      return;
    }
    redrawPreview=result;
    await renderMaps();
    if(isCurrentWorkspace(session))showRedrawNote('Map redrawn. Discovery is unchanged.');
  }catch(error){
    if(isCurrentWorkspace(session)){showRedrawNote('');throw error;}
  }finally{
    if(isCurrentWorkspace(session)){redrawPending=false;renderState();}
  }
}
async function start(name,extra={}){
  if(!key||startingJob||['running','cancelling'].includes(state.job.status))return;
  const old=key, session=workspaceSession, body={...payload(),...extra};
  if(['advance','display'].includes(name)&&!validDisplay())return;
  if(name==='advance'){
    if(!$('analysis-n_epochs').reportValidity())return;
    if(!$('analysis-alpha').checkValidity())throw Error('Choose a question weight between 0 and 1.');
    const input=$('round-count');
    if(!input.checkValidity()||!input.value)throw Error('Choose between 1 and 20 rounds.');
    body.round_count=input.valueAsNumber;
    const increment=$('cluster-n_clusters_increment');
    if(increment&&!increment.disabled&&!increment.reportValidity())throw Error('Enter a non-negative whole-number cluster increment.');
  }
  if(name==='titles'){
    const input=$('title_representatives'), viewed=state.frames.find(f=>f.number===viewNumber);
    if(!viewed?.number||!viewed.clustered||!viewed.bank?.length)return;
    if(!input.checkValidity()||!input.value)throw Error('Choose between 1 and 20 representative documents.');
    body.round=viewNumber;body.representatives=input.valueAsNumber;
  }
  if(['advance','round','features'].includes(name)){
    for(const name of ['scoring_top_k','scoring_semantic_weight']){
      const input=$(`discovery-${name}`);
      if(input&&!input.disabled&&!input.reportValidity())return;
    }
  }
  notify('');
  startingJob=true;renderState();
  const batch=name==='advance'&&state.review?state.round_batch:null;
  renderJob({action:name,phase:'Starting…',round_count:batch?.count??body.round_count,
             round_index:(batch?.completed??0)+1},true);
  let result;
  try{result=await workspaceResult(name,body,session);}
  catch(e){startingJob=false;renderState();throw e;}
  startingJob=false;
  if(!result||!isCurrentWorkspace(session)){if(state)renderState();return;}
  renderJob(result.job);
  if(name==='advance'&&(!state.frames.length||result.id!==old))$('preview-result').replaceChildren(el('p','Applying filters to the new baseline…'));
  if(result.id!==old){
    activateWorkspace(result);
    resetWorkspaceViews();
    const nextSession=workspaceSession;
    await loadWorkspaces();
    if(!isCurrentWorkspace(nextSession))return;
  }
  if(name==='advance'&&result.id!==old)notify('New baseline started. Your previous run is still saved.');
  await refresh(name!=='titles');
}
function renderCredentials(){
  const p=credentialProvider(), state=credentials[p];
  const local=p==='ollama';
  $('key-source-row').hidden=local;
  $('api-key').value='';
  $('key-remember').checked=false;
  if(local){
    $('credential-note').replaceChildren();
    $('key-clear').hidden=true;
    credentialFields();
    return;
  }
  $('key-source').value=state.source;
  $('key-service').replaceChildren(...state.services.map(s=>new Option(s,s)));
  if(state.service)$('key-service').value=state.service;
  const available=[
    state.env_available?'Environment key available':null,
    state.keychain_available?'Keychain available':null,
    state.manual_available?'Session key set':null
  ].filter(Boolean);
  $('credential-note').replaceChildren(...(available.length?available:['No key sources detected']).map(label=>el('span',label)));
  $('key-clear').hidden=!state.manual_available;
  credentialFields();
}
function credentialFields(){
  const provider=credentialProvider(), local=provider==='ollama';
  $('key-manual-row').hidden=local||$('key-source').value!=='manual';
  $('key-service-row').hidden=local||$('key-source').value!=='keychain';
  $('key-remember').disabled=local||!credentials[provider].keychain_available;
}
let pickerFolder=null, pickerToken=0;
function openDatasetPicker(){
  selectionIntent++;
  pickerFolder=null;
  $('picker-path').value='~/Downloads';
  $('dataset-picker').showModal();
  return browseDataset('~/Downloads',{fallbackToHome:true});
}
async function startNewRun(){
  const intent=++selectionIntent;
  const picked=selectedDataset;
  const source=picked?.workspace.id??key;
  if(!source)return;
  const selector=$('workspace'), request=runListRequest;
  selector.disabled=true;
  try{
    const workspace=picked&&!picked.reused?picked.workspace:await get(api('new-run',source),{});
    if(await selectWorkspace(workspace.id,workspace,intent)){
      if(config.dataset_preview&&workspace.count>=4){
        if(workspace.class_count>1)$('colors').value='label';
        await start('dataset-preview');
      }else{
        notify(config.dataset_preview?'A 2D IMSTE preview needs at least four documents.':'New run ready. Click Next to begin.');
      }
    }
  }catch(error){if(intent===selectionIntent)throw error;}
  finally{if(request===runListRequest)selector.disabled=false;}
}
async function usePickedDataset(path){
  path=path?.trim();
  const browse=$('browse-dataset');
  if(!path||browse.disabled)return;
  $('dataset-picker').close();
  browse.disabled=true;
  const selector=$('workspace'), previousDisabled=selector.disabled, request=runListRequest;
  selector.disabled=true;
  const intent=++selectionIntent;
  try{
    notify('Checking the dataset and its saved results…',false,{setupProgress:true});
    const {workspace,reused}=await get('/api/dataset',{path});
    if(intent!==selectionIntent)return;
    selectedDataset={workspace,reused};
    notify('');
    await loadWorkspaces();
  }catch(error){if(intent===selectionIntent)throw error;}
  finally{
    browse.disabled=false;
    if(request===runListRequest)selector.disabled=previousDisabled;
  }
}
async function browseDataset(path,{fallbackToHome=false}={}){
  const token=++pickerToken;
  const status=$('picker-status'), files=$('picker-files');
  status.classList.remove('error');status.textContent='Reading folders…';
  $('picker-up').disabled=true;$('picker-open-folder').disabled=true;
  files.replaceChildren();
  try{
    const folder=await get('/api/dataset/browse',{path});
    if(token!==pickerToken||!$('dataset-picker').open)return;
    pickerFolder=folder;
    $('picker-path').value=folder.path;
    $('picker-up').disabled=!folder.parent;$('picker-open-folder').disabled=false;
    status.textContent=folder.truncated?'Showing the first 1,000 entries. Enter a path to jump to another folder.':
      folder.entries.length?'Open a folder to browse inside it, or choose an archive.':'No folders or dataset archives here. You can still open this folder to load its text files.';
    const rows=folder.entries.map(entry=>{
      const row=el('li'),button=el('button');
      button.type='button';
      button.dataset.icon=entry.kind==='folder'?'folder2-open':'file-earmark-zip';
      button.append(el('span',entry.name),el('small',entry.kind==='folder'?'Folder ›':entry.kind.toUpperCase()));
      button.onclick=entry.kind==='folder'?()=>browseDataset(entry.path):()=>usePickedDataset(entry.path).catch(e=>notify(e.message,true));
      row.append(button);return row;
    });
    files.replaceChildren(...rows);files.scrollTop=0;
  }catch(e){
    if(token!==pickerToken||!$('dataset-picker').open)return;
    if(fallbackToHome)return browseDataset(null);
    status.textContent=e.message;status.classList.add('error');
    $('picker-up').disabled=!pickerFolder?.parent;
    $('picker-open-folder').disabled=!$('picker-path').value.trim();
  }
}
function setupReaderRelease(){
  let start=null;
  $('maps').addEventListener('pointerdown',event=>{
    start=null;
    if(!event.isPrimary||event.button!==0||!readerPinned)return;
    // Only the plot surface counts; the modebar, legend and drag handles do not.
    const surface=event.target.closest('.nsewdrag');
    if(!surface)return;
    start={id:event.pointerId,x:event.clientX,y:event.clientY,
      area:surface.getBoundingClientRect(),version:pointClickVersion};
  },true);
  document.addEventListener('pointercancel',event=>{
    if(start?.id===event.pointerId)start=null;
  },true);
  document.addEventListener('pointerup',event=>{
    if(start?.id!==event.pointerId)return;
    const {x,y,area,version}=start;
    start=null;
    if(Math.hypot(event.clientX-x,event.clientY-y)>5||
      event.clientX<area.left||event.clientX>area.right||
      event.clientY<area.top||event.clientY>area.bottom)return;
    // Plotly emits a point click after pointerup. An empty click emits none.
    setTimeout(()=>{if(pointClickVersion===version)pinReader(false);},0);
  },true);
}
async function init(){
  config=await get('/api/config');
  const version=$('studio-version');
  version.textContent=config.version?`v${config.version}`:'';
  version.hidden=!config.version;
  credentials=await get('/api/credentials');
  setupReaderRelease();
  if(typeof ResizeObserver!=='undefined'){
    new ResizeObserver(([entry])=>document.documentElement.style.setProperty('--header-height',
      `${Math.ceil(entry.target.getBoundingClientRect().height)}px`)).observe($('app-header'));
    new ResizeObserver(([entry])=>$('app-header').style.setProperty('--studio-title-width',
      `${entry.contentRect.width}px`)).observe(document.querySelector('.brand'));
    const observer=new ResizeObserver(entries=>{for(const {target} of entries)
      if(target.data&&target.clientWidth>0&&!target.hidden)Plotly.Plots.resize(target).catch(()=>{});
    });
    observer.observe($('plot'));observer.observe($('comparison'));
  }
  for(const section of ['display','analysis','cluster','discovery'])for(const [k,v] of Object.entries(config.defaults[section]))
    if(!['profile','tier','allow_hosted','review_questions','title_representatives'].includes(k))$(`${section}-fields`).append(field(section,k,v));
  $('discovery-scoring_mode')?.addEventListener('change',syncScoringMode);
  $('analysis-reference_kind')?.addEventListener('change',syncScoringMode);
  syncScoringMode();
  $('display-method')?.addEventListener('change',syncDisplayMethod);
  syncDisplayMethod();
  $('cluster-algorithm').addEventListener('change',syncClusterMethod);
  syncClusterMethod();
  const progressDialog=$('job-details');
  const onProgressBackdrop=event=>{
    if(event.target!==progressDialog)return false;
    const {left,right,top,bottom}=progressDialog.getBoundingClientRect();
    return event.clientX<left||event.clientX>=right||event.clientY<top||event.clientY>=bottom;
  };
  let pressedProgressBackdrop=false;
  progressDialog.addEventListener('pointerdown',event=>{pressedProgressBackdrop=onProgressBackdrop(event);});
  progressDialog.addEventListener('click',event=>{
    if(pressedProgressBackdrop&&onProgressBackdrop(event))progressDialog.close();
    pressedProgressBackdrop=false;
  });
  action('job-info',()=>{
    pressedProgressBackdrop=false;
    renderJobDetails();
    progressDialog.showModal();
  });
  action('browse-dataset',()=>openDatasetPicker());
  action('picker-home',()=>browseDataset(null));
  action('picker-downloads',()=>browseDataset('~/Downloads'));
  action('picker-up',()=>browseDataset(pickerFolder?.parent));
  action('picker-open-folder',()=>usePickedDataset($('picker-path').value));
  action('picker-cancel',()=>$('dataset-picker').close());
  $('dataset-picker').addEventListener('close',()=>{pickerToken++;});
  $('picker-path').oninput=()=>{$('picker-open-folder').disabled=!$('picker-path').value.trim();};
  $('picker-path-form').onsubmit=event=>{event.preventDefault();browseDataset($('picker-path').value);};
  $('document-limit-mode').onchange=applyDocumentLimit;
  $('workspace').onchange=({target})=>{
    const selected=target.value;
    target.value='';
    (selected===NEW_RUN?startNewRun():selectWorkspace(selected)).catch(e=>notify(e.message,true));
  };
  action('open-setup',showSetup);
  $('run-location').onchange=()=>changeModel(true);
  $('online-provider').onchange=()=>changeModel(true);
  $('tier').onchange=()=>changeModel(false);
  $('frame').onchange=()=>{viewNumber=+$('frame').value;renderState();renderMaps().catch(e=>notify(e.message,true));};
  $('compare').onchange=()=>{compareNumber=$('compare').value===''?null:+$('compare').value;renderMaps().catch(e=>notify(e.message,true));};
  $('colors').onchange=()=>renderMaps().catch(e=>notify(e.message,true));
  const paletteSelect=$('color-palette'), savedPalette=localStorage.getItem('sfd-color-palette');
  if(Object.hasOwn(palettes,savedPalette))paletteSelect.value=savedPalette;
  paletteSelect.onchange=()=>{
    localStorage.setItem('sfd-color-palette',paletteSelect.value);
    renderMaps().catch(e=>notify(e.message,true));
  };
  $('key-source').onchange=credentialFields;
  $('credential-provider').onchange=renderCredentials;
  let preset=null;
  try{preset=JSON.parse(localStorage.getItem('sfd-model-preset'));}catch{}
  if(preset&&Object.hasOwn(config.presets,preset.profile)&&Object.hasOwn(config.presets[preset.profile],preset.tier)){
    preferredPreset=true;setModelPreset(preset.profile,preset.tier);
  }else syncModel({credentialsChanged:true});
  action('key-save',async()=>{
    const provider=credentialProvider();
    if(provider==='ollama')return;
    const entered=$('api-key').value;$('api-key').value='';
    credentials=await get('/api/credentials',{provider,source:$('key-source').value,
      service:$('key-service').value,key:entered,remember:$('key-remember').checked});
    if(credentialProvider()===provider){renderCredentials();notify('Credential source saved.');}
  });
  action('key-clear',async()=>{
    const provider=credentialProvider();
    if(provider==='ollama')return;
    credentials=await get('/api/credentials',{provider,source:'environment',clear:true});
    renderCredentials();notify('Session key cleared.');
  });
  action('estimate',async()=>{
    const e=await workspaceResult('estimate',readForm('discovery'));
    if(e)$('estimate-result').textContent=e.pair_budget!==undefined?
      `Up to ${e.pair_budget.toLocaleString()} pairs before cache reuse; candidates are ranked during scoring.`:`${e.cached} cached · ${e.new} new pairs across ${e.unique_inputs} unique texts.`;
  });
  const previewFilters=async()=>{
    const result=await workspaceResult('preview',readForm('filters'));
    if(result)renderPreview(result);
  };
  action('preview',previewFilters);
  action('reset',()=>{copyForm('filters',config.defaults.filters);return previewFilters();});
  for(const cmd of ['advance','titles'])action(cmd,()=>start(cmd));
  action('display',redrawMap);
  action('cancel',async()=>{if(await workspaceResult('cancel',{}))await refresh(false);});
  const outline=localStorage.getItem('sfd-marker-outline');
  if(['none','white','black'].includes(outline))$('marker-outline').value=outline;
  $('marker-outline').addEventListener('change',applyMarkerOutline);
  initMapSlider('dot-size',applyMarkerSizing);
  initMapSlider('dot-contrast',applyMarkerSizing,1);
  initMapSlider('dot-transparency',applyMarkerTransparency);
  showMarkerSizing();
  showMarkerTransparency();
  $('discovery-question_cap').addEventListener('change',()=>{
    if(state?.review&&!['running','cancelling'].includes(state.job.status))renderBank(false);
  });
  $('doc-sort').addEventListener('change',renderDocumentScores);

  action('add-question',()=>openQuestionEditor());
  action('add-class-questions',()=>$('class-question-dialog').showModal());
  action('class-question-cancel',()=>$('class-question-dialog').close());
  $('class-question-form').onsubmit=event=>{
    event.preventDefault();
    const count=$('class-question-count');
    if(!count.reportValidity())return;
    if(currentProvider()!=='ollama'&&!$('allow_hosted').checked){
      notify('Allow online model calls in Setup before generating class questions.',true);
      $('class-question-dialog').close();return;
    }
    $('class-question-dialog').close();
    $('bank-card').open=true;
    start('class-questions',{questions_per_class:count.valueAsNumber}).catch(e=>notify(e.message,true));
  };
  $('folder_labels').addEventListener('change',()=>{if(state)renderState();});
  action('edit-rewrite',rewriteDraft);
  action('edit-cancel',()=>$('editor').close());
  $('editor').addEventListener('close',()=>{editorVersion++;});
  $('edit-form').onsubmit=async event=>{
    event.preventDefault();
    if($('edit-save').disabled)return;
    const opening=editorVersion, id=editId;
    $('edit-save').disabled=true;$('edit-rewrite').disabled=true;
    try{
      await reviewAction(id,id?'edit':'add',{text:$('edit-text').value,decision_rule:$('edit-rule').value});
      if(opening===editorVersion){
        $('editor').close();$('bank-card').open=true;
        const latest=state.frames.at(-1)?.number;
        if(!id&&latest!==undefined&&viewNumber!==latest){
          viewNumber=latest;if(compareNumber===latest)compareNumber=null;
          renderState();await renderMaps();
        }
      }
    }catch(e){if(opening===editorVersion)editorNote(e.message,true);}
    finally{if(opening===editorVersion){$('edit-save').disabled=false;$('edit-rewrite').disabled=false;}}
  };
  const saved=new URLSearchParams(location.search).get('workspace');
  if(saved&&/^[a-f0-9]{32}$/.test(saved))await selectWorkspace(saved);
  else await loadWorkspaces();
}
init().catch(e=>notify(e.message,true));
