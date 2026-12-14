"use strict";
const $ = id => document.getElementById(id);
const all = q => [...document.querySelectorAll(q)];
const icon = name => '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">'+icons[name]+'</svg>';
all('[data-i]').forEach(el => el.outerHTML=icon(el.dataset.i));
const defaults={width_mm:99.84,size:512,gap_mm:3.2,stroke_mm:.5,feature_mm:3,kappa:2.5,rho_lo:.02,rho_hi:.12,invert:false};
let calibration={...defaults}, file, reference, data, active, timer, revision=0;
const modes = [
  ['Monarch.png','Monarch','drawing',90],
  ['Faded.png','Faded drawing','restore',127],
  ['Coffee.jpg','Coffee','edges',70],
  ['City.png','City blocks','evaluate',127],
  ['Orbit.png','Orbit','evaluate',127]
];
const views = {
  ink:['Ink mask','Black pixels represent raised marks. White pixels remain flat.'],
  skeleton:['Skeleton','The purple centerlines are one pixel wide. Red marks identify loose endpoints.'],
  stroke:['Stroke width','Colors show relative width along centerlines. Dark violet marks the thinnest strokes and yellow the widest.'],
  components:['Components','Each color identifies a connected region. Red boxes mark regions below the minimum area.'],
  gaps:['Gap midlines','Red marks gap samples below the minimum distance. Green marks the remaining measured gaps.'],
  histogram:['Gray histogram','Intensity runs from black (0) to white (255). Bar heights show log pixel counts. The red band covers levels 40–215.']
};
const metrics = {
  spacing:['Spacing','MoveHorizontal','gaps',(m,c)=>m.narrow_gaps+' of '+m.gap_samples+' gap samples fall below '+c.gap_mm+' mm. The penalty divides violations by '+m.skeleton_px+' ink skeleton pixels. Increase separation or remove close parallel lines.'],
  stroke:['Stroke','Pencil','stroke',(m,c)=>'Median width is '+m.median_mm.toFixed(3)+' mm. The minimum is '+c.stroke_mm+' mm. Width variation is '+(m.width_cv*100).toFixed(1)+'%. Use consistent lines at or above the minimum.'],
  closure:['Closure','CircleDashed','skeleton',m=>m.endpoints+' loose ends across '+m.skeleton_px+' skeleton pixels. Close unintentional breaks, checking that deliberate endpoints remain.'],
  feature:['Feature','Shapes','components',(m,c)=>m.small+' of '+m.components+' components are smaller than '+(c.feature_mm**2).toFixed(2)+' mm². The score measures the share of ink in larger marks. Enlarge small symbols or remove specks.'],
  clutter:['Clutter','Layers','ink',(m,c)=>'Ink covers '+(m.coverage*100).toFixed(2)+'% of the image. The target is '+(c.rho_lo*100).toFixed(1)+'–'+(c.rho_hi*100).toFixed(1)+'%. Adjust line thickness or simplify dense textures.'],
  binarity:['Binarity','Contrast','histogram',(m,c)=>(m.midgray*100).toFixed(2)+'% of pixels fall in the mid-gray band. The penalty multiplies this fraction by '+c.kappa+'. Binarize to remove gray shading.']
};
function warning(message){
  $('warning').hidden=!message;
  $('warning').textContent=message||'';
}
function save(url,ext) {
  const link=document.createElement('a');
  link.href=url;
  link.download=file.name.replace(/\.[^.]*$/,'')+'-'+ext;
  link.click();
}
function menu(button,list){
  $(button).onclick=()=>{
    const open=$(list).hidden;
    closeMenus();
    $(list).hidden=!open;
    $(button).setAttribute('aria-expanded',String(open));
  };
}
function closeMenus(){
  all('.menu').forEach(el=>el.hidden=true);
  all('[aria-expanded]').forEach(el=>el.setAttribute('aria-expanded','false'));
}
menu('examples','samples');
menu('download','exports');
document.addEventListener('click',e=>{if(!e.target.closest('.relative'))closeMenus()});
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeMenus()});

function modal(title,html,wide=false) {
  $('title').textContent=title;
  $('modal').classList.toggle('wide',wide);
  $('content').innerHTML=html;
  if(!$('modal').open)$('modal').showModal();
  $('modal').scrollTop=0;
}
$('close').onclick=()=>$('modal').close();
$('modal').onclose=()=>{
  if($('content').contains($('stage')))$('viewport').prepend($('stage'));
  $('content').replaceChildren();
};
$('modal').onclick=e=>{if(e.target===$('modal')){
  const box=e.target.getBoundingClientRect();
  if(e.clientX<box.left||e.clientX>box.right||e.clientY<box.top||e.clientY>box.bottom)e.target.close();
}};
$('expand').onclick=()=>{
  modal(file?.name||'Preview','',true);
  $('content').append($('stage'));
};
$('guide').onclick=()=>modal('Method guide',$('help').innerHTML);
$('calibrate').onclick=()=>{
  modal('Physical calibration',$('settings').innerHTML);
  const fields=$('form').elements;
  function fill(cfg){
    for(const [name,value] of Object.entries(cfg)){
      if(name==='invert')fields[name].checked=value;
      else fields[name].value=name.startsWith('rho')? +(value*100).toFixed(6):value;
    }
    fields.rho_hi.setCustomValidity('');
  }
  fill(calibration);
  $('defaults').onclick=()=>fill(defaults);
  $('form').oninput=()=>fields.rho_hi.setCustomValidity('');
  $('form').onsubmit=e=>{
    e.preventDefault();
    if(+fields.rho_lo.value>=+fields.rho_hi.value){
      fields.rho_hi.setCustomValidity('Maximum must exceed minimum ink coverage.');
      fields.rho_hi.reportValidity();return;
    }
    for(const key in defaults)calibration[key]=key==='invert'?fields[key].checked:+fields[key].value/(key.startsWith('rho')?100:1);
    $('modal').close();schedule();
  };
};
function detail(key,metric){
  if(!data)return;
  const [title,description]=views[key], report=data.report;
  const caption=metric?metric[3](report.measurements,report.settings):'';
  modal(metric?metric[0]+' · '+report.scores[metric[0].toLowerCase()].toFixed(4):title,
    '<img class="dialogImage" src="'+data.images[key]+'" alt="'+title+'"><p>'+description+'</p>'+
    (caption?'<p>'+caption+'</p>':'')+'<button id="downloadView">'+icon('Download')+'Download PNG</button>');
  $('downloadView').onclick=()=>save(data.images[key],key+'.png');
}
for(const [key,value] of Object.entries(metrics)){
  const [label,symbol,view]=value;
  const row=document.createElement('button');
  row.className='metric';
  row.innerHTML=icon(symbol)+'<span>'+label+'</span><span class="bar"><span id="bar-'+key+'"></span></span><b id="n-'+key+'">–</b>'+icon('ChevronRight');
  row.onclick=()=>detail(view,value);
  $('metrics').append(row);
}
for(const [key,[title]] of Object.entries(views)){
  const tile=document.createElement('button');
  tile.className='tile';tile.innerHTML='<img id="img-'+key+'" alt="">'+title;
  tile.onclick=()=>detail(key);$('tiles').append(tile);
}
function render(result){
  data=result;
  const r=result.report,m=r.measurements;
  if(r.auto_threshold!==undefined)$('thValue').value='Auto '+r.auto_threshold;
  $('repair').hidden=!r.line_art_baseline;
  if(r.line_art_baseline){
    $('baselineScore').textContent='· Line art TRS '+r.line_art_baseline.trs.toFixed(2);
  }
  compareSource();
  $('tactile').src=result.images.ink;
  $('filename').textContent=file.name;
  $('filename').title=file.name+' · '+r.source_size.join(' × ')+' px';
  $('score').textContent=r.trs.toFixed(2);
  $('score').title=r.trs.toFixed(6);
  $('arc').style.strokeDasharray=(100*r.trs)+' 100';
  $('summary').textContent='Mean of six metrics'+(r.ssim==null?'':' · SSIM '+r.ssim.toFixed(3));
  $('size').textContent=m.width+' × '+m.height+' px   ·   '+m.mm_per_px.toFixed(4)+' mm/px';
  for(const key in metrics){
    const val=r.scores[key];$('n-'+key).textContent=val.toFixed(2);
    $('bar-'+key).style.width=val*100+'%';
  }
  for(const key in views)$('img-'+key).src=result.images[key];
  $('download').disabled=false;
  warning(r.warning);
}
function payload(){
  const fd=new FormData();
  fd.append('image',file);
  if(reference)fd.append('reference',reference);
  fd.append('settings',JSON.stringify({...calibration,threshold:+$('threshold').value,line_px:+$('line').value,mode:$('mode').value}));
  return fd;
}
function refreshControls(){
  $('thLabel').textContent=$('mode').value==='restore'?'Sensitivity':'Threshold';
  $('line').disabled=['evaluate','binary'].includes($('mode').value);
  $('threshold').disabled=$('mode').value==='otsu';
  $('thValue').value=$('threshold').disabled?'Auto':$('threshold').value;
  $('lineValue').value=$('line').disabled?'Auto':$('line').value+' px';
  for(const id of ['threshold','line']){
    const el=$(id);el.style.setProperty('--value',100*(el.value-el.min)/(el.max-el.min)+'%');
  }
}
function schedule(delay=0){
  refreshControls();
  if(!file)return;
  clearTimeout(timer);active?.abort();
  const id=++revision;
  $('loading').hidden=false;
  $('download').disabled=true;
  timer=setTimeout(async()=>{
    active=new AbortController();
    try{
      const res=await fetch('/analyze',{method:'POST',body:payload(),signal:active.signal});
      const json=await res.json();
      if(!res.ok)throw Error(json.error||'Unable to analyze image.');
      if(id===revision)render(json);
    }catch(err){
      if(id!==revision)return;
      if(reference){
        setReference(null);
        schedule();
        $('warning').dataset.flash=err.message+' Reference removed.';
      }else{
        warning(err.message+' Upload a valid image to continue.');
        data=null;$('repair').hidden=true;
        all('.stage img,.tile img').forEach(img=>img.removeAttribute('src'));
        $('filename').textContent=file.name;
        $('score').textContent='–';$('arc').style.strokeDasharray='0 100';
        $('size').textContent='';$('summary').textContent='No result';
        for(const k in metrics){$('n-'+k).textContent='–';$('bar-'+k).style.width=0}
      }
    }finally{
      if(id===revision){
        $('loading').hidden=true;
        if(data&&$('warning').dataset.flash){warning($('warning').dataset.flash);delete $('warning').dataset.flash}
      }
    }
  },delay);
}
function setReference(value){
  reference=value;
  $('reference').innerHTML=icon(reference?'X':'Plus')+(reference?'Remove SSIM reference':'Add SSIM reference');
  $('reference').title=reference?.name||'';
}
$('reference').onclick=()=>{if(reference){setReference(null);schedule()}else $('refFile').click()};
$('refFile').onchange=e=>{
  if(e.target.files[0]){setReference(e.target.files[0]);schedule()}
  e.target.value='';
};
function compareSource(){
  if(!data)return;
  const old=$('stage').dataset.tab==='compare' && $('compareLine').checked && !!data.images.baseline;
  $('original').src=old?data.images.baseline:data.images.source;
  $('original').alt=old?'Line art baseline at threshold 127':'Source image';
  document.querySelector('.before').textContent=old?'Line art':'Original';
  document.querySelector('.after').textContent=data.images.baseline?'Scan repair':'Tactile';
  $('split').setAttribute('aria-label',old?'Line art image percentage':'Original image percentage');
}
$('compareLine').onchange=()=>tab('compare');
function tab(name){
  $('stage').dataset.tab=name;
  compareSource();
  all('button[data-tab]').forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.tab===name)));
}
all('button[data-tab]').forEach(btn=>btn.onclick=()=>tab(btn.dataset.tab));
$('split').oninput=()=>document.documentElement.style.setProperty('--split',$('split').value+'%');
$('mode').onchange=()=>{
  $('compareLine').checked=false;
  if($('mode').value==='restore')$('threshold').value=127;
  schedule();
};
$('threshold').oninput=$('line').oninput=()=>schedule(130);
function openFile(value,mode='edges',threshold=100){
  if(!value)return;
  $('compareLine').checked=false;
  file=value; setReference(null); tab('compare');closeMenus();
  $('mode').value=mode;$('threshold').value=threshold;$('line').value=3;
  $('split').value=50;$('split').oninput();schedule();
}
$('upload').onclick=()=>$('file').click();
$('file').onchange=e=>{openFile(e.target.files[0]);e.target.value=''};
window.ondragover=e=>{e.preventDefault();if(!$('modal').open)document.body.classList.add('drag')};
window.ondragleave=e=>{if(!e.relatedTarget)document.body.classList.remove('drag')};
window.ondrop=e=>{
  e.preventDefault();document.body.classList.remove('drag');
  if(!$('modal').open)openFile(e.dataTransfer.files[0]);
};
for(const [name,label,mode,threshold] of modes){
  const sample=document.createElement('button'), url='/example/'+name;
  sample.innerHTML='<img src="'+url+'" alt="">'+label;
  sample.onclick=async()=>{
    closeMenus();
    try{
      const res=await fetch(url);
      if(!res.ok)throw Error('Cannot load this example.');
      const blob=await res.blob();
      openFile(new File([blob],name,{type:blob.type}),mode,threshold);
    }catch(err){warning(err.message)}
  };
  $('samples').append(sample);
}
all('[data-export]').forEach(el=>el.onclick=async()=>{
  closeMenus();if(!data)return;
  if(el.dataset.export==='ink')return save(data.images.ink,'tactile.png');
  const id=revision;
  try{
    let blob;
    if(el.dataset.export==='json')blob=new Blob([JSON.stringify(data.report,null,2)],{type:'application/json'});
    else{
      const res=await fetch('/export',{method:'POST',body:payload()});
      if(!res.ok)throw Error('Could not export. Try again.');
      blob=await res.blob();
    }
    if(id!==revision)return;
    const url=URL.createObjectURL(blob);
    save(url,'analysis.'+el.dataset.export);
    setTimeout(()=>URL.revokeObjectURL(url),5000);
  }catch(err){warning(err.message)}
});
if(location.hash==='#repair')$('samples').children[1].click();
else $('samples').firstChild.click();
