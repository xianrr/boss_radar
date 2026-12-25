const $ = (id) => document.getElementById(id);
const categoryNames = {self: '自己', leader: '领导', colleague: '同事', other: '其他', unknown: '未知'};
const motionNames = {approaching:'接近', receding:'远离', stable:'稳定'};
const eventNames = {appeared:'出现', disappeared:'消失'};

function formatOffset(value) {
  if(value==null)return '—';
  if(value===0)return '0%';
  return (value<0?'左':'右')+Math.abs(value).toFixed(1)+'%';
}
let people = [];
let lastEvent = 0;
let eventCursorReady = false;
let loadedSettings = false;
let currentTracks = [];
let savedMasks = [];
let draftMasks = null;
let maskDrag = null;
const overlay = $('video-overlay');
const pulseUntil = new Map();
let pulseTimer;
let audioDevicesKey = '';
let audioSave = Promise.resolve();

async function api(path, method='GET', body=null) {
  const options = {method};
  if (body instanceof FormData) options.body = body;
  else if (body !== null) {options.headers = {'Content-Type': 'application/json'}; options.body = JSON.stringify(body);}
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `请求失败 ${res.status}`);
  return data;
}
function toast(message) { const el=$('toast'); (document.querySelector('dialog[open]')||document.body).append(el); el.textContent=message; el.style.display='block'; clearTimeout(el.timer); el.timer=setTimeout(()=>el.style.display='none',4000); }
function action(fn) { return async (e)=>{if(e) e.preventDefault(); try {await fn(e);} catch(err){toast(err.message);} }; }

function trackName(track) {
  return track.candidate ? '疑似 '+track.candidate : track.name;
}

function radar(tracks) {
  currentTracks = tracks;
  drawRadar();
  const pills=tracks.map(t=>{
    const el=document.createElement('span');
    el.className=`track-pill ${t.category}`;
    el.textContent=`${trackName(t)} · ${formatOffset(t.offset_pct)} · ${t.zone} · 接近度 ${Math.round(t.proximity*100)}`;
    if(t.muted){
      el.classList.add('muted');
      el.textContent+=' · 已屏蔽';
    }
    return el;
  });
  $('track-list').replaceChildren(...(pills.length?pills:[document.createTextNode('暂无目标')]));
  renderDistanceScale(tracks);
}

function drawAlertTriangles(ctx,x,y) {
  ctx.save();
  ctx.fillStyle='#ff4141';
  ctx.beginPath();
  for(const [dx,dy] of [[0,-1],[1,0],[0,1],[-1,0]]){
    const baseX=x+dx*26, baseY=y+dy*26;
    ctx.moveTo(x+dx*17,y+dy*17);
    ctx.lineTo(baseX-dy*6,baseY+dx*6);
    ctx.lineTo(baseX+dy*6,baseY-dx*6);
    ctx.closePath();
  }
  ctx.fill();
  ctx.restore();
}

function drawRadar() {
  const now=performance.now();
  for(const [id,until] of pulseUntil){
    if(now>=until || !currentTracks.some(t=>t.id===id && !t.muted))pulseUntil.delete(id);
  }
  if(pulseUntil.size && !pulseTimer){
    pulseTimer=setTimeout(()=>{pulseTimer=null;drawRadar();},100);
  }
  const c=$('radar'), ctx=c.getContext('2d'), w=c.width, h=c.height;
  ctx.clearRect(0,0,w,h); ctx.lineWidth=1;
  const center={x:w/2,y:18};
  const far=Number($('far-boundary').value), near=Number($('near-boundary').value);
  const outer=400, span=outer-40;
  const middle=outer-far*span, inner=outer-near*span;
  [[outer,'#244149'],[middle,'#1d5552'],[inner,'#68452f']].forEach(([r,color])=>{
    ctx.beginPath();ctx.arc(center.x,center.y,r,0,Math.PI);ctx.closePath();ctx.fillStyle=color;ctx.fill();
    ctx.strokeStyle='#5b8586';ctx.stroke();
  });
  [-0.8,0,0.8].forEach(a=>{ctx.beginPath();ctx.moveTo(center.x,center.y);ctx.lineTo(center.x+outer*Math.sin(a),center.y+outer*Math.cos(a));ctx.strokeStyle='#4a7578';ctx.stroke();});
  ctx.fillStyle='#c9dcda';ctx.font='13px sans-serif';
  ctx.fillText('近',16,center.y+inner*0.7);ctx.fillText('中',16,center.y+(inner+middle)/2);ctx.fillText('远',16,center.y+(middle+outer)/2);
  ctx.fillStyle='#62ddae';ctx.beginPath();ctx.arc(center.x,center.y+8,8,0,Math.PI*2);ctx.fill();
  ctx.fillStyle='#a3c4c5';ctx.fillText('镜头',center.x+13,center.y+12);
  for(const t of currentTracks){
    const r=outer-Math.max(0,Math.min(1,t.proximity))*span;
    const angle=(t.x-0.5)*1.6;
    const x=center.x+r*Math.sin(angle), y=center.y+r*Math.cos(angle);
    ctx.fillStyle=t.category==='leader'?'#ffae72':t.category==='unknown'?'#d1d9a0':'#5bdbad';
    const remaining=(pulseUntil.get(t.id)??0)-now;
    const bright=remaining>0 && remaining%600>300;
    ctx.save();
    ctx.globalAlpha=remaining>0 && !bright ? 0.35 : 1;
    ctx.shadowColor=ctx.fillStyle;
    ctx.shadowBlur=bright?28:12;
    ctx.beginPath();
    ctx.arc(x,y,bright?14:10,0,Math.PI*2);
    ctx.fill();
    ctx.restore();
    if(bright)drawAlertTriangles(ctx,x,y);
    ctx.fillStyle='#e8f2f2';
    ctx.font='13px sans-serif';
    const labelX=x+(remaining>0?32:15);
    ctx.fillText(trackName(t),labelX,y+5,w-labelX-4);
  }
}

function renderDistanceScale(tracks=currentTracks) {
  const far=Number($('far-boundary').value), near=Number($('near-boundary').value);
  $('far-band').style.width=`${far*100}%`;
  $('middle-band').style.width=`${(near-far)*100}%`;
  $('near-band').style.width=`${(1-near)*100}%`;
  $('far-value').textContent=`${Math.round(far*100)} / 100`;
  $('near-value').textContent=`${Math.round(near*100)} / 100`;
  const closest=tracks.reduce((best,t)=>!best||t.proximity>best.proximity?t:best,null);
  $('distance-marker').style.display=closest?'block':'none';
  if(closest){$('distance-marker').style.left=`${closest.proximity*100}%`;}
  const zone=closest?.proximity>=near?'近':closest?.proximity>=far?'中':'远';
  $('distance-current').textContent=closest?`当前最近目标：${trackName(closest)} · 接近度 ${Math.round(closest.proximity*100)} / 100 · ${zone}区`:'等待检测目标';
}

function drawTargetBox(ctx, box, color) {
  const [x1,y1,x2,y2]=box;
  const w=x2-x1,h=y2-y1;
  if(w<=0||h<=0)return;
  ctx.save();
  ctx.strokeStyle=color;
  ctx.lineWidth=2.4;
  const corner=Math.min(11,w/5,h/5);
  const halfBar=Math.min(6,w/9,h/9);
  const stem=Math.min(5,w/6,h/6);
  ctx.beginPath();
  for(const [x,sx] of [[x1,1],[x2,-1]]){
    for(const [y,sy] of [[y1,1],[y2,-1]]){
      ctx.moveTo(x,y+sy*corner);
      ctx.lineTo(x,y);
      ctx.lineTo(x+sx*corner,y);
    }
  }
  // Each edge runs clockwise, so the inward normal is (-dy, dx).
  const edges=[[x1,y1,1,0,w],[x2,y1,0,1,h],[x2,y2,-1,0,w],[x1,y2,0,-1,h]];
  for(const [x,y,dx,dy,length] of edges){
    const mx=x+dx*length/2, my=y+dy*length/2;
    ctx.moveTo(mx-dx*halfBar,my-dy*halfBar);
    ctx.lineTo(mx+dx*halfBar,my+dy*halfBar);
    ctx.moveTo(mx,my);
    ctx.lineTo(mx-dy*stem,my+dx*stem);
  }
  ctx.stroke();
  ctx.lineWidth=1;
  ctx.setLineDash([5,3]);
  ctx.beginPath();
  for(const [x,y,dx,dy,length] of edges){
    for(const [start,end] of [[corner,length/2-halfBar],[length/2+halfBar,length-corner]]){
      ctx.moveTo(x+dx*start,y+dy*start);
      ctx.lineTo(x+dx*end,y+dy*end);
    }
  }
  ctx.stroke();
  ctx.restore();
}

function maskRect(start,end) {
  return [Math.min(start.x,end.x),Math.min(start.y,end.y),
          Math.max(start.x,end.x),Math.max(start.y,end.y)];
}

function maskPoint(event) {
  const bounds=overlay.getBoundingClientRect();
  const clamp=value=>Math.min(1,Math.max(0,value));
  return {x:clamp((event.clientX-bounds.left)/bounds.width),
          y:clamp((event.clientY-bounds.top)/bounds.height)};
}

function drawMasks(ctx) {
  const regions=maskDrag?[...draftMasks,maskRect(maskDrag.start,maskDrag.end)]:draftMasks;
  ctx.save();
  ctx.font='bold 14px sans-serif';
  ctx.textAlign='center';
  regions.forEach(([left,top,right,bottom],index)=>{
    const x=left*overlay.width, y=top*overlay.height;
    const w=(right-left)*overlay.width, h=(bottom-top)*overlay.height;
    ctx.fillStyle='rgba(255,184,65,.22)';
    ctx.fillRect(x,y,w,h);
    ctx.strokeStyle='#ffc15a';
    ctx.lineWidth=2;
    ctx.strokeRect(x,y,w,h);
    ctx.fillStyle='#ffc15a';
    ctx.fillRect(x,y,26,23);
    ctx.fillStyle='#14232b';
    ctx.fillText(String(index+1),x+13,y+16);
  });
  ctx.restore();
}

function updateMaskEditor() {
  const editing=draftMasks!==null;
  overlay.classList.toggle('editing',editing);
  $('mask-actions').hidden=!editing;
  $('mask-help').hidden=!editing;
  $('mask-edit').hidden=editing;
  $('camera-save').disabled=editing;
  $('mask-count').textContent=(draftMasks||savedMasks).length+' 个屏蔽区';
  $('mask-undo').disabled=$('mask-clear').disabled=!draftMasks?.length;
  drawVideoOverlay(currentTracks,$('video').hasAttribute('data-ready'));
}

$('mask-edit').onclick=action(()=>{
  if(!$('video').hasAttribute('data-ready'))throw new Error('请先启动摄像头');
  draftMasks=savedMasks.slice();
  updateMaskEditor();
});
$('mask-undo').onclick=()=>{draftMasks.pop();updateMaskEditor();};
$('mask-clear').onclick=()=>{draftMasks=[];updateMaskEditor();};
$('mask-cancel').onclick=()=>{draftMasks=null;maskDrag=null;updateMaskEditor();};
$('mask-save').onclick=action(async()=>{
  const result=await api('/api/camera/mute-zones','PUT',draftMasks);
  savedMasks=result.mute_zones;
  draftMasks=null;
  maskDrag=null;
  updateMaskEditor();
  toast('提醒屏蔽区已保存');
});
overlay.onpointerdown=event=>{
  if(!draftMasks||event.button!==0||maskDrag)return;
  const start=maskPoint(event);
  const index=draftMasks.findLastIndex(([x,y])=>start.x>=x && start.y>=y &&
    (start.x-x)*overlay.width<=26 && (start.y-y)*overlay.height<=23);
  if(index>=0){
    draftMasks.splice(index,1);
    updateMaskEditor();
    return;
  }
  if(draftMasks.length>=12){toast('最多设置 12 个屏蔽区');return;}
  overlay.setPointerCapture(event.pointerId);
  maskDrag={start,end:start,id:event.pointerId};
};
overlay.onpointermove=event=>{
  if(maskDrag?.id!==event.pointerId)return;
  maskDrag.end=maskPoint(event);
  drawVideoOverlay(currentTracks,true);
};
overlay.onpointerup=event=>{
  if(maskDrag?.id!==event.pointerId)return;
  const rect=maskRect(maskDrag.start,maskPoint(event));
  maskDrag=null;
  if((rect[2]-rect[0])*overlay.width>=8 && (rect[3]-rect[1])*overlay.height>=8)
    draftMasks.push(rect);
  updateMaskEditor();
};
overlay.onpointercancel=()=>{maskDrag=null;updateMaskEditor();};

function drawVideoOverlay(tracks, ready) {
  const c=$('video-overlay'),ctx=c.getContext('2d');
  ctx.clearRect(0,0,c.width,c.height);
  if(!ready)return;
  if(draftMasks){drawMasks(ctx);return;}
  for(const t of tracks){
    for(const [box,color] of [[t.body_box,'#65df9f'],[t.head_box,'#69caff']]){
      if(!box)continue;
      drawTargetBox(ctx,box,color);
    }
    const box=t.head_box||t.body_box;
    if(!box)continue;
    const label=(trackName(t)||'未知')+(t.muted?' · 已屏蔽':'');
    ctx.font='15px sans-serif';
    const width=Math.min(220,ctx.measureText(label).width+14);
    const x=Math.max(0,Math.min(c.width-width,box[0]));
    const y=box[1]>=24?box[1]-24:box[1]+3;
    ctx.fillStyle='rgba(5,22,27,.88)';ctx.fillRect(x,y,width,22);
    ctx.fillStyle=t.name==='未知'?'#ffe9ac':'#e9fcf4';ctx.fillText(label,x+7,y+16,width-14);
  }
}

function setSettings(s) {
  $('mirror').checked=s.mirror;
  for(const key of ['self','leader','colleague','unknown','other']) $(key+'-alert').value=s[key+'_alert'];
  $('far-boundary').value=s.far_boundary;$('near-boundary').value=s.near_boundary;
  renderDistanceScale();
  $('audio-mode').value=s.audio_mode;
  $('volume').value=s.volume;
  for(const level of ['soft','urgent']){
    const file=s['audio_'+level+'_file'];
    const label=s['audio_'+level+'_label'] || (file===level+'.wav'?'内置提示音':'自定义 · '+file.slice(0,8));
    $(level+'-label').textContent='当前：'+label;
  }
}
async function loadCameras(configuredId='') {
  const items=await api('/api/cameras'); const select=$('camera-device');
  const chosen=select.value || configuredId;
  select.replaceChildren(new Option('请选择摄像头',''));
  items.forEach(d=>select.add(new Option(`${d.name} · ${d.id}`, d.id)));
  if(chosen && !items.some(d=>d.id===chosen)) select.add(new Option(`设备未连接 · ${chosen}`,chosen));
  select.value=chosen;
}
function renderAudioDevices(items, savedName) {
  const select=$('audio-device');
  const name=select.value || savedName;
  const key=JSON.stringify([items,name]);
  if(key===audioDevicesKey)return;
  audioDevicesKey=key;
  select.replaceChildren(new Option('请选择设备',''));
  for(const device of items)select.add(new Option(device.name,device.name));
  if(name && !items.some(d=>d.name===name))select.add(new Option(name+' · 未连接',name));
  select.value=name;
}
function saveAudio(){
  const body={audio_mode:$('audio-mode').value,volume:Number($('volume').value)};
  if($('audio-device').value)body.audio_device_name=$('audio-device').value;
  audioSave=audioSave.catch(()=>{}).then(()=>api('/api/settings','PATCH',body));
  return audioSave;
}
async function refreshCounts(){
  const counts=await api('/api/people/summary');
  $('people-count').textContent=counts.people+' 人';
  $('face-count').textContent=counts.faces+' 张';
  $('body-only-count').hidden=!counts.body_only;
  $('body-only-count').textContent='另有 '+counts.body_only+' 条仅人体';
}

for(const key of ['people','pending']){
  const dialog=$(key+'-dialog');
  dialog.querySelector('[data-close]').onclick=()=>dialog.close();
  dialog.onclose=refreshCounts;
  $('open-'+key).onclick=action(async()=>{
    await loadPeople();
    if(key==='pending')await loadPending();
    dialog.showModal();
  });
}

async function loadPeople() {
  people=await api('/api/people');
  $('people-count').textContent=people.length+' 人';
  const list=$('people-list');
  list.replaceChildren();
  for(const p of people){
    const row=document.createElement('div');row.className='person-row';
    const info=document.createElement('div');const strong=document.createElement('strong');strong.textContent=p.name;
    const small=document.createElement('small');small.textContent=`${categoryNames[p.category]} · 人脸 ${p.face_count} · 人体 ${p.body_count}`;
    info.append(strong,small);
    const actions=document.createElement('div');actions.className='row-actions';
    for(const [endpoint,label] of [['photos','人脸'],['body-photos','全身']]){
      const file=document.createElement('input');
      file.type='file';
      file.accept='image/*';
      file.hidden=true;
      const upload=document.createElement('button');
      upload.textContent='上传'+label+'照';
      upload.onclick=()=>file.click();
      file.onchange=action(async()=>{
        if(!file.files[0])return;
        const data=new FormData();
        data.append('photo',file.files[0]);
        await api('/api/people/'+p.id+'/'+endpoint,'POST',data);
        toast(label+'样本已保存');
        await loadPeople();
      });
      actions.append(file,upload);
    }
    const edit=document.createElement('select');[['self','自己'],['leader','领导'],['colleague','同事'],['other','其他']].forEach(([v,n])=>edit.add(new Option(n,v)));edit.value=p.category;
    edit.onchange=action(async()=>{await api(`/api/people/${p.id}`,'PATCH',{category:edit.value});await loadPeople();});
    const del=document.createElement('button');del.textContent='删除';del.className='danger';del.onclick=action(async()=>{if(confirm(`删除 ${p.name} 及其人脸和人体样本？`)){await api(`/api/people/${p.id}`,'DELETE');await loadPeople();}});
    actions.append(edit,del);row.append(info,actions);list.append(row);
  }
  if(!people.length)list.textContent='先增加人员，再上传正脸照或单人全身照。';
}
async function loadPending() {
  const items=await api('/api/pending');
  const list=$('pending-list');
  const selected=new Map([...list.querySelectorAll('select')].map(el=>[el.dataset.id,el.value]));
  list.replaceChildren();
  for(const item of items){
    const box=document.createElement('div');box.className='pending-item';
    const samples=document.createElement('div');
    samples.className='pending-samples';
    for(const [kind,label] of [['body','人体'],['face','人脸']]){
      if(!item['has_'+kind])continue;
      const img=document.createElement('img');
      img.src='/api/pending/'+item.id+'/image?kind='+kind+'&v='+item.last_seen;
      img.alt=label;
      samples.append(img);
    }
    const small=document.createElement('small');
    small.textContent=new Date(item.first_seen*1000).toLocaleString();
    const select=document.createElement('select');
    select.dataset.id=item.id;
    select.add(new Option('关联已有人员',''));
    people.forEach(p=>select.add(new Option(p.name,p.id)));
    select.value=selected.get(item.id)||'';
    const actions=document.createElement('div');actions.className='row-actions';
    const assign=document.createElement('button');assign.textContent='关联';assign.onclick=action(async()=>{if(!select.value)throw new Error('请先选择人员');await api(`/api/pending/${item.id}/assign`,'POST',{person_id:select.value});await loadPending();await loadPeople();});
    const del=document.createElement('button');del.textContent='忽略并删除';del.className='ghost';del.onclick=action(async()=>{await api(`/api/pending/${item.id}`,'DELETE');await loadPending();});
    actions.append(assign,del);box.append(samples,small,select,actions);list.append(box);
  }
  if(!items.length)list.textContent='暂无待维护人员';
}
const levelNames={none:'无提醒',visual:'仅视觉',soft:'一级',urgent:'二级'};
const historyForm=$('history-filter');
let historyFilters=new URLSearchParams();
let historyPage=1;
let historyRevision=null;
let historyRequest=0;

async function loadHistory(page) {
  const requestId=++historyRequest;
  historyPage=page;
  const params=new URLSearchParams(historyFilters);
  params.set('page',page);
  let result;
  try{
    result=await api('/api/approaches?'+params);
  }catch(err){
    if(requestId===historyRequest)historyPage=1;
    throw err;
  }
  if(requestId!==historyRequest)return;
  const pages=Math.max(1,Math.ceil(result.total/result.size));
  $('history-count').textContent='共 '+result.total+' 条';
  $('history-page').textContent=page+' / '+pages;
  $('history-prev').disabled=page<=1;
  $('history-next').disabled=page>=pages;
  const rows=result.items.map(record=>{
    const row=document.createElement('tr');
    const time=new Date(record.time*1000).toLocaleString('zh-CN',{hour12:false});
    const values=[time,eventNames[record.event]??'—',record.name,categoryNames[record.category],record.direction,
                  formatOffset(record.offset_pct),record.proximity+' / 100 · '+record.zone,
                  motionNames[record.motion]??'—',levelNames[record.level]];
    for(const value of values)row.insertCell().textContent=value;
    row.lastElementChild.dataset.level=record.level;
    return row;
  });
  if(!rows.length){
    const row=document.createElement('tr');
    const cell=row.insertCell();
    cell.colSpan=9;
    cell.textContent=historyFilters.size?'没有符合条件的记录':'暂无接近记录';
    rows.push(row);
  }
  $('history-rows').replaceChildren(...rows);
}

historyForm.onsubmit=action(async()=>{
  const filters=new URLSearchParams();
  for(const [key,value] of new FormData(historyForm)){
    if(!value.trim())continue;
    if(key==='start'||key==='end'){
      const seconds=new Date(value).getTime()/1000;
      filters.set(key,seconds+(key==='end'?60:0));
    }else filters.set(key,value.trim());
  }
  if(filters.has('start') && Number(filters.get('start'))>=Number(filters.get('end')))
    throw new Error('结束时间应晚于开始时间');
  if(Number(filters.get('min'))>Number(filters.get('max')??100))
    throw new Error('最低接近度不能超过最高接近度');
  historyFilters=filters;
  await loadHistory(1);
});
historyForm.onreset=action(async()=>{
  historyFilters=new URLSearchParams();
  await loadHistory(1);
});
$('history-prev').onclick=action(()=>loadHistory(historyPage-1));
$('history-next').onclick=action(()=>loadHistory(historyPage+1));
$('history-clear').onclick=action(async()=>{
  const {total}=await api('/api/approaches?size=1');
  if(!total){toast('暂无接近记录');return;}
  if(!confirm(`清空全部 ${total} 条接近记录？包括当前筛选范围以外的记录，清空后无法恢复。`))return;
  const {deleted}=await api('/api/approaches','DELETE');
  historyForm.reset();
  toast(`已清空 ${deleted} 条接近记录`);
});

async function poll() {
  try{
    const state=await api('/api/status');const cam=state.camera;
    $('state-dot').classList.toggle('live',cam.running && cam.has_frame);
    $('state-text').textContent=cam.running?(cam.has_frame?'摄像头运行中':'正在连接摄像头'):'摄像头未运行';
    $('camera-active').textContent=cam.active_device?`正在使用：${cam.active_device.name} · ${cam.active_device.id}`:'';
    $('camera-error').textContent=cam.error || '';
    if(cam.has_frame)$('video').dataset.ready='1';
    else delete $('video').dataset.ready;
    $('model-state').textContent=(state.models_ready?'人脸就绪':'人脸模型缺失')+' · '+
      (state.body_model_ready?'人体就绪':'人体模型缺失');
    $('head-model-state').textContent=state.head_model_ready?'':'头部模型缺失（请运行下载脚本）';
    $('audio-state').textContent=state.audio.error || (state.audio.mode==='off'?'已静音':state.audio.ready?'音频设备就绪':'等待所选设备重新连接');
    renderAudioDevices(state.audio.devices,state.settings.audio_device_name);
    if(!loadedSettings){
      loadedSettings=true;
      setSettings(state.settings);
      loadCameras(state.settings.camera_id).catch(err=>toast(err.message));
    }
    if(!draftMasks){
      savedMasks=state.settings.mute_zones;
      $('mask-count').textContent=savedMasks.length+' 个屏蔽区';
    }
    const fresh=eventCursorReady?cam.events.filter(ev=>ev.time>lastEvent):[];
    for(const ev of fresh){
      if(ev.track_id!=null)pulseUntil.set(ev.track_id,performance.now()+3000);
    }
    lastEvent=cam.events[0]?.time||0;
    eventCursorReady=true;
    radar(cam.tracks);
    drawVideoOverlay(cam.tracks,cam.has_frame);
    if(historyRevision!==cam.history_id && historyPage===1){
      historyRevision=cam.history_id;
      loadHistory(1).catch(err=>{
        historyRevision=null;
        $('history-count').textContent=err.message;
      });
    }
  }catch(err){$('state-text').textContent='连接失败';}
  finally{setTimeout(poll,350);}
}

$('camera-start').onclick=action(async()=>{await api('/api/camera/start','POST');});
$('camera-stop').onclick=action(async()=>{await api('/api/camera/stop','POST');});
$('camera-refresh').onclick=action(async()=>{await loadCameras();toast('摄像头列表已刷新');});
$('camera-save').onclick=action(async()=>{if(!$('camera-device').value)throw new Error('请先选择摄像头');await api('/api/settings','PATCH',{camera_id:$('camera-device').value,mirror:$('mirror').checked});toast('画面设置已应用；运行中的摄像头已重新打开');});
$('person-form').onsubmit=action(async()=>{await api('/api/people','POST',{name:$('person-name').value,category:$('person-category').value});$('person-name').value='';await loadPeople();});
$('save-rules').onclick=action(async()=>{await api('/api/settings','PATCH',{self_alert:$('self-alert').value,leader_alert:$('leader-alert').value,colleague_alert:$('colleague-alert').value,unknown_alert:$('unknown-alert').value,other_alert:$('other-alert').value,far_boundary:Number($('far-boundary').value),near_boundary:Number($('near-boundary').value)});toast('提醒规则已保存');});
$('calibrate-seat').onclick=action(async()=>{
  const self=currentTracks.find(t=>t.category==='self' && t.head_box);
  if(!self)throw new Error('请坐在常用位置，等画面标出自己的姓名后再校准');
  await api('/api/settings','PATCH',{seat_scale:self.size});
  toast('已将当前座位设为 90 分');
});
for(const id of ['audio-mode','audio-device','volume'])$(id).onchange=action(saveAudio);
$('save-audio').onclick=action(async()=>{await saveAudio();toast('声音设置已保存');});
for(const level of ['soft','urgent']){
  $(level+'-file').onchange=action(async()=>{
    const file=$(level+'-file').files[0];
    if(!file)return;
    const data=new FormData();
    data.append('file',file);
    const result=await api('/api/audio/upload/'+level,'POST',data);
    $(level+'-label').textContent='当前：'+result.label;
    $(level+'-file').value='';
    toast('提示音已保存');
  });
  $(level+'-test').onclick=action(async()=>{
    await saveAudio();
    await api('/api/audio/test/'+level,'POST');
    toast('正在试听');
  });
}
for(const key of ['far','near'])$(key+'-boundary').oninput=()=>{
  const far=$('far-boundary'),near=$('near-boundary');
  if(Number(far.value)>=Number(near.value)){
    if(key==='far')far.value=(Number(near.value)-0.01).toFixed(2);
    else near.value=(Number(far.value)+0.01).toFixed(2);
  }
  radar(currentTracks);
};
refreshCounts().catch(err=>toast(err.message));
poll();
setInterval(()=>{
  if($('pending-dialog').open){
    if(!$('pending-list').contains(document.activeElement))loadPending().catch(()=>{});
  }else refreshCounts().catch(()=>{});
},5000);
