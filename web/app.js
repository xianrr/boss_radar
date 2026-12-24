const $ = (id) => document.getElementById(id);
const categoryNames = {self: '自己', leader: '领导', colleague: '同事', other: '其他', unknown: '未知'};
let people = [];
let lastEvent = 0;
let loadedSettings = false;

async function api(path, method='GET', body=null) {
  const options = {method};
  if (body instanceof FormData) options.body = body;
  else if (body !== null) {options.headers = {'Content-Type': 'application/json'}; options.body = JSON.stringify(body);}
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `请求失败 ${res.status}`);
  return data;
}
function toast(message) { const el=$('toast'); el.textContent=message; el.style.display='block'; clearTimeout(el.timer); el.timer=setTimeout(()=>el.style.display='none',4000); }
function action(fn) { return async (e)=>{if(e) e.preventDefault(); try {await fn(e);} catch(err){toast(err.message);} }; }

function radar(tracks) {
  const c=$('radar'), ctx=c.getContext('2d'), w=c.width, h=c.height;
  ctx.clearRect(0,0,w,h); ctx.lineWidth=1;
  const center={x:w/2,y:h+5};
  [110,215,320].forEach((r,i)=>{ctx.beginPath();ctx.arc(center.x,center.y,r,Math.PI,2*Math.PI);ctx.strokeStyle=i===2?'#527277':'#34555c';ctx.stroke();});
  [-0.8,0,0.8].forEach(a=>{ctx.beginPath();ctx.moveTo(center.x,center.y);ctx.lineTo(center.x+330*Math.sin(a),center.y-330*Math.cos(a));ctx.strokeStyle='#31515a';ctx.stroke();});
  ctx.fillStyle='#a3c4c5';ctx.font='13px sans-serif';ctx.fillText('远',14,34);ctx.fillText('中',14,140);ctx.fillText('近',14,245);
  ctx.fillStyle='#62ddae';ctx.beginPath();ctx.arc(center.x,h-12,8,0,Math.PI*2);ctx.fill();
  for(const t of tracks){
    const r=t.zone==='近'?85:t.zone==='中'?185:290;
    const x=center.x+(t.x-0.5)*r*1.7, y=center.y-r;
    ctx.fillStyle=t.category==='leader'?'#ffae72':t.category==='unknown'?'#d1d9a0':'#5bdbad';
    ctx.shadowColor=ctx.fillStyle;ctx.shadowBlur=18;ctx.beginPath();ctx.arc(x,y,8,0,Math.PI*2);ctx.fill();ctx.shadowBlur=0;
    ctx.fillStyle='#e8f2f2';ctx.font='13px sans-serif';ctx.fillText(t.name,x+13,y+5);
  }
  $('track-list').replaceChildren(...(tracks.length?tracks.map(t=>{const el=document.createElement('span');el.className=`track-pill ${t.category}`;el.textContent=`${t.name} · ${t.direction} · ${t.zone}`;return el;}):[document.createTextNode('暂无目标')]));
}

function setSettings(s) {
  $('mirror').checked=s.mirror;
  for(const key of ['self','leader','colleague','unknown','other']) $(key+'-alert').value=s[key+'_alert'];
  $('far-boundary').value=s.far_boundary;$('near-boundary').value=s.near_boundary;
  $('far-value').value=Math.round(s.far_boundary*100)+'%';$('near-value').value=Math.round(s.near_boundary*100)+'%';
  $('audio-mode').value=s.audio_mode;$('audio-device').value=String(s.audio_device);$('volume').value=s.volume;
}
async function loadCameras(configuredId='') {
  const items=await api('/api/cameras'); const select=$('camera-device');
  const chosen=select.value || configuredId;
  select.replaceChildren(new Option('请选择摄像头',''));
  items.forEach(d=>select.add(new Option(`${d.name} · ${d.id}`, d.id)));
  if(chosen && !items.some(d=>d.id===chosen)) select.add(new Option(`设备未连接 · ${chosen}`,chosen));
  select.value=chosen;
}
async function loadDevices() {
  const items=await api('/api/audio/devices'); const select=$('audio-device');
  const old=select.value;select.replaceChildren(new Option('请选择设备',''));
  items.forEach(d=>select.add(new Option(d.name,String(d.id))));select.value=old;
}
async function loadPeople() {
  people=await api('/api/people');const list=$('people-list');list.replaceChildren();
  for(const p of people){
    const row=document.createElement('div');row.className='person-row';
    const info=document.createElement('div');const strong=document.createElement('strong');strong.textContent=p.name;
    const small=document.createElement('small');small.textContent=`${categoryNames[p.category]} · ${p.face_count} 张照片`;
    info.append(strong,small);
    const actions=document.createElement('div');actions.className='row-actions';
    const file=document.createElement('input');file.type='file';file.accept='image/*';file.style.display='none';
    const upload=document.createElement('button');upload.textContent='上传照片';upload.onclick=()=>file.click();
    file.onchange=action(async()=>{if(!file.files[0])return;const data=new FormData();data.append('photo',file.files[0]);await api(`/api/people/${p.id}/photos`,'POST',data);toast('照片已加入人脸库');await loadPeople();});
    const edit=document.createElement('select');[['self','自己'],['leader','领导'],['colleague','同事'],['other','其他']].forEach(([v,n])=>edit.add(new Option(n,v)));edit.value=p.category;
    edit.onchange=action(async()=>{await api(`/api/people/${p.id}`,'PATCH',{category:edit.value});await loadPeople();});
    const del=document.createElement('button');del.textContent='删除';del.className='danger';del.onclick=action(async()=>{if(confirm(`删除 ${p.name} 及其人脸照片？`)){await api(`/api/people/${p.id}`,'DELETE');await loadPeople();await loadPending();}});
    actions.append(file,upload,edit,del);row.append(info,actions);list.append(row);
  }
  if(!people.length)list.textContent='先增加人员，再上传清晰的正脸照片。';
}
async function loadPending() {
  const items=await api('/api/pending');const list=$('pending-list');list.replaceChildren();
  for(const item of items){
    const box=document.createElement('div');box.className='pending-item';
    const img=document.createElement('img');img.src=`/api/pending/${item.id}/image`;img.alt='待维护人脸';
    const small=document.createElement('small');small.textContent=`出现 ${item.seen_count} 次 · ${new Date(item.last_seen*1000).toLocaleString()}`;
    const select=document.createElement('select');select.add(new Option('关联已有人员',''));people.forEach(p=>select.add(new Option(p.name,p.id)));
    const actions=document.createElement('div');actions.className='row-actions';
    const assign=document.createElement('button');assign.textContent='关联';assign.onclick=action(async()=>{if(!select.value)throw new Error('请先选择人员');await api(`/api/pending/${item.id}/assign`,'POST',{person_id:select.value});await loadPending();await loadPeople();});
    const del=document.createElement('button');del.textContent='忽略并删除';del.className='ghost';del.onclick=action(async()=>{await api(`/api/pending/${item.id}`,'DELETE');await loadPending();});
    actions.append(assign,del);box.append(img,small,select,actions);list.append(box);
  }
  if(!items.length)list.textContent='暂无待维护人脸';
}
async function poll() {
  try{
    const state=await api('/api/status');const cam=state.camera;
    $('state-dot').classList.toggle('live',cam.running && cam.has_frame);
    $('state-text').textContent=cam.running?(cam.has_frame?'摄像头运行中':'正在连接摄像头'):'摄像头未运行';
    $('camera-active').textContent=cam.active_device?`正在使用：${cam.active_device.name} · ${cam.active_device.id}`:'';
    $('camera-error').textContent=cam.error || '';
    if(cam.has_frame)$('video').dataset.ready='1';
    else delete $('video').dataset.ready;
    $('model-state').textContent=state.models_ready?'人脸模型已就绪':'人脸模型缺失';
    $('audio-state').textContent=state.audio.error || (state.audio.ready?'音频设备就绪':'所选音频设备不可用');
    if(!loadedSettings){loadedSettings=true;await loadDevices();setSettings(state.settings);await loadCameras(state.settings.camera_id);}
    radar(cam.tracks);
    const events=$('events');events.replaceChildren(...(cam.events.length?cam.events.map(ev=>{const e=document.createElement('span');e.className='event';e.textContent=`${new Date(ev.time*1000).toLocaleTimeString()} ${ev.name} · ${ev.zone} · ${ev.sound?'声音 + 视觉':'视觉'}`;return e;}):[document.createTextNode('暂无提醒')]));
    if(cam.events.length && cam.events[0].time>lastEvent){if(lastEvent)$('radar-panel').classList.remove('flash');void $('radar-panel').offsetWidth;$('radar-panel').classList.add('flash');lastEvent=cam.events[0].time;}
  }catch(err){$('state-text').textContent='连接失败';}
}

$('camera-start').onclick=action(async()=>{await api('/api/camera/start','POST');});
$('camera-stop').onclick=action(async()=>{await api('/api/camera/stop','POST');});
$('camera-refresh').onclick=action(async()=>{await loadCameras();toast('摄像头列表已刷新');});
$('camera-save').onclick=action(async()=>{if(!$('camera-device').value)throw new Error('请先选择摄像头');await api('/api/settings','PATCH',{camera_id:$('camera-device').value,mirror:$('mirror').checked});toast('画面设置已应用；运行中的摄像头已重新打开');});
$('person-form').onsubmit=action(async()=>{await api('/api/people','POST',{name:$('person-name').value,category:$('person-category').value});$('person-name').value='';await loadPeople();});
$('save-rules').onclick=action(async()=>{await api('/api/settings','PATCH',{self_alert:$('self-alert').value,leader_alert:$('leader-alert').value,colleague_alert:$('colleague-alert').value,unknown_alert:$('unknown-alert').value,other_alert:$('other-alert').value,far_boundary:Number($('far-boundary').value),near_boundary:Number($('near-boundary').value)});toast('提醒规则已保存');});
$('save-audio').onclick=action(async()=>{await api('/api/settings','PATCH',{audio_mode:$('audio-mode').value,audio_device:$('audio-device').value,volume:Number($('volume').value)});toast('声音设置已保存');});
for(const level of ['soft','urgent']){
  $(level+'-file').onchange=action(async()=>{const file=$(level+'-file').files[0];if(!file)return;const data=new FormData();data.append('file',file);await api(`/api/audio/upload/${level}`,'POST',data);toast('提示音已上传');});
  $(level+'-test').onclick=action(async()=>{await api(`/api/audio/test/${level}`,'POST');toast('正在试听');});
}
for(const key of ['far','near'])$(key+'-boundary').oninput=()=>$(`${key}-value`).value=Math.round(Number($(`${key}-boundary`).value)*100)+'%';
loadPeople().then(loadPending).catch(err=>toast(err.message));poll();setInterval(poll,650);setInterval(()=>loadPeople().then(loadPending).catch(()=>{}),10000);
