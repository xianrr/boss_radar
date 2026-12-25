let people = [];
function matchesName(person, query) {
  return person.name.toLowerCase().includes(query.trim().toLowerCase());
}

function personChoice(emptyLabel, exclude) {
  const picker=document.createElement('div');
  picker.className='person-picker';
  const input=document.createElement('input');
  input.type='search';
  input.placeholder='输入姓名匹配候选';
  input.setAttribute('aria-label','搜索关联人员');
  input.autocomplete='off';
  input.setAttribute('role','combobox');
  input.setAttribute('aria-autocomplete','list');
  input.setAttribute('aria-expanded','false');
  const choices=document.createElement('div');
  choices.className='person-options';
  choices.id='person-options-'+crypto.randomUUID();
  input.setAttribute('aria-controls',choices.id);
  choices.hidden=true;
  picker.append(input,choices);

  function close(){
    choices.hidden=true;
    input.setAttribute('aria-expanded','false');
  }

  function choose(value, label){
    input.focus();
    picker.value=value;
    input.value=label;
    close();
  }

  function show(){
    choices.replaceChildren();
    const query=picker.value?'':input.value;
    function option(value, label, description){
      const button=document.createElement('button');
      button.type='button';
      button.textContent=description;
      button.onclick=()=>choose(value,label);
      choices.append(button);
    }
    for(const person of people){
      if(person.id===exclude || !matchesName(person,query))continue;
      option(person.id,person.name,person.name+' · '+categoryNames[person.category]);
    }
    if(!choices.childElementCount)choices.textContent='没有匹配的人员';
    if(emptyLabel)option('unassign',emptyLabel,emptyLabel);
    choices.hidden=false;
    input.setAttribute('aria-expanded','true');
  }

  input.onfocus=()=>{input.select();show();};
  input.onclick=()=>{if(choices.hidden)show();};
  input.oninput=()=>{
    picker.value='';
    show();
  };
  picker.onfocusout=event=>{
    if(!picker.contains(event.relatedTarget))close();
  };
  choices.onmousedown=event=>event.preventDefault();
  picker.onkeydown=event=>{
    if(event.isComposing)return;
    if(event.key==='Escape'){input.focus();close();return;}
    if(!['ArrowDown','ArrowUp','Enter'].includes(event.key))return;
    if(event.key==='Enter' && choices.hidden)return;
    if(choices.hidden)show();
    const options=[...choices.querySelectorAll('button')];
    const index=options.indexOf(document.activeElement);
    if(event.key==='Enter'){
      if(index<0 && options.length===(emptyLabel?2:1))
        options[0].click();
      return;
    }
    event.preventDefault();
    const next=event.key==='ArrowDown'?index+1:index-1;
    if(options[next])options[next].focus();
    else if(index>=0)input.focus();
  };
  picker.restore=value=>{
    const person=people.find(p=>p.id===value);
    if(person)choose(person.id,person.name);
  };
  return picker;
}

async function showSamples(person, panel) {
  const base='/api/people/'+person.id+'/samples';
  const groups=await api(base);
  panel.replaceChildren();
  for(const group of groups){
    const card=document.createElement('article');
    card.className='pending-item';
    const images=document.createElement('div');
    images.className='pending-samples';
    const url=base+'/'+group.id;
    for(const kind of group.kinds){
      const img=document.createElement('img');
      img.src=url+'/'+kind;
      img.alt=kind==='face'?'人脸样本':'人体样本';
      img.loading='lazy';
      images.append(img);
    }
    const time=document.createElement('small');
    time.textContent='录入于 '+dateText(group.time);
    const select=personChoice('退回待维护',person.id);
    const save=document.createElement('button');
    save.textContent='应用更正';
    save.onclick=action(async()=>{
      if(!select.value)throw new Error('请先选择操作');
      await api(url,'PATCH',{person_id:select.value==='unassign'?null:select.value});
      await loadPeople();
      toast('样本关联已更新');
    });
    card.append(images,time,select,save);
    panel.append(card);
  }
  if(!groups.length)panel.textContent='暂无关联样本';
}

async function loadPeople() {
  people=await api('/api/people');
  if(pageName==='people')renderPeople();
}

function renderPeople(){
  const list=$('people-list');
  list.replaceChildren();
  const matches=people.filter(p=>matchesName(p,$('person-name').value));
  for(const p of matches){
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
    const inspect=document.createElement('button');
    inspect.textContent='查看关联样本';
    const panel=document.createElement('div');
    panel.className='sample-panel';
    panel.hidden=true;
    inspect.onclick=action(async()=>{
      if(panel.hidden)await showSamples(p,panel);
      panel.hidden=!panel.hidden;
      inspect.textContent=panel.hidden?'查看关联样本':'收起样本';
    });
    actions.append(inspect,edit,del);row.append(info,actions);list.append(row,panel);
  }
  if(people.length && !matches.length)list.textContent='没有匹配的人员，可使用上方姓名新增。';
  if(!people.length)list.textContent='先增加人员，再上传正脸照或单人全身照。';
}
async function loadPending(refresh=false) {
  const items=await api('/api/pending');
  if(refresh && $('pending-list').contains(document.activeElement))return;
  const list=$('pending-list');
  const selected=new Map([...list.querySelectorAll('.person-picker')].map(el=>[el.dataset.id,el.value]));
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
    const select=personChoice();
    select.dataset.id=item.id;
    select.restore(selected.get(item.id));
    const actions=document.createElement('div');actions.className='row-actions';
    const assign=document.createElement('button');assign.textContent='关联';assign.onclick=action(async()=>{if(!select.value)throw new Error('请先选择人员');await api(`/api/pending/${item.id}/assign`,'POST',{person_id:select.value});await loadPending();});
    const del=document.createElement('button');del.textContent='忽略并删除';del.className='ghost';del.onclick=action(async()=>{await api(`/api/pending/${item.id}`,'DELETE');await loadPending();});
    actions.append(assign,del);box.append(samples,small,select,actions);list.append(box);
  }
  if(!items.length)list.textContent='暂无待维护人员';
}
$('person-name').oninput=renderPeople;
$('person-form').onsubmit=action(async()=>{await api('/api/people','POST',{name:$('person-name').value,category:$('person-category').value});$('person-name').value='';await loadPeople();});

const pageName = location.pathname.slice(1);
const section = $(pageName);
section.hidden = false;
document.querySelector('nav a[href="/'+pageName+'"]').setAttribute('aria-current','page');
document.title = section.querySelector('h2').textContent + ' · 工位后视雷达';

const levelNames = {none:'无提醒', visual:'仅视觉', soft:'一级', urgent:'二级'};
const reviewNames = {unreviewed:'待复核', correct:'正确', wrong:'误识别'};
const dateText = timestamp => timestamp == null ? '—' : new Date(timestamp*1000).toLocaleString('zh-CN',{hour12:false});
const directionText = (direction, offset) => direction ? direction+' · '+formatOffset(offset) : '—';

function cells(row, values) {
  for(const value of values)row.insertCell().textContent=value;
}

function durationText(seconds) {
  if(seconds == null)return '—';
  const n = Math.max(0,Math.round(seconds));
  return (n>=3600?Math.floor(n/3600)+'小时':'')+(n>=60?Math.floor(n/60)%60+'分':'')+n%60+'秒';
}

async function expandVisit(visit, row, button) {
  if(button.getAttribute('aria-expanded')==='true'){
    row.nextElementSibling.remove();
    button.setAttribute('aria-expanded','false');
    button.textContent=visit.detail_count+' 条';
    return;
  }
  button.disabled=true;
  try {
    const details=await api('/api/visits/'+visit.id);
    const detailRow=document.createElement('tr');
    detailRow.className='detail-row';
    const cell=detailRow.insertCell();
    cell.colSpan=7;
    const table=document.createElement('table');
    table.innerHTML='<thead><tr><th>时间</th><th>事件</th><th>人员</th><th>方向</th><th>接近度</th><th>趋势</th><th>提醒</th></tr></thead>';
    const body=table.createTBody();
    for(const item of details){
      const line=body.insertRow();
      cells(line,[dateText(item.time),eventNames[item.event]??'—',(item.source==='body'?'疑似 ':'')+item.name,
        directionText(item.direction,item.offset_pct),item.proximity+' / 100 · '+item.zone,
        motionNames[item.motion]??'—',levelNames[item.level]]);
      line.lastElementChild.dataset.level=item.level;
    }
    if(visit.has_image){
      const image=document.createElement('img');
      image.src='/api/visits/'+visit.id+'/image';
      image.alt='此次经过的截图';
      image.className='visit-image';
      cell.append(image);
    }else cell.append(document.createTextNode('此记录未保存截图'));
    const controls=document.createElement('div');
    controls.className='row-actions';
    const select=personChoice('设为未知');
    const save=document.createElement('button');
    save.textContent='更正本次记录';
    save.onclick=action(async()=>{
      if(!select.value)throw new Error('请先选择人员');
      await api('/api/visits/'+visit.id,'PATCH',{person_id:select.value==='unassign'?null:select.value});
      await loadPage(page);
      toast('本次经过及明细已更新');
    });
    controls.append(select,save);
    cell.append(controls,table);
    row.after(detailRow);
    button.setAttribute('aria-expanded','true');
    button.textContent='收起';
  }finally{button.disabled=false;}
}

function visitRow(visit) {
  const row=document.createElement('tr');
  const name=(visit.source==='body'?'疑似 ':'')+visit.name+(visit.legacy?' · 旧记录':'');
  const end=visit.legacy?dateText(visit.ended):visit.ended==null?'在场':dateText(visit.ended);
  cells(row,[name+' · '+categoryNames[visit.category],dateText(visit.started),
    directionText(visit.entry_direction,visit.entry_offset),end,
    directionText(visit.exit_direction,visit.exit_offset),durationText(visit.duration)]);
  const button=document.createElement('button');
  button.className='ghost';
  button.textContent=visit.detail_count+' 条';
  button.setAttribute('aria-expanded','false');
  button.onclick=action(()=>expandVisit(visit,row,button));
  row.insertCell().append(button);
  return row;
}

function recognitionCard(item) {
  const card=document.createElement('article');
  card.className='pending-item review-card';
  const image=document.createElement('img');
  image.src='/api/recognitions/'+item.id+'/image';
  image.alt=item.method==='body'?'人体匹配照片':'人脸匹配照片';
  image.loading='lazy';
  const name=document.createElement('strong');
  name.textContent=(item.method==='body'?'疑似 ':'')+item.name;
  const detail=document.createElement('small');
  detail.textContent=(item.method==='body'?'人体候选':'人脸确认')+' · 相似度 '+item.score.toFixed(2)+' · '+dateText(item.time);
  const select=document.createElement('select');
  select.setAttribute('aria-label','复核结果');
  for(const [value,label] of Object.entries(reviewNames))select.add(new Option(label,value));
  select.value=item.review;
  select.onchange=action(async()=>{
    await api('/api/recognitions/'+item.id,'PATCH',{review:select.value});
    toast('复核结果已保存');
    if(filters.has('review'))await loadPage(page);
  });
  const remove=document.createElement('button');
  remove.className='ghost';
  remove.textContent='删除记录';
  remove.onclick=action(async()=>{
    if(!confirm('删除这条识别记录和照片？'))return;
    await api('/api/recognitions/'+item.id,'DELETE');
    await loadPage(page);
  });
  card.append(image,name,detail,select,remove);
  return card;
}

const prefix = pageName==='history'?'history':'recognition';
let filters = new URLSearchParams();
let page = 1;
let requestId = 0;

async function loadPage(number) {
  const id=++requestId;
  const params=new URLSearchParams(filters);
  params.set('page',number);
  const history=pageName==='history';
  const result=await api((history?'/api/visits?':'/api/recognitions?')+params);
  if(id!==requestId)return;
  const pages=Math.max(1,Math.ceil(result.total/result.size));
  if(number>pages)return loadPage(pages);
  page=number;
  $(prefix+'-count').textContent='共 '+result.total+' 条';
  $(prefix+'-page').textContent=page+' / '+pages;
  $(prefix+'-prev').disabled=page<=1;
  $(prefix+'-next').disabled=page>=pages;
  const rows=result.items.map(history?visitRow:recognitionCard);
  if(!rows.length){
    const empty=document.createElement(history?'tr':'p');
    const text=history?empty.insertCell():empty;
    if(history)text.colSpan=7;
    text.textContent=filters.size?'没有符合条件的记录':'暂无记录';
    rows.push(empty);
  }
  $(prefix+'-rows').replaceChildren(...rows);
}

function setupRecords(){
  const form=$(prefix+'-filter');
  form.onsubmit=action(async()=>{
    const query=new URLSearchParams();
    for(const [key,value] of new FormData(form)){
      if(!value.trim())continue;
      if(key==='start'||key==='end'){
        const seconds=new Date(value).getTime()/1000;
        query.set(key,seconds+(key==='end'?60:0));
      }else query.set(key,value.trim());
    }
    if(query.has('start') && Number(query.get('start'))>=Number(query.get('end')))
      throw new Error('结束时间应晚于开始时间');
    if(Number(query.get('min'))>Number(query.get('max')??100))
      throw new Error('最低接近度不能超过最高接近度');
    filters=query;
    await loadPage(1);
  });
  form.onreset=action(async()=>{filters=new URLSearchParams();await loadPage(1);});
  $(prefix+'-prev').onclick=action(()=>loadPage(page-1));
  $(prefix+'-next').onclick=action(()=>loadPage(page+1));
  $('history-clear').onclick=action(async()=>{
    const {total}=await api('/api/visits?size=1');
    if(!total){toast('暂无接近记录');return;}
    if(!confirm('清空全部 '+total+' 条接近记录及明细？包含筛选范围以外的记录，清空后无法恢复。'))return;
    const {deleted}=await api('/api/approaches','DELETE');
    form.reset();
    toast('已清空 '+deleted+' 条接近记录');
  });
  return loadPage(1);
}

async function init(){
  if(pageName==='people'){
    await loadPeople();
    const state=await api('/api/status');
    $('model-state').textContent=(state.models_ready?'人脸就绪':'人脸模型缺失')+' · '+
      (state.body_model_ready?'人体就绪':'人体模型缺失');
  }else if(pageName==='pending'){
    await loadPeople();
    await loadPending();
    setInterval(()=>{
      if(!$('pending-list').contains(document.activeElement))loadPending(true).catch(()=>{});
    },5000);
  }else {
    if(pageName==='history')people=await api('/api/people');
    await setupRecords();
  }
}
init().catch(err=>toast(err.message));
