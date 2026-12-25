const $ = (id) => document.getElementById(id);
const categoryNames = {self: '自己', leader: '领导', colleague: '同事', other: '其他', unknown: '未知'};
const motionNames = {approaching:'接近', receding:'远离', stable:'稳定'};
const eventNames = {appeared:'出现', disappeared:'消失', update:'过程'};

function formatOffset(value) {
  if(value==null)return '—';
  if(value===0)return '0%';
  return (value<0?'左':'右')+Math.abs(value).toFixed(1)+'%';
}
async function api(path, method='GET', body=null) {
  const options = {method};
  if (body instanceof FormData) options.body = body;
  else if (body !== null) {options.headers = {'Content-Type': 'application/json'}; options.body = JSON.stringify(body);}
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `请求失败 ${res.status}`);
  return data;
}
function toast(message) { const el=$('toast');  el.textContent=message; el.style.display='block'; clearTimeout(el.timer); el.timer=setTimeout(()=>el.style.display='none',4000); }
function action(fn) { return async (e)=>{if(e) e.preventDefault(); try {await fn(e);} catch(err){toast(err.message);} }; }

