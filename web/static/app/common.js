// ТЗ 4.1 / FR-026: /health каждые 15 с, тайм-аут 3 с; при ошибке/тайм-ауте/неверном ответе — красная плашка.
async function checkHealth(){const b=document.getElementById('banner');if(!b)return;
  const ctl=new AbortController();const t=setTimeout(()=>ctl.abort(),3000);
  try{const r=await fetch('/health',{signal:ctl.signal,cache:'no-store'});const j=await r.json();
    b.style.display=(r.status===200&&j.status==='ok')?'none':'block';}catch(e){b.style.display='block';}finally{clearTimeout(t);}}
checkHealth();setInterval(checkHealth,15000);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function toast(m,ms=3500){const t=document.getElementById('toast');t.textContent=m;t.style.display='block';clearTimeout(t._h);t._h=setTimeout(()=>t.style.display='none',ms);}
async function api(url,opt={}){const o={credentials:'same-origin',...opt};if((o.method&&o.method!=='GET')||o.json!==undefined)window.__lastPost=Date.now();if(o.json!==undefined){o.method=o.method||'POST';o.headers={'Content-Type':'application/json'};o.body=JSON.stringify(o.json);delete o.json;}
  const r=await fetch(url,o);let j=null;try{j=await r.json();}catch(e){}
  if(!r.ok){const d=j&&j.detail?(typeof j.detail==='string'?j.detail:JSON.stringify(j.detail)):r.statusText;const e=new Error(d);e.status=r.status;throw e;}return j;}
function fmtTime(ts){if(!ts)return '';const d=new Date(ts*1000);return d.toLocaleTimeString('ru-RU',{timeZone:'Asia/Yekaterinburg'});}
