// ТЗ 4.1 / FR-026: readiness каждые 15 с. Красная плашка только при устойчивой недоступности
// (не при warming и не при редком таймауте). Берём лёгкий /api/app/health — без hw11/hw13 в ответе.
let _healthFails=0;
async function checkHealth(){const b=document.getElementById('banner');if(!b)return;
  const ctl=new AbortController();const t=setTimeout(()=>ctl.abort(),6000);
  try{const r=await fetch('/api/app/health',{signal:ctl.signal,cache:'no-store'});const j=await r.json().catch(()=>({}));
    const st=j&&j.status;const bad=r.status===503||st==='unavailable';
    if(bad){_healthFails++;if(_healthFails>=3)b.style.display='block';}
    else{_healthFails=0;b.style.display='none';} // ok и warming — плашку скрыть
  }catch(e){_healthFails++;if(_healthFails>=3)b.style.display='block';}
  finally{clearTimeout(t);}}
checkHealth();setInterval(checkHealth,15000);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function toast(m,ms=3500){const t=document.getElementById('toast');t.textContent=m;t.style.display='block';clearTimeout(t._h);t._h=setTimeout(()=>t.style.display='none',ms);}
// На /interview/* не шлём cookie сотрудника (FR-025: согласие только кандидат; HR в той же вкладке не «подписывает» за него).
async function api(url,opt={}){const cand=location.pathname.startsWith('/interview');const o={credentials:cand?'omit':'same-origin',...opt};if((o.method&&o.method!=='GET')||o.json!==undefined)window.__lastPost=Date.now();if(o.json!==undefined){o.method=o.method||'POST';o.headers={'Content-Type':'application/json'};o.body=JSON.stringify(o.json);delete o.json;}
  const r=await fetch(url,o);let j=null;try{j=await r.json();}catch(e){}
  if(!r.ok){const d=j&&j.detail?(typeof j.detail==='string'?j.detail:JSON.stringify(j.detail)):r.statusText;const e=new Error(d);e.status=r.status;throw e;}return j;}
function fmtTime(ts){if(!ts)return '';const d=new Date(ts*1000);return d.toLocaleTimeString('ru-RU',{timeZone:'Asia/Yekaterinburg'});}
