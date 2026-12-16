let ME=null, VIEW='sessions', CUR=null, VACS=[], SETTINGS=null, PICK=null, UPLOAD=null, timer=null, repTab=null, editing=null;
const can=p=>ME&&ME.perms.includes(p);
const STATUS_CLASS=s=>/Прошёл|Завершена|получено/.test(s||'')?'ok':/Не прошёл|Отказ|не принято|не пришёл|не явил|отмен|Ошибка|не создана|Обрыв/.test(s||'')?'bad':/ожида|Ожида|Пауза|Идёт|Подготовка|Приглашение|запланир|Запланир/.test(s||'')?'wait':'';

// Poll-safe rendering: touch the DOM only when the HTML really changed; keep open <details>, typed values, inner scroll and
// page scroll; never re-render while the user is typing in / choosing from a field inside the block.
const _lastHtml={};
function patchHTML(el,html,key){if(!el)return false;
  if(_lastHtml[key]===html&&el.dataset.rk===key)return false;
  const ae=document.activeElement;
  if(el.dataset.rk===key&&ae&&el.contains(ae)&&/^(INPUT|TEXTAREA|SELECT)$/.test(ae.tagName)&&!(Date.now()-(window.__lastPost||0)<1500))return false;
  const same=el.dataset.rk===key,st={open:[],vals:{},scroll:{}};
  if(same){el.querySelectorAll('details').forEach(d=>st.open.push(d.open));
    el.querySelectorAll('input[id],textarea[id],select[id]').forEach(x=>{if(x.type!=='file'&&x.type!=='checkbox')st.vals[x.id]=x.value;});
    el.querySelectorAll('[id]').forEach(x=>{if(x.scrollTop)st.scroll[x.id]=x.scrollTop;});}
  const ws=window.scrollY;el.innerHTML=html;_lastHtml[key]=html;el.dataset.rk=key;
  if(same){el.querySelectorAll('details').forEach((d,i)=>{if(st.open[i])d.open=true;});
    const keep=Date.now()-(window.__lastPost||0)>1500;
    if(keep)for(const [id,v] of Object.entries(st.vals)){const x=document.getElementById(id);if(x&&el.contains(x)&&v!==''&&!x.value)x.value=v;}
    for(const [id,v] of Object.entries(st.scroll)){const x=document.getElementById(id);if(x&&el.contains(x))x.scrollTop=v;}
    if(window.scrollY!==ws)window.scrollTo(0,ws);}
  return true;}

async function boot(){try{ME=await api('/api/app/me');}catch(e){ME=null;}renderShell();}
function renderShell(){const nav=document.getElementById('nav'),who=document.getElementById('who');
  if(!ME){nav.innerHTML='';who.innerHTML='';return loginView();}
  const tabs=[['sessions','Собеседования'],can('launch')&&['new','Новое собеседование'],['summary','Сводка'],can('settings')&&['settings','Настройки AI-HR']].filter(Boolean);
  nav.innerHTML=tabs.map(([k,t])=>'<button data-v="'+k+'" class="'+(VIEW===k?'active':'')+'">'+t+'</button>').join('');
  nav.querySelectorAll('button').forEach(b=>b.onclick=()=>{VIEW=b.dataset.v;CUR=null;renderShell();});
  who.innerHTML='<b>'+esc(ME.name)+'</b>'+esc(ME.role_title)+' · <a href="#" id="lo" style="color:#fca311">выйти</a>';
  document.getElementById('lo').onclick=async e=>{e.preventDefault();await api('/api/app/logout',{method:'POST'});ME=null;renderShell();};
  clearInterval(timer);document.getElementById('main').classList.remove('wide');
  (({sessions:sessionsView,new:newView,summary:summaryView,settings:settingsView})[VIEW]||sessionsView)();}

async function loginView(){const us=await api('/api/app/users');
  document.getElementById('main').innerHTML='<div class="card"><h2>Вход в раздел AI-HR</h2><p class="muted">Введите пароль и выберите пользователя. Кандидат входит без учётной записи и без пароля — по ссылке из приглашения.</p>'+
  '<label for="pw">Пароль</label><input type="password" id="pw" autocomplete="current-password" style="max-width:320px"><div class="small" id="pwerr" style="color:#c0392b;min-height:1.2em;margin:4px 0 10px"></div><div class="users">'+
  us.map(u=>'<div class="user" data-id="'+u.id+'"><b>'+esc(u.name)+'</b><div>'+esc(u.role_title)+'</div><div class="small muted" style="margin-top:8px">'+u.perms.map(esc).join(' · ')+'</div></div>').join('')+'</div></div>';
  document.querySelectorAll('.user').forEach(d=>d.onclick=async()=>{const pw=document.getElementById('pw').value,er=document.getElementById('pwerr');er.textContent='';
    if(!pw){er.textContent='Введите пароль';document.getElementById('pw').focus();return;}
    try{await api('/api/app/login',{json:{user_id:d.dataset.id,password:pw}});}catch(e){er.textContent=e.message||'Неверный пароль';return;}VIEW='sessions';boot();});}

// ------------------------------------------------------------------ sessions list + detail
async function sessionsView(){const m=document.getElementById('main');m.classList.add('wide');
  m.innerHTML='<div class="card"><h2>Собеседования</h2><div class="tabs sfilt" id="sfilt">'+
    '<button type="button" data-f="all" class="active">Все</button>'+
    '<button type="button" data-f="decision">Ожидающие решения</button></div>'+
    '<div id="slist" class="muted slist">Загрузка…</div></div>'+
    '<div class="smodal" id="smodal" role="dialog" aria-modal="true"><div class="smbox"><button class="smx" type="button" aria-label="Закрыть">×</button><div id="detail"></div></div></div>';
  const sm=document.getElementById('smodal');
  const closeSM=()=>{sm.classList.remove('open');CUR=null;editing=null;document.getElementById('detail').innerHTML='';if(location.hash)history.replaceState(null,'',location.pathname+location.search);document.querySelectorAll('#slist tr.sel').forEach(r=>r.classList.remove('sel'));};
  const openSM=id=>{CUR=id;repTab=null;editing=null;history.replaceState(null,'','#s='+encodeURIComponent(id));sm.classList.add('open');document.getElementById('detail').innerHTML='<div class="card muted">Загрузка…</div>';document.querySelectorAll('#slist tr[data-id]').forEach(r=>r.classList.toggle('sel',r.dataset.id===id));detail();};
  sm.querySelector('.smx').onclick=closeSM;sm.addEventListener('mousedown',e=>{if(e.target===sm)closeSM();});
  window.__closeSM=closeSM;if(!window.__smEsc){window.__smEsc=1;document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!(document.getElementById('rmodal')||{classList:{contains:()=>0}}).classList.contains('open')){const s=document.getElementById('smodal');if(s&&s.classList.contains('open')&&window.__closeSM)window.__closeSM();}});}
  const hm=/^#s=(.+)$/.exec(location.hash);if(hm)CUR=decodeURIComponent(hm[1]);if(CUR)openSM(CUR);
  // сортировка списка: по умолчанию — дата собеседования по возрастанию (ближайшие сверху); без даты — всегда в конце
  const SCOLS=[['id','ID собеседования'],['cand','Кандидат'],['vac','Вакансия'],['date','Дата и время собеседования'],['status','Статус']];
  let SORT={k:'date',d:1};try{const v=JSON.parse(localStorage.getItem('aihr_sessions_sort')||'null');if(v&&SCOLS.some(c=>c[0]===v.k)&&(v.d===1||v.d===-1))SORT=v;}catch(e){}
  let FILT='all';try{const f=localStorage.getItem('aihr_sessions_filt');if(f==='all'||f==='decision')FILT=f;}catch(e){}
  const skey={id:s=>s.id||'',cand:s=>(s.candidate||'').toLowerCase(),vac:s=>(s.vacancy||'').toLowerCase(),date:s=>(typeof s.scheduled_ts==='number'?s.scheduled_ts:null),status:s=>(s.status||'').toLowerCase()};
  const isAwaitDec=s=>!!(s.awaits_decision||s.waiting==='decision'||/ожидает решения/i.test(s.status||''));
  const sortSS=list=>{const f=skey[SORT.k]||skey.date;return list.slice().sort((a,b)=>{const x=f(a),y=f(b);const ex=(x===null||x===''),ey=(y===null||y==='');
    if(ex!==ey)return ex?1:-1;let c=0;if(!ex)c=(typeof x==='number'?x-y:String(x).localeCompare(String(y),'ru'))*SORT.d;
    if(!c&&SORT.k!=='date'){const da=skey.date(a),db=skey.date(b);if(da!==db)c=da===null?1:db===null?-1:da-db;}
    return c||String(a.id).localeCompare(String(b.id));});};
  let lastSS=null;
  const slistEl=document.getElementById('slist');
  if(slistEl&&!slistEl.__sortWired){slistEl.__sortWired=1;slistEl.addEventListener('click',e=>{const th=e.target.closest('th[data-k]');if(!th)return;const k=th.dataset.k;
    SORT=SORT.k===k?{k,d:-SORT.d}:{k,d:1};try{localStorage.setItem('aihr_sessions_sort',JSON.stringify(SORT));}catch(_){}if(lastSS)render(lastSS);});}
  const filtEl=document.getElementById('sfilt');
  const syncFilt=()=>{filtEl.querySelectorAll('button').forEach(b=>b.classList.toggle('active',b.dataset.f===FILT));};
  syncFilt();
  filtEl.querySelectorAll('button').forEach(b=>b.onclick=()=>{FILT=b.dataset.f;try{localStorage.setItem('aihr_sessions_filt',FILT);}catch(_){}syncFilt();if(lastSS)render(lastSS);});
  const load=async()=>{try{const ss=await api('/api/app/sessions');lastSS=ss;render(ss);
    if(CUR&&!editing)detail();}catch(e){toast(e.message);}};
  const render=ss=>{
    const crFmt=v=>v?v.slice(8,10)+'.'+v.slice(5,7)+'.'+v.slice(0,4)+' '+v.slice(11,16):'';
    const nDec=(ss||[]).filter(isAwaitDec).length;
    const decBtn=filtEl.querySelector('[data-f="decision"]');
    if(decBtn)decBtn.textContent='Ожидающие решения'+(nDec?' ('+nDec+')':'');
    const view=FILT==='decision'?(ss||[]).filter(isAwaitDec):(ss||[]);
    const empty=FILT==='decision'
      ?'<p>Нет собеседований, ожидающих решения.</p>'
      :'<p>Пока нет собеседований.'+(can('launch')?' Создайте первое во вкладке «Новое собеседование».':' Сессии появятся, когда будут готовы отчёты.')+'</p>';
    // «● идёт» только по флагу сервера: бот во встрече или перезаходит (не waiting=ready на будущее)
    const liveMark=s=>can('control')&&s.is_live?' <span class="live" title="Бот AI-HR во встрече или переподключается">● идёт</span>':'';
    const lastLine=s=>(can('control')&&s.last_line?'<div class="small muted" style="max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">'+esc(s.last_line)+'</div>':'');
    const slh=view.length?'<table class="stbl"><thead><tr>'+SCOLS.map(([k,t])=>'<th class="sortable'+(SORT.k===k?' sorted':'')+'" data-k="'+k+'" title="Сортировать">'+t+' <span class="sarr">'+(SORT.k===k?(SORT.d>0?'▲':'▼'):'↕')+'</span></th>').join('')+'</tr></thead><tbody>'+sortSS(view).map(s=>'<tr data-id="'+s.id+'" class="'+(CUR===s.id?'sel':'')+'"><td class="sid">'+esc(s.id)+'</td><td>'+esc(s.candidate)+'<div class="small muted">создано '+esc(crFmt(s.created_at))+'</div>'+lastLine(s)+'</td><td>'+esc(s.vacancy)+'</td><td class="sdt">'+esc(s.scheduled||'-')+'</td><td><span class="chip '+STATUS_CLASS(s.status)+'">'+esc(s.status)+'</span>'+liveMark(s)+(s.busy?' <span class="spinner"></span>':'')+'</td></tr>').join('')+'</tbody></table>':empty;
    if(patchHTML(document.getElementById('slist'),slh,'slist'))document.querySelectorAll('#slist tr[data-id]').forEach(tr=>tr.onclick=()=>openSM(tr.dataset.id));};
  await load();timer=setInterval(load,4000);}

function schedHTML(S){if(!S||!S.jobs||!S.jobs.length)return '';
  const cls=x=>x==='выполнено'?'g':x==='запланировано'?'':x.startsWith('ошибка')?'r':'muted';
  let h='<h3>Расписание · начало '+esc(S.start)+' (Екб, UTC+5)</h3><table class="rt"><thead><tr><th>Событие</th><th>Когда (Екб, UTC+5)</th><th>Статус</th><th>Примечание</th></tr></thead><tbody>'+
    S.jobs.map(j=>'<tr><td>'+esc(j.label)+'</td><td>'+esc(j.due)+'</td><td><span class="badge '+cls(j.status)+'">'+esc(j.status)+'</span>'+(j.done&&j.status==='выполнено'?'<div class="small muted">'+esc(j.done)+'</div>':'')+'</td><td class="small">'+esc(j.info)+'</td></tr>').join('')+'</tbody></table>';
  h+='<div class="small muted">Почта: '+esc(S.mail_mode)+(S.cancelled?' · отменено при переносах: '+S.cancelled:'')+'</div>';
  if(S.mails&&S.mails.length)h+='<h3>Письма кандидату</h3><table class="rt"><thead><tr><th>Когда (Екб)</th><th>Письмо</th><th>Тема</th><th>Доставка</th></tr></thead><tbody>'+S.mails.map(m=>'<tr><td>'+esc(m.sent_at)+'</td><td>'+esc(m.label)+'</td><td>'+esc(m.subject)+'</td><td class="small">'+esc(m.delivery)+(m.error?' — '+esc(m.error):'')+'</td></tr>').join('')+'</tbody></table>';
  return h;}
function kv(obj,keys){return '<div class="kv">'+keys.filter(([k])=>obj[k]!==undefined&&obj[k]!==null&&obj[k]!=='').map(([k,t])=>'<div>'+t+'</div><div>'+esc(Array.isArray(obj[k])?obj[k].join('; '):obj[k])+'</div>').join('')+'</div>';}

async function detail(){const box=document.getElementById('detail');if(!box||!CUR)return;let d;
  try{d=await api('/api/app/sessions/'+CUR);}catch(e){box.innerHTML='<div class="card">'+esc(e.message)+'</div>';return;}
  const c=d.card,w=d.waiting||{};let h='';
  h+='<div class="card"><div class="row" style="justify-content:space-between"><h2 style="margin:0">'+esc(c.candidate)+' · '+esc(c.vacancy)+'</h2><span class="chip '+STATUS_CLASS(c.status)+'">'+esc(c.status)+'</span></div>';
  if(isAdmin())h+='<label class="small" style="display:block;text-align:right;margin-top:4px"><input type="checkbox" id="techt" style="width:auto" '+(tech()?'checked':'')+'> Технические детали</label>';if(tech())h+='<div class="small muted" style="margin-top:6px">Сессия '+esc(c.id)+(c.busy?' · <span class="spinner"></span> граф выполняется: <span class="mono">'+esc(c.stage)+'</span>':' · узел: <span class="mono">'+esc(c.stage||'—')+'</span>')+'</div>';
  if(c.error)h+='<div class="note" style="border-color:#c62828"><b>Шаг не выполнен.</b> '+esc(c.error)+(!c.busy&&can('control')?' <button class="btn ghost" id="bretry">Повторить шаг</button>':'')+(isAdmin()&&c.error_tech?'<details style="margin-top:8px"><summary class="small">Технические детали</summary><pre class="small" style="white-space:pre-wrap;max-height:320px;overflow:auto;margin:6px 0 0">'+esc(c.error_tech+(c.error_tb?'\n\n'+c.error_tb:''))+'</pre></details>':'')+'</div>';
  if(c.candidate_link)h+='<div class="row" style="margin-top:10px"><span class="muted">Ссылка кандидата:</span><a class="mono" target="_blank" href="'+c.candidate_link+'">'+location.origin+c.candidate_link+'</a><button class="btn ghost" id="cp">Копировать</button></div>';
  h+='</div>';
  if(d.prep){const p=d.prep;h+='<div class="card"><h2>'+T(1,'Подготовка','PreparationSubgraph')+'</h2>';
    if(p.hr_message)h+='<div class="note">'+esc(p.hr_message)+'</div>';
    h+=kv(d.task,[['vacancy','Вакансия'],['email','Email кандидата'],['interview_datetime','Дата и время'],['timezone','Часовой пояс'],['topics','Обязательные темы'],['key_questions','Ключевые вопросы HR'],['hr_rules','Правила HR'],['time_limit_min','Лимит, мин']]);
    if(p.scenario_saved){h+='<h3>Сохранённый сценарий ('+esc(p.scenario_source==='HR'?'сценарий HR':'составлен AI-HR, проверен валидатором')+')</h3><table><thead><tr><th>№</th><th>Тема</th><th>Вопрос</th><th>Источник</th></tr></thead><tbody>'+p.scenario_saved.map(q=>'<tr><td>'+q.n+'</td><td>'+esc(q.topic)+'</td><td>'+esc(q.question)+'</td><td>'+esc(q.source)+'</td></tr>').join('')+'</tbody></table>';}
    else if(c.busy)h+='<p class="muted"><span class="spinner"></span> AI-HR анализирует резюме и составляет вопросы'+(tech()?' (qwen3:4b-instruct)':'')+'…</p>';
    h+=qhHTML(d.question_history);
    if(tech()&&p.validation_log&&p.validation_log.length)h+='<details><summary class="small">Журнал валидации вопросов ('+p.validation_log.length+')</summary>'+p.validation_log.map(v=>'<div class="small">'+v.n+'. '+esc(v.question)+' — '+v.score+' '+(v.valid?'✓':'✗ '+esc(v.issues.join('; ')))+'</div>').join('')+'</details>';
    h+='</div>';}
  if(d.invitation){const i=d.invitation;h+='<div class="card"><h2>'+T(2,'Приглашение и согласие','InvitationAndConsentSubgraph')+'</h2>'+kv(i,[['to','Кому'],['vacancy','Вакансия'],['datetime','Дата и время'],['timezone','Часовой пояс'],['meeting_link','Видеозвонок'],['consent_form','Согласие'],['notice','Уведомление'],['delivery','Доставка'],['updated','Обновлено']]);
    const preStart=['arrival','consent','slot_wait','bot_wait','ready'].includes(w.kind);
    if(can('launch')&&preStart)h+='<div class="row" style="margin-top:10px;align-items:flex-end"><div><label for="rsd">Новая дата</label><input id="rsd" class="pk-field" style="max-width:150px" value="'+esc(AIHRPick.isoToRu((d.task||{}).interview_datetime))+'"></div><div><label for="rst">Новое время</label><input id="rst" class="pk-field pk-clock" style="max-width:110px" value="'+esc(((d.task||{}).interview_datetime||'').slice(11,16))+'"></div><button class="btn ghost" id="bresch">Перенести время</button><button class="btn r" id="bcancel">Отменить собеседование</button>'+(w.kind==='arrival'||w.kind==='consent'||w.kind==='slot_wait'||w.kind==='bot_wait'||w.kind==='ready'?'<button class="btn r" id="bnoshow">Кандидат не явился</button>':'')+'</div>';
    if(d.room&&d.room.mode){const R=d.room,B=R.bot||{};h+='<div class="note"><b>Видеосвязь:</b> '+(R.mode==='telemost'?'Яндекс Телемост · <a target="_blank" href="'+esc(R.join_url)+'">'+esc(R.join_url)+'</a>'+(R.bot_phase?' · <b>'+esc(R.bot_phase)+'</b>':'')+(B.status?' · бот AI-HR: '+esc(B.status):''):'резервная голосовая комната в браузере'+(R.fallback?' (Телемост был недоступен'+(tech()&&R.error?': '+esc(R.error):'')+')':''))+(tech()&&B.turns&&B.turns.length?'<div class="small muted">Задержка ответа бота, с: '+B.turns.map(t=>t.latency_s).join(', ')+'</div>':'')+'</div>';}
    h+=schedHTML(d.schedule);
    if(d.consents&&d.consents.length)h+='<h3>Записи согласия (FR-025)</h3>'+d.consents.map(x=>'<div class="small">'+(x.agreed?'✓ согласие':'✗ отказ')+' · '+esc(x.clicked_at)+' · '+esc(x.text_version)+' · '+esc(x.event)+' · '+esc(x.actor)+(x.test_only?' (тест)':'')+'</div>').join('');
    h+='</div>';}
  if(d.live&&(d.live.interview_started||['answer','ready','hr_control','reconnect'].includes(w.kind))){const L=d.live;const el=L.interview_started?Math.round((Date.now()/1000-L.interview_started)/60):0;
    h+='<div class="card"><h2>'+T(3,'Собеседование — контроль','InterviewSubgraph')+'</h2><div class="grid g3"><div><div class="muted small">Текущий вопрос</div>'+esc(w.kind==='ready'?'(ожидается «готов начать»)':((L.current_question||{}).question||'—'))+'</div><div><div class="muted small">Пройденные темы</div>'+esc((L.covered_topics||[]).join(', ')||'—')+' / '+esc((L.topics||[]).join(', '))+'</div><div><div class="muted small">Время</div>'+el+' из '+esc(L.time_limit_min)+' мин'+(L.end_reason?'<br>завершено: '+esc(L.end_reason):'')+'</div></div>';
    if(can('control')){h+='<div class="row" style="margin-top:12px"><button class="btn r" id="bint" '+((w.kind==='answer'||w.kind==='ready')&&!c.busy?'':'disabled')+'>Вмешаться (AI-HR замолкает)</button><button class="btn g" id="bret" '+(w.kind==='hr_control'&&!c.busy?'':'disabled')+'>Продолжить с AI-HR</button><button class="btn ghost" id="bend" '+(['answer','ready','hr_control'].includes(w.kind)&&!c.busy?'':'disabled')+'>Завершить звонок</button></div>';
      h+='<h3>Правка сценария во время собеседования (FR-021: применяется после текущего ответа)</h3><div class="row"><input id="en" type="number" min="1" style="max-width:80px" placeholder="№"><input id="eq" style="flex:1" placeholder="Новый текст вопроса"><button class="btn o" id="bedit">Сохранить правку</button></div>';
      if(L.pending_edits&&L.pending_edits.length)h+='<div class="small muted">Ожидают применения: '+L.pending_edits.map(e=>'№'+e.n+' «'+esc(e.question)+'»').join('; ')+'</div>';}
    h+='</div>';}
  if(d.messages||can('control')){const live=!!(d.live&&(d.live.interview_started||['answer','ready','hr_control','reconnect'].includes(w.kind)));
    h+='<div class="card"><h2>'+(live&&can('control')?'● Живая транскрипция':'Диалог и транскрипция')+'</h2><div class="log" id="livelog">'+(d.messages&&d.messages.length?d.messages.map(m=>'<div class="msg '+(m.speaker==='AI-HR'?'ai':m.speaker==='кандидат'?'c':'s')+'"><div class="small muted">'+fmtTime(m.ts)+' · '+esc(m.speaker)+(m.meta&&m.meta.channel==='chat'?' · чат':'')+(tech()&&m.meta&&m.meta.confidence!=null?' · уверенность ASR '+m.meta.confidence:'')+(tech()&&m.meta&&m.meta.asr_seconds!=null?' · ASR '+m.meta.asr_seconds+' с':'')+'</div>'+esc(m.text)+'</div>').join(''):'<span class="muted">Реплик пока нет</span>')+'</div>';
    if(live&&can('control'))h+='<div class="row" style="margin-top:8px"><button class="btn r" id="bint2" '+((w.kind==='answer'||w.kind==='ready')&&!c.busy?'':'disabled')+'>Вмешаться</button><button class="btn g" id="bret2" '+(w.kind==='hr_control'&&!c.busy?'':'disabled')+'>Продолжить</button><button class="btn ghost" id="bend2" '+(['answer','ready','hr_control'].includes(w.kind)&&!c.busy?'':'disabled')+'>Завершить</button></div>';
    const f=d.files||{};const fl=Object.entries(f);h+='<div class="row" style="margin-top:10px">'+(fl.length?fl.map(([k,u])=>'<a class="btn ghost" href="'+u+'">'+esc(k.replace('transcript_','транскрипция .').replace('interview.','запись .'))+'</a>').join(''):'<span class="small muted">Файлы транскрипции (SRT/WebVTT/JSON/TXT) и записи (M4A, MP4) появятся после завершения звонка.</span>')+'</div></div>';}
  const needDec=!!(w.kind==='decision'||c.awaits_decision||/ожидает решения/i.test(d.decision_status||'')||/ожидает решения/i.test(c.status||''));
  if(needDec||d.decision_status||d.manager_decision){h+='<div class="card"><h2>'+T(4,'Решение','CompletionAndReportsSubgraph → manager_decision')+'</h2>';
    if(d.decision_status)h+='<p>Статус: <span class="chip '+STATUS_CLASS(d.decision_status)+'">'+esc(d.decision_status)+'</span></p>';
    if(d.manager_decision)h+='<p class="small muted">'+esc(d.manager_decision.by)+' · '+esc(fmtDT(d.manager_decision.at))+' · «'+esc(d.manager_decision.reply)+'» '+esc(d.manager_decision.comment)+'</p>';
    if(needDec&&can('decision')){h+='<div class="note">AI-HR не даёт рекомендаций о найме (FR-015, FR-019). Решение принимает человек.'+(d.manager_decision&&/без решения/i.test(d.manager_decision.reply||'')?' Можно зафиксировать «да» или «нет» поверх «без решения».':'')+'</div><textarea id="dcom" placeholder="Комментарий к решению"></textarea><div class="row" style="margin-top:8px"><button class="btn g" data-dec="да">Прошёл первичное собеседование</button><button class="btn r" data-dec="нет">Не прошёл</button><button class="btn ghost" data-dec="без решения">Без решения</button></div>';}
    h+='</div>';}
  if(d.reports&&d.reports.length)h+=reportsBlock(d);
  if(d.scores&&Object.keys(d.scores).length&&!(d.reports||[]).length)h+='';
  if(can('review')&&d.reports&&d.reports.length){h+='<div class="card"><h2>Проверка отчёта и качество агента</h2><div class="grid g2"><div><h3>Результат проверки отчёта (FR-017)</h3><textarea id="rvc" placeholder="Комментарий"></textarea><div class="row" style="margin-top:6px"><button class="btn g" id="racc">Принять</button><button class="btn r" id="rrej">Отклонить</button></div>'+(d.reviews||[]).map(r=>'<div class="small">'+(r.accept?'✓ принят':'✗ отклонён')+' · '+esc(r.author)+' · '+esc(r.created_at)+' · '+esc(r.comment)+'</div>').join('')+'</div><div><h3>Пожелания и рейтинг агента 0–100 (FR-032)</h3><textarea id="fbt" placeholder="Пожелания по работе AI-HR"></textarea><div class="row" style="margin-top:6px"><input id="fbr" type="number" min="0" max="100" style="max-width:100px" placeholder="0–100"><button class="btn o" id="fbs">Сохранить</button></div>'+(d.feedback||[]).map(f=>'<div class="small">'+f.rating+'/100 · '+esc(f.author)+' · '+esc(f.created_at)+' · '+esc(f.text)+'</div>').join('')+'</div></div></div>';}
  if(d.notifications&&d.notifications.length)h+='<div class="card"><h2>Уведомления</h2>'+d.notifications.map(n=>'<div class="small">'+esc(n.created_at)+' · '+esc(n.to_role)+' · '+esc(n.channel)+' — '+esc(n.text)+'</div>').join('')+'</div>';
  if(tech()&&d.route&&d.route.length)h+='<div class="card"><details><summary><b>Маршрут по узлам графа</b> ('+d.route.length+' шагов)</summary>'+d.route.map((r,i)=>'<div class="small mono">'+(i+1)+'. '+esc((r||[]).join(' → '))+'</div>').join('')+'</details></div>';
  if(editing)return;if(patchHTML(box,h,'detail:'+CUR))bindDetail(d);}

function isAdmin(){return !!(ME&&ME.role==='admin');}
function tech(){return isAdmin()&&localStorage.getItem('aihr_tech')!=='0';}
function T(n,title,techPart){return tech()?(n?n+'. ':'')+title+(techPart?' ('+techPart+')':''):title;}
function fmtDT(x){if(x==null||x==='')return '';let d=null;if(typeof x==='number')d=new Date(x*1000);
  else if(/^\d{4}-\d\d-\d\dT.*(Z|[+-]\d\d:?\d\d)$/.test(x))d=new Date(x);
  if(!d||isNaN(d))return String(x);return d.toLocaleString('ru-RU',{timeZone:'Asia/Yekaterinburg',day:'2-digit',month:'2-digit',year:'numeric',hour:'2-digit',minute:'2-digit'})+' (Екб, UTC+5)';}
const LABELS={session_status:'Статус сессии',full_scenario:'Сценарий интервью',scenario_versions:'Версии сценария',at_question:'С вопроса №',scenario:'Сценарий',
  n:'№',topic:'Тема',question:'Вопрос',focus:'Фокус вопроса',source:'Источник',key_hr:'Ключевой вопрос HR',questions_answers:'Вопросы и ответы',answer:'Ответ',
  followups:'Уточняющие вопросы',unintelligible:'Неразборчиво',candidate_questions:'Вопросы кандидата и ответы AI-HR',version:'Версия базы знаний',forwarded_to_hr:'Передан HR',
  summary:'Краткое содержание',scores:'Оценки (0–100)',answers:'Ответы',name:'Показатель',score:'Оценка',basis:'Основание',fragment:'Фрагмент ответа',description:'Описание показателя',
  behavior:'Поведение',interest:'Заинтересованность',knowledge:'Знания',sections:'Разделы отчёта',experience:'Опыт',skills:'Навыки',projects:'Проекты',
  motivation:'Мотивация и ожидания',conditions:'Коллектив, льготы и условия работы',salary_wishes:'Пожелания по зарплате',hr_questions:'Вопросы для HR-специалиста',
  unintelligible_for_hr:'Неразборчивые фрагменты для проверки HR',forwarded_candidate_questions:'Вопросы кандидата, переданные HR',incomplete_answers:'Неполные ответы после обрыва связи',
  technical_issues:'Технические сбои',hr_interventions:'Вмешательства HR',event:'Событие',saved_step:'Шаг',by:'Кто',score_descriptions:'Описания показателей',
  hiring_recommendation:'Рекомендация о найме',duration:'Длительность',covered_topics:'Пройденные темы',missed_topics:'Непройденные темы',incompleteness_reasons:'Причины неполноты',
  hr_review_required:'Нужна проверка HR',hr_review_note:'Комментарий для HR',technical_issues_and_ai_stops:'Сбои и остановки AI-HR',at:'Время',reply:'Ответ',comment:'Комментарий',
  status:'Статус',text:'Текст',confidence:'Уверенность распознавания'};
const TECH_KEYS=new Set(['scenario_versions','version','score_descriptions','saved_step','focus','description','confidence']);
const VALUE_RU={INVITED:'Приглашение отправлено',COMPLETED:'Завершена',INCOMPLETE:'Неполная',PASSED:'Прошёл',FAILED:'Не прошёл'};
function label(k){if(LABELS[k])return LABELS[k];const s=String(k).replace(/_/g,' ');return s.charAt(0).toUpperCase()+s.slice(1);}
function showKey(k){return tech()||!TECH_KEYS.has(k);}
function badge(src){const s=String(src||'');if(/^(AI-HR|AI|ИИ)$/i.test(s))return '<span class="badge ai">ИИ</span>';if(/HR|правк/i.test(s))return '<span class="badge hr">HR</span>';return esc(s);}
function txt(s){let h=esc(VALUE_RU[s]||s);h=h.replace(/\[AI-HR\]/g,'<span class="badge ai">ИИ</span>').replace(/\[правка HR\]/g,'<span class="badge hr">HR</span>');if(!tech())h=h.replace(/\[тема:[^\]]*\]\s*/g,'');return h;}
function renderVal(v,k){if(k==='score'&&v==null)return scChip(null);if(v==null||v==='')return k==='hiring_recommendation'?'не даётся — решение принимает человек':'<span class="muted">нет данных</span>';
  if(typeof v==='boolean')return v?'да':'нет';
  if(k==='source')return badge(v);
  if(k==='score'&&(typeof v==='number'||v===null))return scChip(v);
  if(Array.isArray(v)){if(!v.length)return '<span class="muted">—</span>';
    if(v.every(x=>x!==null&&typeof x==='object'&&!Array.isArray(x))){if(v.some(x=>Object.values(x).some(y=>Array.isArray(y)&&y.length&&typeof y[0]==='object')))return '<table class="rt sub"><tbody>'+v.map((x,i)=>'<tr><th style="width:34px;min-width:34px;text-align:center">'+(i+1)+'</th><td>'+kvTable(x)+'</td></tr>').join('')+'</tbody></table>';return objTable(v);}
    return v.length===1?renderVal(v[0]):'<ul>'+v.map(x=>'<li>'+renderVal(x)+'</li>').join('')+'</ul>';}
  if(typeof v==='object'){const vals=Object.values(v);
    if(vals.length&&vals.every(x=>x&&typeof x==='object'&&!Array.isArray(x)&&'score' in x))return objTable(vals);
    return kvTable(v);}
  return txt(v);}
function kvTable(o){const rows=Object.entries(o).filter(([k])=>showKey(k));if(!rows.length)return '<span class="muted">—</span>';
  return '<table class="rt"><tbody>'+rows.map(([k,x])=>'<tr><th>'+esc(label(k))+'</th><td>'+renderVal(x,k)+'</td></tr>').join('')+'</tbody></table>';}
function objTable(arr){const cols=[];arr.forEach(x=>Object.keys(x).forEach(k=>{if(!cols.includes(k)&&showKey(k))cols.push(k);}));
  return '<table class="rt sub"><thead><tr>'+cols.map(c=>'<th>'+esc(label(c))+'</th>').join('')+'</tr></thead><tbody>'+
    arr.map(x=>'<tr>'+cols.map(c=>'<td'+(c==='n'||c==='score'?' class="num"':'')+'>'+(x[c]===undefined?'':renderVal(x[c],c))+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
function reportsBlock(d){const kinds=[...new Set(d.reports.map(r=>r.kind))];if(!repTab||!d.reports.find(r=>r.id===repTab))repTab=d.reports.filter(r=>r.kind===kinds[0]).slice(-1)[0].id;
  const cur=d.reports.find(r=>r.id===repTab);let h='<div class="card"><h2>Отчёты</h2><div class="tabs">'+d.reports.map(r=>'<button data-rep="'+r.id+'" class="'+(r.id===repTab?'active':'')+'">'+(r.kind==='hr'?'HR-отчёт':'Управленческий')+' v'+r.version+' · '+(r.source==='AI'?'ИИ':esc(r.source))+'</button>').join('')+'</div>';
  h+='<div class="small muted">'+esc(cur.author)+' · '+esc(cur.created_at)+(cur.short?' · краткая версия (срок хранения)':'')+'</div><div class="row" style="margin:8px 0">'+(cur.docx?'<a class="btn ghost" href="/api/app/reports/'+cur.id+'/docx">DOCX</a>':'')+(cur.pdf?'<a class="btn ghost" href="/api/app/reports/'+cur.id+'/pdf">PDF</a>':'')+(can('control')?'<button class="btn o" id="redit">Исправить → новая версия</button>':'')+'</div>';
  h+='<div id="repbody">'+kvTable(cur.content)+'</div></div>';return h;}
function editor(rep){editing=rep;const box=document.getElementById('repbody');
  box.innerHTML='<div class="note">Правка сохраняется как версия человека с автором и временем (FR-022); AI-версия не перезаписывается.</div>'+Object.entries(rep.content).map(([k,v])=>'<label>'+esc(label(k))+'</label><textarea data-k="'+esc(k)+'" data-t="'+(typeof v==='string'?'s':Array.isArray(v)&&v.every(x=>typeof x==='string')?'l':'j')+'" rows="'+(typeof v==='string'?3:6)+'">'+esc(typeof v==='string'?v:Array.isArray(v)&&v.every(x=>typeof x==='string')?v.join('\n'):JSON.stringify(v,null,1))+'</textarea>').join('')+'<div class="row" style="margin-top:8px"><button class="btn g" id="rsave">Сохранить новую версию</button><button class="btn ghost" id="rcancel">Отмена</button></div>';
  document.getElementById('rcancel').onclick=()=>{editing=null;detail();};
  document.getElementById('rsave').onclick=async()=>{const out={};try{box.querySelectorAll('textarea').forEach(t=>{const k=t.dataset.k;out[k]=t.dataset.t==='s'?t.value:t.dataset.t==='l'?t.value.split('\n').filter(Boolean):JSON.parse(t.value);});}catch(e){return toast('Ошибка JSON в поле: '+e.message);}
    try{const r=await api('/api/app/sessions/'+CUR+'/reports/'+rep.kind,{json:{content:out}});toast('Сохранена версия v'+r.version);editing=null;repTab=null;detail();}catch(e){toast(e.message);}};}
function bindDetail(d){const $=id=>document.getElementById(id);const act=async(body,msg)=>{try{await api('/api/app/sessions/'+CUR+'/control',{json:body});toast(msg);detail();}catch(e){toast(e.message);}};
  if($('techt'))$('techt').onchange=e=>{localStorage.setItem('aihr_tech',e.target.checked?'1':'0');detail();};
  if($('cp'))$('cp').onclick=()=>{navigator.clipboard&&navigator.clipboard.writeText(location.origin+d.card.candidate_link);toast('Ссылка скопирована');};
  if($('rsd')&&!$('rsd').dataset.pk){$('rsd').dataset.pk=1;AIHRPick.attachDate($('rsd'));AIHRPick.attachTime($('rst'));}
  if($('bresch'))$('bresch').onclick=async()=>{const DT=AIHRPick.combine($('rsd'),$('rst'));let el=$('rserr');if(!el){el=document.createElement('div');el.id='rserr';el.className='small ferr';$('bresch').insertAdjacentElement('afterend',el);}el.textContent='';$('rsd').classList.remove('invalid');$('rst').classList.remove('invalid');if(DT.error){el.textContent=DT.error;return toast(DT.error);}try{await api('/api/app/sessions/'+CUR+'/control',{json:{action:'reschedule',datetime:DT.value}});toast('Время перенесено: напоминания и вход бота пересчитаны, кандидату отправлено обновлённое приглашение');detail();}catch(e){el.textContent=e.message;$('rsd').classList.add('invalid');$('rst').classList.add('invalid');toast(e.message,7000);}};
  if($('bretry'))$('bretry').onclick=()=>act({action:'retry'},'Шаг запущен повторно — продолжаем с сохранённого места');
  if($('bcancel'))$('bcancel').onclick=()=>{if(!confirm('Вы действительно хотите отменить собеседование?'))return;act({action:'cancel'},'Собеседование отменено, кандидату отправлено уведомление');};
  if($('bnoshow'))$('bnoshow').onclick=()=>act({action:'no_show'},'Отмечено: кандидат не явился');
  if($('bint'))$('bint').onclick=()=>act({action:'intervene'},'AI-HR замолчал, разговор ведёт сотрудник');
  if($('bret'))$('bret').onclick=()=>act({action:'resume_ai'},'AI-HR продолжает с сохранённого шага');
  if($('bend'))$('bend').onclick=()=>confirm('Завершить звонок?')&&act({action:'end_call'},'Звонок завершается');
  if($('bint2'))$('bint2').onclick=()=>act({action:'intervene'},'AI-HR замолчал, разговор ведёт сотрудник');
  if($('bret2'))$('bret2').onclick=()=>act({action:'resume_ai'},'AI-HR продолжает с сохранённого шага');
  if($('bend2'))$('bend2').onclick=()=>confirm('Завершить звонок?')&&act({action:'end_call'},'Звонок завершается');
  const ll=$('livelog');if(ll)ll.scrollTop=ll.scrollHeight;
  if($('bedit'))$('bedit').onclick=()=>act({action:'edit_question',n:+$('en').value,question:$('eq').value},'Правка сохранена, будет применена после ответа');
  document.querySelectorAll('[data-dec]').forEach(b=>b.onclick=async()=>{try{await api('/api/app/sessions/'+CUR+'/decision',{json:{decision:b.dataset.dec,comment:($('dcom')||{}).value||''}});toast('Решение передано в граф');detail();}catch(e){toast(e.message);}});
  document.querySelectorAll('[data-rep]').forEach(b=>b.onclick=()=>{repTab=+b.dataset.rep;detail();});
  if($('redit'))$('redit').onclick=()=>editor(d.reports.find(r=>r.id===repTab));
  const rv=async a=>{try{await api('/api/app/sessions/'+CUR+'/review',{json:{accept:a,comment:$('rvc').value}});toast('Сохранено');detail();}catch(e){toast(e.message);}};
  if($('racc'))$('racc').onclick=()=>rv(true);if($('rrej'))$('rrej').onclick=()=>rv(false);
  if($('fbs'))$('fbs').onclick=async()=>{try{await api('/api/app/sessions/'+CUR+'/feedback',{json:{text:$('fbt').value,rating:parseInt($('fbr').value)}});toast('Пожелания сохранены');detail();}catch(e){toast(e.message);}};}

// ------------------------------------------------------------------ new session
async function newView(){VACS=await api('/api/app/vacancies');PICK=null;UPLOAD=null;const m=document.getElementById('main');
  const topics=['опыт','навыки','проекты','мотивация','условия работы и ожидания'];
  m.innerHTML='<div class="grid g2"><div class="card"><h2>1. Кандидат и резюме</h2><div class="tabs"><button class="active" data-src="corpus">Из корпуса (6000 резюме)</button><button data-src="file">Загрузить файл</button></div><div id="srcbox"></div><div id="picked" class="note" style="display:none"></div></div>'+
  '<div class="card"><h2>2. Задание на собеседование</h2><label>Вакансия HireOS</label><select id="vac">'+VACS.map(v=>'<option value="'+v.id+'">'+esc(v.title)+(v.company?' · '+esc(v.company):'')+'</option>').join('')+'</select><div id="vacinfo" class="small muted"></div>'+
  '<details style="margin-top:6px"><summary class="small">+ новая вакансия</summary><input id="nvt" placeholder="Название"><textarea id="nvr" placeholder="Требования (через ;)"></textarea><textarea id="nvd" placeholder="Обязанности"></textarea><button class="btn ghost" id="nvb">Добавить вакансию</button></details>'+
  '<div class="grid g2"><div><label for="email">Email кандидата <span class="req">*</span></label><input id="email" type="email" required autocomplete="off" placeholder="candidate@mail.ru" value=""><div class="small ferr" id="emailerr"></div></div><div><label for="cname">ФИО кандидата <span class="req">*</span></label><input id="cname" required autocomplete="off" placeholder="Иванов Иван Иванович" value=""><div class="small ferr" id="cnameerr"></div></div></div>'+
  '<div class="grid g4"><div><label for="dtd">Дата <span class="req">*</span></label><input id="dtd" class="pk-field" required placeholder="ДД.ММ.ГГГГ" value=""></div><div><label for="dtt">Время <span class="req">*</span></label><input id="dtt" class="pk-field pk-clock" required placeholder="ЧЧ:ММ" value=""></div><div><label>Часовой пояс</label><input id="tz" value="Asia/Yekaterinburg (UTC+5)"></div><div><label for="lim">Лимит, мин</label><input id="lim" class="pk-field pk-clock" inputmode="numeric" value="30"></div></div><div class="small" id="dterr" style="color:#c0392b;min-height:1.2em"></div>'+
  '<label>Обязательные темы (FR-027: можно убрать или добавить)</label><div id="tops" class="row">'+topics.map(t=>'<label class="row" style="margin:0;color:#111"><input type="checkbox" checked value="'+t+'" style="width:auto"> '+t+'</label>').join('')+'</div><input id="extra" placeholder="Дополнительные темы через ;">'+
  '<label>Ключевые вопросы HR (необязательно, FR-003) — по одному в строке</label><textarea id="kq"></textarea><label>Правила HR-специалиста</label><textarea id="rules">Спрашивать о конкретных задачах и результатах.</textarea>'+
  '<label>Готовый сценарий (необязательно) — вопросы по одному в строке; пусто — AI-HR составит сам</label><textarea id="scn"></textarea>'+
  '<div class="row" style="margin-top:12px"><button class="btn o" id="go">Запустить подготовку и отправить приглашение</button></div><label for="vmode">Видеосвязь</label><select id="vmode" style="max-width:520px"><option value="telemost">Яндекс Телемост — бот AI-HR проводит звонок (по умолчанию)</option><option value="browser">Резервная голосовая комната в браузере</option></select><p class="small muted">Встреча в Яндекс Телемосте создаётся по-настоящему, бот AI-HR входит в неё и ведёт голосовое собеседование. Почта и HireOS в этой версии смоделированы: письмо-приглашение показывается в приложении и у кандидата по ссылке.</p></div></div>';
  const showVac=()=>{const v=VACS.find(x=>x.id===document.getElementById('vac').value)||{};document.getElementById('vacinfo').textContent='Требования: '+(v.requirements||[]).join('; ');};
  document.getElementById('vac').onchange=()=>{showVac();if(document.querySelector('[data-src].active').dataset.src==='corpus')corpusBox();};showVac();
  document.querySelectorAll('[data-src]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-src]').forEach(x=>x.classList.remove('active'));b.classList.add('active');b.dataset.src==='corpus'?corpusBox():fileBox();});
  document.getElementById('nvb').onclick=async()=>{try{const v=await api('/api/app/vacancies',{json:{title:nvt.value,requirements:nvr.value,responsibilities:nvd.value}});toast('Вакансия добавлена');VACS=await api('/api/app/vacancies');newView();}catch(e){toast(e.message);}};
  AIHRPick.attachDate(document.getElementById('dtd'));AIHRPick.attachTime(document.getElementById('dtt'));AIHRPick.attachDuration(document.getElementById('lim'),{min:5,max:180});
  ['dtd','dtt'].forEach(id=>document.getElementById(id).addEventListener('change',()=>{const r=AIHRPick.combine(document.getElementById('dtd'),document.getElementById('dtt'));document.getElementById('dterr').textContent=r.error||'';}));
  ['email','cname','dtd','dtt'].forEach(id=>{const el=document.getElementById(id);const clr=()=>{el.classList.remove('invalid');if(id==='email')document.getElementById('emailerr').textContent='';if(id==='cname')document.getElementById('cnameerr').textContent='';};el.addEventListener('input',clr);el.addEventListener('change',clr);});
  document.getElementById('go').onclick=launch;corpusBox();}
async function corpusBox(){const b=document.getElementById('srcbox');
  b.innerHTML='<div class="row"><input id="cq" type="search" placeholder="Слова из резюме: 1С, бухгалтер, склад, аналитик…"><button class="btn" id="cs">Найти</button></div>'+
    '<div class="row" style="margin-top:6px"><select id="ccat" style="max-width:260px"><option value="">Все сферы</option></select><button class="btn ghost" id="cvac" title="Искать по требованиям выбранной вакансии">Подобрать под вакансию</button></div>'+
    '<div id="cinfo" class="small muted" style="margin:6px 0">Поиск…</div><div id="hits" class="cands"></div>';
  let cats=false;
  const run=async(byVac)=>{const q=byVac?'':document.getElementById('cq').value.trim();if(byVac)document.getElementById('cq').value='';
    const info=document.getElementById('cinfo');info.textContent='Ищу…';
    try{const r=await api('/api/app/corpus/search?q='+encodeURIComponent(q)+'&vacancy_id='+encodeURIComponent(document.getElementById('vac').value)+'&category='+encodeURIComponent(document.getElementById('ccat').value));
      if(!cats){cats=true;document.getElementById('ccat').insertAdjacentHTML('beforeend',(r.stats.categories||[]).map(c=>'<option>'+esc(c)+'</option>').join(''));}
      const used=r.query||r.used_query;
      info.textContent=used?'Найдено '+r.total_matches+' из '+r.stats.total+' резюме по «'+used+'»'+(r.by_vacancy?' (требования вакансии)':'')+' · показано '+r.hits.length+'.':'Корпус: '+r.stats.total+' резюме. Введите слова из резюме для поиска.';
      const box=document.getElementById('hits');
      box.innerHTML=r.hits.length?r.hits.map(h=>'<div class="cand'+(PICK===h.candidate_id?' active':'')+'" data-cid="'+h.candidate_id+'"><div class="cand-main"><div class="t">Кандидат №'+h.candidate_id+' · '+esc(h.category||'')+'</div>'+
        (h.matched_terms&&h.matched_terms.length?'<div class="s">совпало: '+esc(h.matched_terms.join(', '))+'</div>':'')+'<div class="s">'+hl(h.snippet,h.matched_terms)+'</div></div>'+
        '<button class="cand-open" type="button" title="Открыть полное резюме" aria-label="Открыть полное резюме">›</button></div>').join(''):'<div class="muted small">Ничего не найдено — попробуйте другие слова или «Все сферы».</div>';
      box.querySelectorAll('.cand').forEach(el=>{const h=r.hits.find(x=>x.candidate_id===+el.dataset.cid);
        el.querySelector('.cand-open').onclick=ev=>{ev.stopPropagation();openResume(h);};
        el.onclick=()=>{PICK=h.candidate_id;UPLOAD=null;box.querySelectorAll('.cand').forEach(x=>x.classList.remove('active'));el.classList.add('active');
          const p=document.getElementById('picked');p.style.display='block';p.innerHTML='✓ Выбран кандидат №'+h.candidate_id+' · '+esc(h.category||'')+' <button class="btn ghost" id="pkopen" style="padding:2px 8px">Полное резюме ›</button>';
          document.getElementById('pkopen').onclick=()=>openResume(h);};});
    }catch(e){info.textContent='Ошибка поиска: '+e.message;}};
  document.getElementById('cs').onclick=()=>run(false);
  document.getElementById('cq').addEventListener('keydown',e=>{if(e.key==='Enter')run(false);});
  document.getElementById('ccat').onchange=()=>run(!document.getElementById('cq').value.trim());
  document.getElementById('cvac').onclick=()=>run(true);
  run(true);}
// подсветка как на старом сайте: слово и его окончания
function hl(text,terms){let h=esc(text||'');const ws=(terms||[]).filter(t=>t&&!String(t).startsWith('категория:')).sort((a,b)=>b.length-a.length);
  for(const w of ws){const re=new RegExp('('+String(w).replace(/[.*+?^$&{}()|[\]\\]/g,'\\$&')+'[а-яёa-z]*)','gi');h=h.replace(re,'<mark>$1</mark>');}return h;}
async function openResume(h){let ov=document.getElementById('rmodal');
  if(!ov){document.body.insertAdjacentHTML('beforeend','<div class="rmodal" id="rmodal" role="dialog" aria-modal="true" aria-labelledby="rmtitle"><div class="rmbox"><header><h2 id="rmtitle"></h2><button class="rmx" type="button" aria-label="Закрыть">×</button></header><div class="rmmeta small muted" id="rmmeta"></div><div class="rmbody" id="rmbody"></div><footer><button class="btn ghost" id="rmclose" type="button">Закрыть</button><button class="btn o" id="rmpick" type="button">Выбрать этого кандидата</button></footer></div></div>');
    ov=document.getElementById('rmodal');const close=()=>ov.classList.remove('open');
    ov.addEventListener('click',e=>{if(e.target===ov)close();});ov.querySelector('.rmx').onclick=close;document.getElementById('rmclose').onclick=close;
    document.addEventListener('keydown',e=>{if(e.key==='Escape'&&ov.classList.contains('open'))close();});}
  document.getElementById('rmtitle').textContent='Резюме · кандидат №'+h.candidate_id;
  document.getElementById('rmmeta').textContent=(h.category||'')+(h.matched_terms&&h.matched_terms.length?' · подсвечены слова поиска: '+h.matched_terms.join(', '):'');
  document.getElementById('rmbody').textContent='Загрузка…';ov.classList.add('open');
  document.getElementById('rmpick').onclick=()=>{ov.classList.remove('open');const el=document.querySelector('.cand[data-cid="'+h.candidate_id+'"]');if(el)el.click();};
  try{const r=await api('/api/app/corpus/'+h.candidate_id);document.getElementById('rmbody').innerHTML=hl(r.document,h.matched_terms);
    const m=document.querySelector('#rmbody mark');if(m)m.scrollIntoView({block:'center'});}catch(e){document.getElementById('rmbody').textContent=e.message;}}
// оценки по 100-балльной шкале с цветом (как на старом сайте)
function scChip(v,title){if(v==null||v==='')return '<span class="sc n" title="нет данных">—</span>';const x=Math.round(+v);const c=x>=80?'g':x>=50?'y':'r';return '<span class="sc '+c+'"'+(title?' title="'+esc(title)+'"':'')+'>'+x+'<small>/100</small></span>';}
function qhHTML(Q){if(!Q||!Q.length)return '';
  let h='<h3>История версий вопросов: критик → редактор → повторная проверка</h3><div class="small muted" style="margin-bottom:6px">Оценка качества вопроса по 100-балльной шкале: <span class="sc g">80–100</span> хорошо · <span class="sc y">50–79</span> есть замечания · <span class="sc r">0–49</span> слабый вопрос.</div>';
  h+=Q.map(q=>'<details class="qh"'+(q.rewrites?' open':'')+'><summary><b>№'+q.n+'</b>'+(q.topic?' · '+esc(q.topic):'')+' <span class="qtrail">'+(q.scores.length?q.scores.map(s=>scChip(s)).join('<span class="arr">→</span>'):'<span class="muted small">без проверки</span>')+'</span>'+(q.rewrites?' <span class="badge hr">правок: '+q.rewrites+'</span>':'')+'<div class="small qfinal">'+esc(q.final)+'</div></summary>'+
    (q.versions.length?'<table class="rt sub"><thead><tr><th>Версия</th><th>Формулировка</th><th>Оценка критика</th><th>Замечания</th></tr></thead><tbody>'+q.versions.map(v=>'<tr><td>'+esc(v.label)+(v.accepted?'<div class="small" style="color:#166534">✓ принят</div>':'')+(v.chosen?'<div><span class="badge" style="background:#14213d;color:#fff">выбран</span></div>':'')+'</td><td>'+(v.changed?esc(v.question):'<span class="muted">'+esc(v.question)+'</span>')+'</td><td class="num">'+scChip(v.score)+'</td><td class="small">'+(v.issues.length?'<ul>'+v.issues.map(i=>'<li>'+esc(i)+'</li>').join('')+'</ul>':'<span class="muted">замечаний нет</span>')+'</td></tr>').join('')+'</tbody></table>':'')+
    '<div class="small muted">Итог: '+esc(q.status)+'</div></details>').join('');
  return h;}
function fileBox(){const b=document.getElementById('srcbox');b.innerHTML='<label>Резюме PDF, DOCX или TXT (FR-001: не короче 50 символов, файл и кодировка целы)</label><input type="file" id="rf" accept=".pdf,.docx,.txt"><div id="rres" style="margin-top:8px"></div>';
  document.getElementById('rf').onchange=async e=>{const f=e.target.files[0];if(!f)return;const fd=new FormData();fd.append('file',f);try{const r=await api('/api/app/resumes',{method:'POST',body:fd});
    const p=document.getElementById('picked');p.style.display='block';
    if(r.ok){UPLOAD=r.resume_file;PICK=null;p.innerHTML='✓ Резюме принято: '+r.chars+' символов'+(r.name?', имя: '+esc(r.name):'')+'<div class="small muted">'+esc(r.preview.slice(0,300))+'…</div>';}
    else{UPLOAD=null;p.innerHTML='<b style="color:#c62828">✗ Резюме отклонено:</b> '+esc(r.reason)+'. Замените файл.';}}catch(err){toast(err.message);}};}
async function launch(){const $=id=>document.getElementById(id);
  const topics=[...document.querySelectorAll('#tops input:checked')].map(i=>i.value).concat($('extra').value.split(';').map(s=>s.trim()).filter(Boolean));
  const mark=(id,bad)=>$(id).classList.toggle('invalid',!!bad);
  const em=$('email').value.trim();const emErr=!em?'Укажите email кандидата':!/^[^@\s]+@[^@\s]+\.[^@\s]{2,}$/.test(em)?'Некорректный email (пример: candidate@mail.ru)':'';
  mark('email',emErr);$('emailerr').textContent=emErr;
  const fio=$('cname').value.trim();const fioErr=!fio?'Укажите ФИО кандидата':/^кандидат\s*№?\s*\d+\s*$/i.test(fio)?'Укажите настоящее ФИО, а не номер из корпуса':'';
  mark('cname',fioErr);$('cnameerr').textContent=fioErr;
  const noD=!$('dtd').value.trim(),noT=!$('dtt').value.trim();mark('dtd',noD);mark('dtt',noT);
  let dErr=noD&&noT?'Укажите дату и время собеседования':noD?'Укажите дату собеседования':noT?'Укажите время собеседования':'';
  const DT=dErr?{}:AIHRPick.combine($('dtd'),$('dtt'));if(!dErr&&DT.error){dErr=DT.error;mark('dtd',1);mark('dtt',1);}
  $('dterr').textContent=dErr;
  if(emErr||fioErr||dErr){toast(emErr||fioErr||dErr);return;}
  const LIM=+$('lim').value;if(!(LIM>=5&&LIM<=180)){toast('Лимит: от 5 до 180 минут');return;}
  const body={vacancy_id:$('vac').value,email:$('email').value,candidate_name:fio,interview_datetime:DT.value,timezone:$('tz').value,time_limit_min:LIM,video_mode:($('vmode')||{}).value||'telemost',
    topics,key_questions:$('kq').value.split('\n').filter(s=>s.trim()),hr_rules:$('rules').value,scenario:$('scn').value.split('\n').filter(s=>s.trim())};
  if(PICK!=null)body.corpus_id=PICK;else if(UPLOAD)body.resume_file=UPLOAD;else return toast('Выберите кандидата из корпуса или загрузите пригодное резюме');
  try{const r=await api('/api/app/sessions',{json:body});toast('Подготовка запущена');VIEW='sessions';CUR=r.session_id;renderShell();}catch(e){if(e.status===409||/Время занято|Дата и время/.test(e.message)){mark('dtd',1);mark('dtt',1);$('dterr').textContent=e.message;}toast(e.message,7000);}}

// ------------------------------------------------------------------ summary, settings
async function summaryView(){const s=await api('/api/app/summary');document.getElementById('main').innerHTML='<div class="grid g3"><div class="card"><h2>Собеседований</h2><div class="score">'+s.sessions+'</div></div><div class="card"><h2>Средний рейтинг агента</h2><div class="score">'+(s.avg_agent_rating??'—')+'</div><div class="small muted">по '+s.feedback_count+' оценкам HR (FR-032)</div></div><div class="card"><h2>По статусам</h2>'+Object.entries(s.by_status).map(([k,v])=>'<div><span class="chip '+STATUS_CLASS(k)+'">'+esc(k)+'</span> '+v+'</div>').join('')+'</div></div>'+(s.notifications.length?'<div class="card"><h2>Уведомления HR</h2>'+s.notifications.map(n=>'<div class="small">'+esc(n.created_at)+' · '+esc(n.text)+'</div>').join('')+'</div>':'');}
async function settingsView(){const s=await api('/api/app/settings');SETTINGS=s;const sd=s.score_descriptions||{};
  document.getElementById('main').innerHTML='<div class="grid g2"><div class="card"><h2>Модели и пороги</h2><label>LLM (Ollama, локально)</label><input id="s_llm" value="'+esc(s.llm_model)+'"><label>Порог уверенности ASR (FR-008)</label><input id="s_asr" type="number" step="0.01" value="'+s.asr_min_confidence+'"><label>Мин. балл валидатора вопросов</label><input id="s_judge" type="number" value="'+s.min_judge_score+'"><label>Лимит собеседования по умолчанию, мин</label><input id="s_lim" type="number" value="'+s.default_time_limit_min+'"><label>Голос TTS (Silero v4_ru)</label><select id="s_spk">'+['xenia','baya','kseniya','aidar','eugene'].map(x=>'<option '+(x===s.tts_speaker?'selected':'')+'>'+x+'</option>').join('')+'</select>'+
  '<h3>Сроки хранения</h3><div class="grid g2"><div><label>Полные материалы, дней</label><input id="s_rf" type="number" value="'+s.retention_full_days+'" '+(can('retention')?'':'disabled')+'></div><div><label>Краткие отчёты, ещё дней</label><input id="s_rs" type="number" value="'+s.retention_short_days+'" '+(can('retention')?'':'disabled')+'></div></div>'+(can('retention')?'<div class="row" style="margin-top:8px"><button class="btn ghost" id="ret">Проверить удаление по срокам (пробный прогон)</button></div><div id="retout" class="small"></div>':'')+
  '<div class="small muted" style="margin-top:8px">ASR: '+esc(s.voice.asr_model)+' — '+esc(s.voice.asr)+'; TTS: '+esc(s.voice.tts_model)+' — '+esc(s.voice.tts)+'; устройство: '+esc(s.voice.device)+'</div></div>'+
  '<div class="card"><h2>Отчётность (FR-031)</h2><p class="small muted">Описания показателей оценки. Фиксированная часть системного промпта со шкалой 0–100 и запретом балла без данных скрыта и не редактируется.</p>'+Object.entries(sd).map(([k,v])=>'<label>'+esc(label(k))+'</label><textarea data-sd="'+esc(k)+'" rows="2">'+esc(v)+'</textarea>').join('')+'<label>Режим</label><select id="s_mode"><option value="llm" '+(s.score_mode==='llm'?'selected':'')+'>LLM определяет степень соответствия</option><option value="levels" '+(s.score_mode==='levels'?'selected':'')+'>Уровни заданы HR в описаниях</option></select>'+
  '<h3>Текст согласия (приложение 1 ТЗ)</h3><div class="small" style="white-space:pre-wrap;max-height:180px;overflow:auto;border:1px solid #e5e7eb;padding:8px">'+esc(s.consent_text)+'</div></div></div><button class="btn o" id="ssave">Сохранить настройки</button>';
  document.getElementById('ssave').onclick=async()=>{const $=id=>document.getElementById(id);const sdv={};document.querySelectorAll('[data-sd]').forEach(t=>sdv[t.dataset.sd]=t.value);
    const v={llm_model:$('s_llm').value,asr_min_confidence:+$('s_asr').value,min_judge_score:+$('s_judge').value,default_time_limit_min:+$('s_lim').value,tts_speaker:$('s_spk').value,score_descriptions:sdv,score_mode:$('s_mode').value};
    if(can('retention')){v.retention_full_days=+$('s_rf').value;v.retention_short_days=+$('s_rs').value;}
    try{await api('/api/app/settings',{method:'PUT',json:{values:v}});toast('Настройки сохранены');}catch(e){toast(e.message);}};
  if(document.getElementById('ret'))document.getElementById('ret').onclick=async()=>{const r=await api('/api/app/retention/run?dry_run=true',{method:'POST'});document.getElementById('retout').textContent=r.actions.length?JSON.stringify(r.actions):'Сейчас нет материалов с истёкшим сроком хранения.';};}
boot();