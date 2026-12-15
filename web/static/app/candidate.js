const TOKEN=location.pathname.split('/').pop();const API='/api/app/c/'+TOKEN;
let S=null,phase='',played=new Set(),queue=[],playing=false,lastBot='',stream=null,camRec=null,camChunks=[],ac=null,analyser=null,
  rec=null,recChunks=[],speaking=false,silenceSince=0,speechStart=0,mode='auto',listening=false,sending=false,camUploaded=false,shownIds=new Set();
const $=id=>document.getElementById(id);
async function poll(){try{S=await api(API);}catch(e){return;}render();}
setInterval(poll,1000);poll();

function render(){const w=S.waiting;const tm=isTm();let want=S.ended?'end':w==='arrival'?'invite':w==='consent'?'consent':['answer','hr_control','reconnect','bot_wait'].includes(w)||S.started?'room':S.busy?'wait':'invite';
  if(S.status&&/Отказ|не пришёл/.test(S.status))want='declined';
  if(!tm&&want==='end'&&phase==='room'&&(playing||queue.length||(S.messages||[]).some(m=>m.speaker==='AI-HR'&&!played.has(m.id)&&(m.tts==='pending'||m.tts==='ready'))))want='room'; // let the farewell play first
  if(want!==phase){phase=want;({invite:viewInvite,consent:viewConsent,room:tm?viewTelemost:viewRoom,end:viewEnd,wait:viewWait,declined:viewDeclined})[phase]();}
  if(phase==='room')(tm?updateTelemost:updateRoom)();}

function viewWait(){$('main').innerHTML='<div class="card"><h2>Подготовка</h2><p><span class="spinner"></span> AI-HR готовит собеседование. Страница обновится автоматически.</p></div>';}
function viewInvite(){const i=S.invitation||{};$('main').innerHTML='<div class="card" style="max-width:760px;margin:0 auto"><h2>Приглашение на первичное собеседование</h2>'+
  '<div class="kv"><div>Вакансия</div><div>'+esc(i.vacancy||'')+'</div><div>Дата и время</div><div>'+esc(i.datetime||'')+'</div><div>Часовой пояс</div><div>'+esc(i.timezone||'')+'</div></div>'+
  '<div class="note">'+esc(i.notice||'Первичное собеседование проводит AI-HR; ведётся запись видео и звука, речь преобразуется в текст с таймкодами.')+'</div>'+
  roomNote()+mailsNote()+
  '<div class="row"><button class="btn o" id="join">Подключиться к собеседованию</button><button class="btn ghost" id="decl">Отказаться от участия</button></div></div>';
  $('join').onclick=async()=>{try{await api(API+'/join',{method:'POST'});toast('Подключение…');}catch(e){toast(e.message);}};
  $('decl').onclick=decline;}
async function decline(){if(!confirm('Отказаться от участия в собеседовании?'))return;const fd=new FormData();fd.append('kind','decline');try{await api(API+'/event',{method:'POST',body:fd});}catch(e){toast(e.message);}}
function viewConsent(){$('main').innerHTML='<div class="card" style="max-width:820px;margin:0 auto"><h2>Согласие на обработку персональных данных</h2>'+
  '<div class="note"><b>AI-HR:</b> '+esc(S.ai_notice)+'</div>'+
  '<div class="consent">'+esc(S.consent_text)+'</div><div class="small muted" style="margin:6px 0">Версия текста: '+esc(S.consent_version)+'. Запись и вопросы начнутся только после подтверждения.</div>'+
  '<div class="row"><button class="btn g" id="agree">'+esc(S.consent_button)+'</button><button class="btn ghost" id="disagree">Отказаться</button></div></div>';
  $('agree').onclick=async()=>{try{if(!isTm())await startMedia();await api(API+'/consent',{json:{agree:true}});toast('Согласие сохранено');}catch(e){toast(e.message);}};
  $('disagree').onclick=async()=>{try{await api(API+'/consent',{json:{agree:false}});}catch(e){toast(e.message);}};}
function viewDeclined(){stopMedia();$('main').innerHTML='<div class="card" style="max-width:700px;margin:0 auto"><h2>Собеседование не состоится</h2><p>Вы отказались от участия. Вопросы не задавались, запись не велась. Спасибо!</p></div>';}
function viewEnd(){stopMedia(true);const F=S.final||'Собеседование завершено';$('main').innerHTML='<div class="card" style="max-width:700px;margin:0 auto"><h2>'+esc(F)+'</h2><p>'+(F==='Собеседование завершено'?'Спасибо за уделённое время! Результаты проверит HR-специалист и свяжется с вами. AI-HR не принимает решение о найме.':'Ссылка на встречу больше не действует. По вопросам обратитесь к HR-специалисту.')+'</p><div class="log" id="tlog"></div></div>';
  setTimeout(()=>{if($('tlog'))$('tlog').innerHTML=(S.messages||[]).map(m=>'<div class="msg '+(m.speaker==='AI-HR'?'ai':'c')+'">'+esc(m.text)+'</div>').join('');},100);}

function viewRoom(){$('main').innerHTML='<div class="room"><div><div class="stage"><div><div class="avatar" id="av">AI</div><div class="subs" id="subs">Подключение…</div></div><div><div class="state" id="state"></div><div class="meter"><div id="lvl"></div></div></div></div>'+
  '<div class="row" style="margin-top:10px"><button class="btn o" id="ptt">Нажмите и говорите</button><button class="btn ghost" id="done">Закончил ответ</button><label class="row" style="margin:0;color:#111"><input type="checkbox" id="auto" checked style="width:auto"> авто-определение конца речи</label><button class="btn ghost" id="leave">Покинуть звонок</button></div>'+
  '<p class="small muted">Отвечайте голосом. Когда вы замолкаете ~1,3 с, ответ отправляется автоматически. Можно задавать свои вопросы о компании.</p></div>'+
  '<div><video id="cam" autoplay muted playsinline></video><div class="card" style="margin-top:10px"><h2>Транскрипция</h2><div class="log" id="tlog"></div></div></div></div>';
  if(stream&&$('cam'))$('cam').srcObject=stream;
  $('auto').onchange=e=>{mode=e.target.checked?'auto':'manual';};
  $('ptt').onclick=()=>{if(rec&&rec.state==='recording')stopUtterance();else startUtterance(true);};
  $('done').onclick=()=>{if(rec&&rec.state==='recording')stopUtterance();};
  $('leave').onclick=async()=>{const fd=new FormData();const reconnect=S.waiting==='reconnect';fd.append('kind',reconnect?'reconnect':'disconnect');try{await api(API+'/event',{method:'POST',body:fd});}catch(e){toast(e.message);}};
  if(!stream)startMedia().catch(e=>toast('Нет доступа к микрофону: '+e.message));}

function updateRoom(){const tl=$('tlog');if(!tl)return;
  for(const m of S.messages){if(!shownIds.has(m.id)){shownIds.add(m.id);tl.insertAdjacentHTML('beforeend','<div class="msg '+(m.speaker==='AI-HR'?'ai':'c')+'"><div class="small muted">'+esc(m.speaker)+(m.confidence!=null?' · уверенность '+m.confidence:'')+'</div>'+esc(m.text)+'</div>');tl.scrollTop=1e9;}
    if(m.speaker==='AI-HR'&&!played.has(m.id)&&m.tts==='ready'){played.add(m.id);queue.push(m);}
    if(m.speaker==='AI-HR'&&m.tts&&m.tts.startsWith('error')&&!played.has(m.id)){played.add(m.id);$('subs').textContent=m.text;}}
  playNext();
  const lb=$('leave');if(lb)lb.textContent=S.waiting==='reconnect'?'Переподключиться':'Покинуть звонок';
  listening=S.waiting==='answer'&&!S.busy&&!playing&&!sending;
  $('state').textContent=playing?'AI-HR говорит…':sending?'Распознаём ответ…':S.busy?'AI-HR думает…':S.waiting==='answer'?(rec&&rec.state==='recording'?'● Идёт запись ответа':'Говорите — AI-HR слушает'):S.waiting==='hr_control'?'Разговор ведёт HR-специалист':S.waiting==='reconnect'?'Связь прервана. Нажмите «Переподключиться».':'';
  $('ptt').disabled=!listening&&!(rec&&rec.state==='recording');}
function playNext(){if(playing||!queue.length)return;const m=queue.shift();playing=true;$('subs').textContent=m.text.replace(/\[тема:[^\]]*\]\s*/,'');$('av').classList.add('talk');
  const a=new Audio(API+'/tts/'+m.id);fetch(API+'/played/'+m.id,{method:'POST'});
  const end=()=>{playing=false;$('av').classList.remove('talk');playNext();};a.onended=end;a.onerror=end;a.play().catch(end);}

async function startMedia(){if(stream)return;try{stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true},video:{width:640,height:360}});}
  catch(e){stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true}});}
  if($('cam'))$('cam').srcObject=stream;
  ac=new (window.AudioContext||window.webkitAudioContext)();const src=ac.createMediaStreamSource(stream);analyser=ac.createAnalyser();analyser.fftSize=1024;src.connect(analyser);
  if(stream.getVideoTracks().length&&window.MediaRecorder){try{camRec=new MediaRecorder(stream,{mimeType:'video/webm'});camRec.ondataavailable=e=>e.data.size&&camChunks.push(e.data);camRec.start(1000);}catch(e){}}
  requestAnimationFrame(vad);}
function level(){const b=new Float32Array(analyser.fftSize);analyser.getFloatTimeDomainData(b);let s=0;for(const x of b)s+=x*x;return Math.sqrt(s/b.length);}
function vad(){if(!analyser)return;const l=level();if($('lvl'))$('lvl').style.width=Math.min(100,l*600)+'%';const now=performance.now();
  if(mode==='auto'&&listening){const loud=l>0.02;
    if(loud){silenceSince=0;if(!rec||rec.state!=='recording'){if(!speechStart)speechStart=now;if(now-speechStart>150)startUtterance(false);}}
    else{speechStart=0;if(rec&&rec.state==='recording'){if(!silenceSince)silenceSince=now;if(now-silenceSince>1300)stopUtterance();}}}
  requestAnimationFrame(vad);}
let uttStart=0;
function startUtterance(manual){if(!stream||(rec&&rec.state==='recording'))return;const a=new MediaStream(stream.getAudioTracks());recChunks=[];
  rec=new MediaRecorder(a,{mimeType:MediaRecorder.isTypeSupported('audio/webm;codecs=opus')?'audio/webm;codecs=opus':''});uttStart=Date.now()/1000;
  rec.ondataavailable=e=>e.data.size&&recChunks.push(e.data);rec.onstop=sendUtterance;rec.start();silenceSince=0;if(manual)$('ptt').textContent='Остановить запись';}
function stopUtterance(){if(rec&&rec.state==='recording')rec.stop();if($('ptt'))$('ptt').textContent='Нажмите и говорите';}
async function sendUtterance(){const blob=new Blob(recChunks,{type:'audio/webm'});if(blob.size<2000)return;sending=true;
  const fd=new FormData();fd.append('file',blob,'answer.webm');fd.append('spoken_at',String(uttStart));
  try{const r=await api(API+'/audio',{method:'POST',body:fd});if(!r.speech)toast('Речь не распознана — повторите, пожалуйста');}catch(e){toast(e.message);}finally{sending=false;}}
function stopMedia(upload){if(camRec&&camRec.state!=='inactive'){camRec.onstop=()=>{if(upload&&!camUploaded&&camChunks.length){camUploaded=true;const fd=new FormData();fd.append('file',new Blob(camChunks,{type:'video/webm'}),'camera.webm');fetch(API+'/camera',{method:'POST',body:fd});}};camRec.stop();}
  if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}analyser=null;}

// ---- Яндекс Телемост: звонок идёт в Телемосте, бот AI-HR уже во встрече; здесь — ссылка, согласие и транскрипция.
function isTm(){return !!(S&&S.room&&S.room.mode==='telemost');}
function tmLink(){return esc((S.room||{}).join_url||(S.invitation||{}).meeting_link||'');}
function mailsNote(){const M=S.mails||[];if(!M.length)return '';
  return '<h3>История приглашений</h3><div class="kv">'+M.map(m=>'<div>'+esc(m.sent_at)+'</div><div>'+esc(m.label)+': «'+esc(m.subject)+'»</div>').join('')+'</div>';}
function roomNote(){const R=S.room||{};
  if(R.mode==='telemost'&&!tmLink())return '<div class="note"><b>Видеозвонок — в Яндекс Телемосте.</b> Ссылка на встречу появится на этой странице после того, как вы нажмёте «Подключиться к собеседованию», подтвердите согласие и AI-HR подключится к встрече (за 5 минут до начала). Понадобится микрофон; камера — по желанию.</div>';
  if(R.mode==='telemost')return '<div class="note"><b>Видеозвонок — в Яндекс Телемосте:</b> <a target="_blank" rel="noopener" href="'+tmLink()+'">'+tmLink()+'</a><br>Порядок: нажмите «Подключиться к собеседованию» и подтвердите согласие на этой странице, затем откройте ссылку. AI-HR подключится к встрече за 5 минут до начала. Понадобится микрофон; камера — по желанию. Телемост открывается в браузере, установка приложения не нужна.</div>';
  if(R.fallback)return '<div class="note" style="border-color:#c62828"><b>Резервный режим:</b> Яндекс Телемост сейчас недоступен, поэтому собеседование пройдёт в голосовой комнате прямо на этой странице. Понадобится микрофон; камера — по желанию.</div>';
  return '<p class="small muted">Собеседование пройдёт в голосовой комнате прямо на этой странице. Понадобится микрофон; камера — по желанию.</p>';}
function viewTelemost(){$('main').innerHTML='<div class="room"><div><div class="card"><h2>Собеседование в Яндекс Телемосте</h2>'+
  '<div id="tmbox"></div><div id="state" style="margin-top:12px;color:#1f2a44;font-weight:600"></div>'+
  '<p class="small muted">Если связь прервалась — снова откройте ссылку. Можно задавать свои вопросы о компании.</p></div></div>'+
  '<div><div class="card"><h2>Транскрипция</h2><div class="log" id="tlog"></div></div></div></div>';}
let tmKey='';
function botReady(){const B=S.bot||{};return !B.needed||(B.in_call&&!!tmLink());}
function updateTmBox(){const box=$('tmbox');if(!box)return;const B=S.bot||{};const ready=botReady();const key=(ready?'1':'0')+'|'+tmLink()+'|'+(B.label||'')+'|'+(B.rejoining?'r':'');
  if(key===tmKey)return;tmKey=key;
  if(ready){box.innerHTML='<p>AI-HR во встрече и ждёт вас. Отвечайте голосом прямо в Телемосте — ответы распознаются автоматически, когда вы замолкаете примерно на секунду.</p>'+
    '<div class="row" style="margin:14px 0"><a class="btn o" id="tmgo" target="_blank" rel="noopener" href="'+tmLink()+'">Открыть видеозвонок в Яндекс Телемосте</a></div>'+
    '<div class="small muted mono">'+tmLink()+'</div>';return;}
  if(B.rejoining){box.innerHTML='<div class="note"><span class="spinner"></span> <b>AI-HR переподключается…</b> Ссылка на встречу снова появится здесь, когда AI-HR вернётся во встречу. Страница обновится автоматически.</div>';return;}
  box.innerHTML='<div class="note"><span class="spinner"></span> Собеседование назначено на <b>'+esc(B.start||'')+'</b> (Екб). Ссылка на встречу появится, когда AI-HR подключится'+(B.join_at?' (около '+esc(B.join_at)+')':'')+'. Страница обновится автоматически — держите её открытой.</div>';}
function updateTelemost(){updateTmBox();const tl=$('tlog');if(!tl)return;
  for(const m of S.messages){if(!shownIds.has(m.id)){shownIds.add(m.id);tl.insertAdjacentHTML('beforeend','<div class="msg '+(m.speaker==='AI-HR'?'ai':'c')+'"><div class="small muted">'+esc(m.speaker)+'</div>'+esc(String(m.text).replace(/\[тема:[^\]]*\]\s*/,''))+'</div>');tl.scrollTop=1e9;}}
  const B=S.bot||{};if(B.needed&&!B.in_call){$('state').textContent=B.label||'';return;}
  $('state').textContent=S.busy?'AI-HR думает…':S.waiting==='answer'?'Говорите — AI-HR слушает вас в Телемосте':S.waiting==='hr_control'?'Разговор ведёт HR-специалист':S.waiting==='reconnect'?'Связь прервана — снова откройте ссылку на звонок.':'';}
