// AI-HR ↔ Яндекс Телемост: audio bridge injected into the Telemost page by Playwright (add_init_script).
// Dormant until the Python side answers window.__aihrMode() === true: then the page's microphone/camera are replaced
// by a WebAudio stream (bot speech, Silero TTS) and a canvas avatar, and remote participants' audio is captured,
// cut into utterances by an energy VAD and handed to Python as 16 kHz mono WAV (base64) via window.__aihrUtterance.
(() => {
  if (window.__aihr) return;
  const A = window.__aihr = {active: null, listen: false, playing: false, remoteTracks: 0, utterances: 0, lastRms: 0,
    vad: {thr: 0.012, endSilenceMs: 1300, minSpeechMs: 450, maxMs: 60000, preRollMs: 300}, log: []};
  const md = navigator.mediaDevices;
  if (!md || !md.getUserMedia) return;
  const origGUM = md.getUserMedia.bind(md);
  let outCtx = null, outDest = null, canvas = null, canvasStream = null, label = 'AI-HR';
  const say = (m) => { A.log.push(Date.now() + ' ' + m); if (A.log.length > 50) A.log.shift(); };

  async function isActive() {
    // этот script только в браузере бота: при сбое binding не кэшируем false навсегда
    // (иначе addRemote молчит → peer=0 → listen никогда не включается → «бот не слышит»)
    if (A.active === true) return true;
    try {
      A.active = !!(await window.__aihrMode());
      if (!A.active) A.active = true;
    } catch (e) {
      A.active = true;
      say('__aihrMode failed, force active: ' + e);
    }
    return A.active;
  }
  function ensureOut() {
    if (outCtx) return;
    outCtx = new AudioContext({sampleRate: 48000});
    outDest = outCtx.createMediaStreamDestination();
    // тишина (не осциллятор!): иначе Chromium/Телемост AGC раздувает «почти ноль» в писк
    try {
      const z = outCtx.createConstantSource();
      z.offset.value = 0;
      z.connect(outDest);
      z.start();
    } catch (e) {
      const g = outCtx.createGain(); g.gain.value = 0;
      const o = outCtx.createOscillator(); o.frequency.value = 20; o.connect(g); g.connect(outDest); o.start();
    }
  }
  function ensureCanvas() {
    if (canvasStream) return;
    canvas = document.createElement('canvas'); canvas.width = 640; canvas.height = 360;
    const c = canvas.getContext('2d');
    const draw = () => {
      c.fillStyle = '#14213d'; c.fillRect(0, 0, 640, 360);
      const t = Date.now() / 1000, r = 70 + (A.playing ? 10 * Math.abs(Math.sin(t * 9)) : 0);
      c.fillStyle = A.playing ? '#fca311' : '#e5e5e5'; c.beginPath(); c.arc(320, 160, r, 0, 2 * Math.PI); c.fill();
      c.fillStyle = '#14213d'; c.font = 'bold 44px sans-serif'; c.textAlign = 'center'; c.fillText('AI', 320, 176);
      c.fillStyle = '#ffffff'; c.font = '24px sans-serif'; c.fillText(label, 320, 300);
      c.font = '18px sans-serif'; c.fillStyle = '#cbd5e1';
      c.fillText(A.playing ? 'говорит…' : (A.listen ? 'слушает' : ''), 320, 330);
    };
    draw(); setInterval(draw, 200);
    canvasStream = canvas.captureStream(10);
  }
  md.getUserMedia = async function (c) {
    // бот-only: никогда не отдаём Chromium fake-device (зелёный кадр + писк/«ультразвук»)
    await isActive().catch(() => true);
    const wantAudio = !!(c && c.audio);
    const wantVideo = !!(c && c.video);
    const tracks = [];
    if (wantAudio) { ensureOut(); tracks.push(outDest.stream.getAudioTracks()[0].clone()); }
    if (wantVideo) { ensureCanvas(); tracks.push(canvasStream.getVideoTracks()[0].clone()); }
    say('getUserMedia synthetic ' + (tracks.map(t => t.kind).join('+') || 'empty'));
    return new MediaStream(tracks);
  };

  // ---- remote audio capture
  let capCtx = null, mix = null, proc = null;
  const RATE = 16000, FRAME = 1024;
  let pre = [], cur = null, speechMs = 0, silenceMs = 0, startedAt = 0;
  // непрерывный PCM кандидата для итоговой записи (не зависит от VAD / listen / playing)
  let dumpChunks = [], dumpSamples = 0, dumpStarted = 0;
  const DUMP_MAX_S = 90 * 60;
  function pushDump(f) {
    if (A.remoteTracks <= 0) return;
    if (!dumpStarted) dumpStarted = Date.now() / 1000;
    if (dumpSamples / RATE >= DUMP_MAX_S) return;
    const i16 = new Int16Array(f.length);
    for (let i = 0; i < f.length; i++) {
      const x = Math.max(-1, Math.min(1, f[i]));
      i16[i] = x < 0 ? x * 0x8000 : x * 0x7fff;
    }
    dumpChunks.push(i16);
    dumpSamples += i16.length;
  }
  function ensureCap() {
    if (capCtx) return;
    capCtx = new AudioContext({sampleRate: RATE});
    mix = capCtx.createGain();
    proc = capCtx.createScriptProcessor(FRAME, 1, 1);
    const sink = capCtx.createGain(); sink.gain.value = 0;
    mix.connect(proc); proc.connect(sink); sink.connect(capCtx.destination);
    proc.onaudioprocess = (e) => onFrame(new Float32Array(e.inputBuffer.getChannelData(0)));
  }
  const frameMs = FRAME / RATE * 1000;
  function onFrame(f) {
    let s = 0; for (let i = 0; i < f.length; i++) s += f[i] * f[i];
    const rms = Math.sqrt(s / f.length); A.lastRms = rms;
    pushDump(f);   // всегда копим remote для recording (даже пока говорит AI-HR)
    if (!A.listen || A.playing) { cur = null; pre = []; speechMs = 0; silenceMs = 0; return; }
    const loud = rms > A.vad.thr;
    if (!cur) {
      pre.push(f); while (pre.length * frameMs > A.vad.preRollMs) pre.shift();
      if (loud) { speechMs += frameMs; if (speechMs >= 120) { cur = pre.slice(); pre = []; startedAt = Date.now() / 1000 - cur.length * frameMs / 1000; silenceMs = 0; } }
      else speechMs = 0;
      return;
    }
    cur.push(f);
    if (loud) { speechMs += frameMs; silenceMs = 0; } else silenceMs += frameMs;
    const dur = cur.length * frameMs;
    if (silenceMs >= A.vad.endSilenceMs || dur >= A.vad.maxMs) {
      const chunks = cur; cur = null; const sp = speechMs; speechMs = 0; silenceMs = 0;
      if (sp >= A.vad.minSpeechMs) emit(chunks, startedAt);
    }
  }
  function emit(chunks, t0) {
    const n = chunks.reduce((a, c) => a + c.length, 0);
    const buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
    const w = (o, str) => { for (let i = 0; i < str.length; i++) v.setUint8(o + i, str.charCodeAt(i)); };
    w(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); w(8, 'WAVE'); w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
    v.setUint16(22, 1, true); v.setUint32(24, RATE, true); v.setUint32(28, RATE * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    w(36, 'data'); v.setUint32(40, n * 2, true);
    let o = 44; for (const c of chunks) for (let i = 0; i < c.length; i++) { const x = Math.max(-1, Math.min(1, c[i])); v.setInt16(o, x < 0 ? x * 0x8000 : x * 0x7fff, true); o += 2; }
    let bin = ''; const u8 = new Uint8Array(buf); for (let i = 0; i < u8.length; i += 0x8000) bin += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    A.utterances++; say('utterance ' + (n / RATE).toFixed(1) + 's');
    try { window.__aihrUtterance(btoa(bin), t0); } catch (e) { say('utterance send failed ' + e); }
  }
  const keep = [];
  function addRemote(track) {
    if (track.kind !== 'audio') return;
    if (track.__aihrCap) return;
    track.__aihrCap = true;
    ensureCap();
    const ms = new MediaStream([track]);
    const el = new Audio(); el.muted = true; el.srcObject = ms; el.play().catch(() => {}); keep.push(el);   // Chrome needs a sink for remote WebRTC audio
    if (capCtx.state !== 'running') capCtx.resume().catch(() => {});
    capCtx.createMediaStreamSource(ms).connect(mix);
    A.remoteTracks++; say('remote audio track ' + track.id + ' n=' + A.remoteTracks);
    // FR-012: трек кандидата закончился (ушёл из звонка) — снижаем счётчик, иначе peer «навсегда»
    const onEnd = () => {
      A.remoteTracks = Math.max(0, (A.remoteTracks || 1) - 1);
      say('remote audio ended ' + track.id + ' left=' + A.remoteTracks);
      try { track.removeEventListener('ended', onEnd); } catch (_) {}
    };
    try { track.addEventListener('ended', onEnd); } catch (_) {}
  }
  const OrigPC = window.RTCPeerConnection;
  if (OrigPC) {
    const Wrapped = function (...args) {
      const pc = new OrigPC(...args);
      pc.addEventListener('track', (e) => addRemote(e.track));
      // уже текущие receivers (если track пришёл до listener)
      try {
        for (const r of pc.getReceivers()) {
          if (r.track) addRemote(r.track);
        }
      } catch (_) {}
      return pc;
    };
    Wrapped.prototype = OrigPC.prototype;
    Object.setPrototypeOf(Wrapped, OrigPC);
    window.RTCPeerConnection = Wrapped;
  }
  // подхватить уже существующие PC (редко, но после горячей подмены hook)
  try {
    // no-op: нельзя перечислить живые PC; rejoin после деплоя обязателен
  } catch (_) {}

  // ---- API for Python (page.evaluate)
  A.setLabel = (s) => { label = s; };
  A.play = async (b64) => {
    ensureOut(); if (outCtx.state !== 'running') await outCtx.resume();
    if (capCtx && capCtx.state !== 'running') await capCtx.resume();
    const bin = atob(b64), u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    const audio = await outCtx.decodeAudioData(u8.buffer);
    const src = outCtx.createBufferSource(); src.buffer = audio; src.connect(outDest);
    A.playing = true; src.onended = () => { A.playing = false; };
    src.start(); say('play ' + audio.duration.toFixed(1) + 's');
    return audio.duration;
  };
  // T-35: чат Телемоста (мягкий fail) + признак другого участника
  A.hasPeer = () => A.remoteTracks > 0;
  A.sendChat = async (text) => {
    const t = String(text || '').trim(); if (!t) return false;
    try {
      const openers = Array.from(document.querySelectorAll('button, [role="button"], a')).filter(el =>
        /чат|сообщен/i.test((el.innerText || el.getAttribute('aria-label') || '') + ''));
      if (openers[0]) openers[0].click();
      await new Promise(r => setTimeout(r, 200));
      const input = document.querySelector('[contenteditable="true"]')
        || document.querySelector('textarea')
        || document.querySelector('input[type="text"]');
      if (!input) { say('sendChat: no input'); return false; }
      input.focus();
      if (input.isContentEditable) { input.textContent = t; input.dispatchEvent(new InputEvent('input', {bubbles: true})); }
      else { input.value = t; input.dispatchEvent(new Event('input', {bubbles: true})); }
      const ent = new KeyboardEvent('keydown', {key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true});
      input.dispatchEvent(ent);
      say('sendChat ok ' + t.slice(0, 40));
      A.recentChat = (A.recentChat || []).concat([t]).slice(-20);
      return true;
    } catch (e) { say('sendChat fail ' + e); return false; }
  };
  A.state = () => ({active: A.active, listen: A.listen, playing: A.playing, remoteTracks: A.remoteTracks, utterances: A.utterances,
    hasPeer: A.hasPeer(), rms: Math.round(A.lastRms * 10000) / 10000, dumpSec: Math.round(dumpSamples / RATE * 10) / 10,
    dumpStarted: dumpStarted || 0,
    capState: capCtx && capCtx.state, outState: outCtx && outCtx.state, log: A.log.slice(-8)});
  // забрать накопленный remote PCM (сырой int16 LE) для записи интервью; буфер очищается
  A.takeRemoteDump = () => {
    if (!dumpChunks.length) return null;
    const n = dumpSamples;
    const t0 = dumpStarted || 0;
    const buf = new ArrayBuffer(n * 2);
    const view = new DataView(buf);
    let o = 0;
    for (const c of dumpChunks) {
      for (let i = 0; i < c.length; i++, o += 2) view.setInt16(o, c[i], true);
    }
    dumpChunks = []; dumpSamples = 0; dumpStarted = 0;
    let bin = '';
    const u8 = new Uint8Array(buf);
    for (let i = 0; i < u8.length; i += 0x8000) bin += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return {b64: btoa(bin), samples: n, rate: RATE, started_at: t0};
  };
})();
