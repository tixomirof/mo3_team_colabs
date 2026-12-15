// AI-HR: всплывающие пикеры без внешних зависимостей — календарь (дата), циферблат (время) и таймер-циферблат (лимит, мин).
(function () {
  const MONTHS = ['Январь', 'Февраль', 'Март', 'Апрель', 'Май', 'Июнь', 'Июль', 'Август', 'Сентябрь', 'Октябрь', 'Ноябрь', 'Декабрь'];
  const WD = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс'];
  const TZ = 'Asia/Yekaterinburg';
  const pad = (n) => String(n).padStart(2, '0');
  function nowTz() {
    const p = {};
    new Intl.DateTimeFormat('en-GB', {timeZone: TZ, year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false})
      .formatToParts(new Date()).forEach((x) => { p[x.type] = x.value; });
    return {y: +p.year, m: +p.month, d: +p.day, h: (+p.hour) % 24, mi: +p.minute};
  }
  function validYmd(y, m, d) { const t = new Date(Date.UTC(y, m - 1, d)); return t.getUTCFullYear() === y && t.getUTCMonth() === m - 1 && t.getUTCDate() === d; }
  function parseDate(s) {
    s = (s || '').trim(); let m = s.match(/^(\d{1,2})[.\/](\d{1,2})[.\/](\d{4})$/), o = null;
    if (m) o = {y: +m[3], m: +m[2], d: +m[1]};
    else if ((m = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})$/))) o = {y: +m[1], m: +m[2], d: +m[3]};
    return o && validYmd(o.y, o.m, o.d) ? o : null;
  }
  function parseTime(s) { const m = (s || '').trim().match(/^(\d{1,2})[:.](\d{2})$/); if (!m) return null; const h = +m[1], mi = +m[2]; return h < 24 && mi < 60 ? {h, mi} : null; }
  const fmtDate = (o) => pad(o.d) + '.' + pad(o.m) + '.' + o.y;
  const key = (o) => o.y * 10000 + o.m * 100 + o.d;
  function fmtDur(min) { const h = Math.floor(min / 60), m = min % 60; return (h ? h + ' ч' : '') + (h && m ? ' ' : '') + (m || !h ? m + ' мин' : ''); }

  let open = null;
  function close() { if (open) { open.el.remove(); document.removeEventListener('mousedown', open.out, true); document.removeEventListener('keydown', open.esc, true); open = null; } }
  function popup(input, cls) {
    close();
    const el = document.createElement('div'); el.className = 'pk ' + cls; document.body.appendChild(el);
    const r = input.getBoundingClientRect();
    el.style.top = (window.scrollY + r.bottom + 6) + 'px';
    el.style.left = Math.max(8, Math.min(window.scrollX + r.left, window.scrollX + document.documentElement.clientWidth - 330)) + 'px';
    const out = (e) => { if (!el.contains(e.target) && e.target !== input) close(); };
    const esc = (e) => { if (e.key === 'Escape') close(); };
    document.addEventListener('mousedown', out, true); document.addEventListener('keydown', esc, true);
    open = {el, out, esc};
    return el;
  }
  function setVal(input, v) { input.value = v; input.dispatchEvent(new Event('change', {bubbles: true})); }

  // ---------------------------------------------------------------- calendar
  function attachDate(input) {
    input.setAttribute('autocomplete', 'off'); input.placeholder = 'дд.мм.гггг';
    const show = () => {
      const today = nowTz(); const sel = parseDate(input.value);
      let vy = (sel || today).y, vm = (sel || today).m;
      const el = popup(input, 'pk-date');
      const draw = () => {
        const first = new Date(Date.UTC(vy, vm - 1, 1)).getUTCDay(); const shift = (first + 6) % 7;
        const days = new Date(Date.UTC(vy, vm, 0)).getUTCDate();
        const prevOk = vy * 12 + vm > today.y * 12 + today.m;
        let h = '<div class="pk-head"><button type="button" class="pk-nav" data-n="-1" ' + (prevOk ? '' : 'disabled') + ' aria-label="Предыдущий месяц">‹</button><b>' + MONTHS[vm - 1] + ' ' + vy +
          '</b><button type="button" class="pk-nav" data-n="1" aria-label="Следующий месяц">›</button></div><div class="pk-grid">' + WD.map((w, i) => '<span class="pk-wd' + (i > 4 ? ' we' : '') + '">' + w + '</span>').join('');
        for (let i = 0; i < shift; i++) h += '<span></span>';
        for (let d = 1; d <= days; d++) {
          const o = {y: vy, m: vm, d}, past = key(o) < key(today);
          const c = ['pk-day', key(o) === key(today) ? 'today' : '', sel && key(o) === key(sel) ? 'sel' : '', (shift + d - 1) % 7 > 4 ? 'we' : ''].join(' ');
          h += '<button type="button" class="' + c + '" data-d="' + d + '" ' + (past ? 'disabled' : '') + '>' + d + '</button>';
        }
        h += '</div><div class="pk-foot"><button type="button" class="pk-link" data-today="1">Сегодня</button><button type="button" class="pk-link" data-close="1">Закрыть</button></div>';
        el.innerHTML = h;
      };
      el.addEventListener('click', (e) => {
        const b = e.target.closest('button'); if (!b || b.disabled) return;
        if (b.dataset.n) { vm += +b.dataset.n; if (vm < 1) { vm = 12; vy--; } if (vm > 12) { vm = 1; vy++; } draw(); }
        else if (b.dataset.d) { setVal(input, fmtDate({y: vy, m: vm, d: +b.dataset.d})); close(); }
        else if (b.dataset.today) { setVal(input, fmtDate(today)); close(); }
        else close();
      });
      draw();
    };
    input.addEventListener('click', show);
    input.addEventListener('keydown', (e) => { if (e.key === 'ArrowDown' || (e.key === 'Enter' && !open)) { e.preventDefault(); show(); } });
  }

  // ---------------------------------------------------------------- dial helpers
  const R_OUT = 100, R_IN = 66, C = 120;
  function pos(i, n, r) { const a = (i / n) * 2 * Math.PI - Math.PI / 2; return {x: C + r * Math.cos(a), y: C + r * Math.sin(a)}; }
  function angleOf(dial, e) {
    const r = dial.getBoundingClientRect(); const pt = e.touches ? e.touches[0] : e;
    const x = pt.clientX - r.left - r.width / 2, y = pt.clientY - r.top - r.height / 2;
    let a = Math.atan2(y, x) + Math.PI / 2; if (a < 0) a += 2 * Math.PI;
    return {a, dist: Math.hypot(x, y) * (240 / r.width)};
  }
  function hand(target) { const dx = target.x - C, dy = target.y - C; return '<div class="pk-hand" style="width:' + Math.hypot(dx, dy) + 'px;transform:rotate(' + Math.atan2(dy, dx) + 'rad)"></div><div class="pk-dot" style="left:' + target.x + 'px;top:' + target.y + 'px"></div>'; }
  function dragDial(dial, onPick, onEnd) {
    let down = false;
    const mv = (e) => { if (!down) return; e.preventDefault(); onPick(angleOf(dial, e), false); };
    dial.addEventListener('mousedown', (e) => { down = true; onPick(angleOf(dial, e), false); });
    dial.addEventListener('touchstart', (e) => { down = true; onPick(angleOf(dial, e), false); }, {passive: true});
    window.addEventListener('mousemove', mv); dial.addEventListener('touchmove', mv);
    const up = (e) => { if (down) { down = false; onEnd && onEnd(); } };
    window.addEventListener('mouseup', up); dial.addEventListener('touchend', up);
  }

  // ---------------------------------------------------------------- clock (24 h)
  function attachTime(input) {
    input.setAttribute('autocomplete', 'off'); input.placeholder = 'чч:мм';
    const show = () => {
      const cur = parseTime(input.value) || {h: 11, mi: 0};
      let h = cur.h, mi = cur.mi, mode = 'h';
      const el = popup(input, 'pk-time');
      el.innerHTML = '<div class="pk-digital"><input class="pk-hh" maxlength="2" inputmode="numeric" aria-label="Часы"><span>:</span><input class="pk-mm" maxlength="2" inputmode="numeric" aria-label="Минуты"></div>' +
        '<div class="pk-hint small muted"></div><div class="pk-dial"></div><div class="pk-foot"><button type="button" class="pk-link" data-x="cancel">Отмена</button><button type="button" class="btn o pk-ok" data-x="ok">ОК</button></div>';
      const hh = el.querySelector('.pk-hh'), mm = el.querySelector('.pk-mm'), dial = el.querySelector('.pk-dial'), hint = el.querySelector('.pk-hint');
      const draw = () => {
        hh.value = pad(h); mm.value = pad(mi); hh.classList.toggle('on', mode === 'h'); mm.classList.toggle('on', mode === 'm');
        hint.textContent = mode === 'h' ? 'Выберите час: внешний круг 0–11, внутренний 12–23' : 'Выберите минуты (шаг 5; точное значение можно ввести сверху)';
        let s = '<div class="pk-face"></div>';
        if (mode === 'h') {
          s += hand(h < 12 ? pos(h, 12, R_OUT) : pos(h - 12, 12, R_IN));
          for (let i = 0; i < 12; i++) { const p = pos(i, 12, R_OUT), q = pos(i, 12, R_IN);
            s += '<span class="pk-num' + (h === i ? ' sel' : '') + '" style="left:' + p.x + 'px;top:' + p.y + 'px">' + pad(i) + '</span>';
            s += '<span class="pk-num in' + (h === i + 12 ? ' sel' : '') + '" style="left:' + q.x + 'px;top:' + q.y + 'px">' + (i + 12) + '</span>'; }
        } else {
          s += hand(pos(mi, 60, R_OUT));
          for (let i = 0; i < 12; i++) { const p = pos(i, 12, R_OUT); s += '<span class="pk-num' + (mi === i * 5 ? ' sel' : '') + '" style="left:' + p.x + 'px;top:' + p.y + 'px">' + pad(i * 5) + '</span>'; }
        }
        dial.innerHTML = s;
      };
      dragDial(dial, ({a, dist}) => {
        if (mode === 'h') { const i = Math.round(a / (2 * Math.PI) * 12) % 12; h = dist < (R_OUT + R_IN) / 2 ? i + 12 : i; }
        else mi = (Math.round(a / (2 * Math.PI) * 12) % 12) * 5;
        draw();
      }, () => { if (mode === 'h') { mode = 'm'; draw(); } });
      hh.addEventListener('focus', () => { mode = 'h'; draw(); hh.select(); });
      mm.addEventListener('focus', () => { mode = 'm'; draw(); mm.select(); });
      hh.addEventListener('input', () => { const v = parseInt(hh.value, 10); if (v >= 0 && v < 24) h = v; });
      mm.addEventListener('input', () => { const v = parseInt(mm.value, 10); if (v >= 0 && v < 60) mi = v; });
      [hh, mm].forEach((x) => x.addEventListener('blur', () => { x.value = pad(x === hh ? h : mi); }));
      el.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); setVal(input, pad(h) + ':' + pad(mi)); close(); } });
      el.addEventListener('click', (e) => { const b = e.target.closest('[data-x]'); if (!b) return; if (b.dataset.x === 'ok') setVal(input, pad(h) + ':' + pad(mi)); close(); });
      draw();
    };
    input.addEventListener('click', show);
    input.addEventListener('keydown', (e) => { if (e.key === 'ArrowDown') { e.preventDefault(); show(); } });
  }

  // ---------------------------------------------------------------- timer dial (minutes, > 1 h)
  function attachDuration(input, opt) {
    const min = (opt && opt.min) || 5, max = (opt && opt.max) || 180, step = 5;
    input.setAttribute('autocomplete', 'off');
    const clamp = (v) => Math.max(min, Math.min(max, Math.round(v / step) * step));
    const show = () => {
      let v = clamp(parseInt(input.value, 10) || 30);
      const el = popup(input, 'pk-time pk-dur');
      el.innerHTML = '<div class="pk-digital"><input class="pk-mm on" style="width:64px" maxlength="3" inputmode="numeric" aria-label="Минуты"><span class="small" style="margin-left:6px">мин</span></div>' +
        '<div class="pk-hint small muted">Один оборот = 60 минут; переход через 12 часов добавляет час. От ' + fmtDur(min) + ' до ' + fmtDur(max) + '.</div>' +
        '<div class="pk-dial"></div><div class="pk-foot"><button type="button" class="pk-link" data-h="-60">−1 ч</button><button type="button" class="pk-link" data-h="60">+1 ч</button>' +
        '<span style="flex:1"></span><button type="button" class="pk-link" data-x="cancel">Отмена</button><button type="button" class="btn o pk-ok" data-x="ok">ОК</button></div>';
      const box = el.querySelector('.pk-mm'), dial = el.querySelector('.pk-dial');
      let lastA = null;
      const draw = () => {
        box.value = v; const m = v % 60, laps = Math.floor(v / 60);
        let s = '<div class="pk-face"></div>';
        const full = laps >= 1 ? '<div class="pk-lap"></div>' : '';
        s += full + '<div class="pk-arc" style="background:conic-gradient(rgba(252,163,17,.35) 0 ' + (m / 60 * 360) + 'deg, transparent 0)"></div>';
        s += hand(pos(m, 60, R_OUT));
        for (let i = 0; i < 12; i++) { const p = pos(i, 12, R_OUT); s += '<span class="pk-num' + (m === i * 5 ? ' sel' : '') + '" style="left:' + p.x + 'px;top:' + p.y + 'px">' + pad(i * 5) + '</span>'; }
        s += '<div class="pk-center">' + fmtDur(v) + '</div>';
        dial.innerHTML = s;
      };
      dragDial(dial, ({a}) => {
        const m = (Math.round(a / (2 * Math.PI) * 12) % 12) * 5;
        let laps = Math.floor(v / 60);
        if (lastA !== null) {            // crossing 12 o'clock while dragging: clockwise adds an hour, back removes one
          if (lastA > 1.5 * Math.PI && a < 0.5 * Math.PI) laps++;
          else if (lastA < 0.5 * Math.PI && a > 1.5 * Math.PI) laps--;
        }
        lastA = a;
        v = clamp(Math.max(0, laps) * 60 + m); draw();
      }, () => { lastA = null; });
      box.addEventListener('input', () => { const x = parseInt(box.value, 10); if (x > 0) { v = Math.max(min, Math.min(max, x)); draw(); box.focus(); box.setSelectionRange(box.value.length, box.value.length); } });
      el.addEventListener('click', (e) => {
        const b = e.target.closest('button'); if (!b) return;
        if (b.dataset.h) { v = clamp(v + +b.dataset.h); draw(); return; }
        if (b.dataset.x === 'ok') setVal(input, String(v)); close();
      });
      el.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); setVal(input, String(v)); close(); } });
      draw();
    };
    input.addEventListener('click', show);
    input.addEventListener('keydown', (e) => { if (e.key === 'ArrowDown') { e.preventDefault(); show(); } });
  }

  // "YYYY-MM-DD HH:MM" for the API (same format as before) + validation: required, valid, not in the past (Екатеринбург)
  function combine(dInput, tInput) {
    const d = parseDate(dInput.value), t = parseTime(tInput.value);
    if (!dInput.value.trim()) return {error: 'Укажите дату собеседования'};
    if (!d) return {error: 'Дата: формат дд.мм.гггг'};
    if (!tInput.value.trim()) return {error: 'Укажите время собеседования'};
    if (!t) return {error: 'Время: формат чч:мм (00:00–23:59)'};
    const n = nowTz();
    const a = [d.y, d.m, d.d, t.h, t.mi], b = [n.y, n.m, n.d, n.h, n.mi];
    for (let i = 0; i < 5; i++) { if (a[i] !== b[i]) { if (a[i] < b[i]) return {error: 'Дата и время уже прошли — выберите будущее время'}; break; } }
    return {value: d.y + '-' + pad(d.m) + '-' + pad(d.d) + ' ' + pad(t.h) + ':' + pad(t.mi)};
  }
  function tomorrow() { const n = nowTz(); const t = new Date(Date.UTC(n.y, n.m - 1, n.d + 1)); return fmtDate({y: t.getUTCFullYear(), m: t.getUTCMonth() + 1, d: t.getUTCDate()}); }
  function isoToRu(v) { const m = /^(\d{4})-(\d\d)-(\d\d)/.exec(v || ''); return m ? m[3] + '.' + m[2] + '.' + m[1] : ''; }
  window.AIHRPick = {isoToRu, attachDate, attachTime, attachDuration, combine, parseDate, parseTime, tomorrow, fmtDur, close};
})();
