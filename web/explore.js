'use strict';
/* Explore tab: pictures a non-scientist can understand in a few seconds.
   Uses the helpers from app.js (loadVals, getLut, colourAt, buildGeo, locate, drawMapFor ...). */

const E = { id: null, m: null, geo: null, pane: 'smooth', loading: null };
const PANES = {};                       // name -> { show(), hide() }
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/* ---------- small helpers ---------- */

const exUrl = (id, name) => `/api/sequences/${encodeURIComponent(id)}/files/${name}`;
const exTrackUrl = (m, id, key, i) => exUrl(id, m.tracks[key].files[i]);
// Indian Standard Time is UTC + 5:30. "8:15 am IST"
function istText(iso, withDate = false) {
  const d = new Date(Date.parse(iso) + 330 * 60000);
  const h = d.getUTCHours(), mm = String(d.getUTCMinutes()).padStart(2, '0');
  const t = `${h % 12 || 12}:${mm} ${h < 12 ? 'am' : 'pm'} IST`;
  return withDate ? `${t}, ${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}` : t;
}
const minText = x => String(Math.round(x * 10) / 10);
// the track that shows Aviral's output (falls back to another method if the weights were missing)
const exAiTrack = m => ['aviral', 'rife', 'farneback', 'linear'].find(k => m.tracks[k]);
const isAiMade = (m, i) => m.kinds[i] !== 'observed';

function exPaint(canvas, vals, lut, m) {
  if (canvas.width !== m.width || canvas.height !== m.height) { canvas.width = m.width; canvas.height = m.height; }
  const img = new ImageData(m.width, m.height), px = new Uint32Array(img.data.buffer);
  for (let p = 0; p < vals.length; p++) px[p] = lut[vals[p]];
  canvas.getContext('2d').putImageData(img, 0, 0);
}
async function exPrefetch(urls) {
  let next = 0;
  const worker = async () => { while (next < urls.length) { try { await loadVals(urls[next++]); } catch (e) { /* shown when needed */ } } };
  await Promise.all([worker(), worker(), worker()]);
}
function setBadge(el_, text, ai) { el_.textContent = text; el_.classList.toggle('gen', ai); }

/* ---------- sequence picker ---------- */

function exploreDefault() {
  const l = S.seqs;
  return (l.find(s => /cyclone-arnab/.test(s.id)) || l.find(s => !s.synthetic) || l[0] || {}).id;
}
function exploreListChanged() {
  const pick = $('#exSeq');
  if (!pick) return;
  const keep = E.id;
  pick.replaceChildren(...S.seqs.map(s => el('option', { value: s.id, textContent: s.title + (s.synthetic ? ' (synthetic)' : '') })));
  if (keep && S.seqs.some(s => s.id === keep)) pick.value = keep;
  $('#exEmpty').hidden = S.seqs.length > 0;
}
async function exLoad(id) {
  E.loading = id;
  const m = await api(`/api/sequences/${encodeURIComponent(id)}`);
  if (E.loading !== id) return;
  E.id = id; E.m = m; E.geo = null;
  $('#exSeq').value = id;
  if (m.has_geo) api(`/api/sequences/${encodeURIComponent(id)}/geo`).then(g => { if (E.id === id) { E.geo = buildGeo(g); PANES[E.pane].geo && PANES[E.pane].geo(); } }).catch(console.error);
  PANES[E.pane].load && PANES[E.pane].load();
}
$('#exSeq').onchange = e => exLoad(e.target.value).catch(console.error);

function exploreShow() {
  exploreListChanged();
  $('#exSeqWrap').hidden = !PANES[E.pane].usesSequence;
  const go = () => PANES[E.pane].show && PANES[E.pane].show();
  if (!E.id || !S.seqs.some(s => s.id === E.id)) {
    const id = exploreDefault();
    if (id) exLoad(id).then(go).catch(console.error);
  } else go();
}
function exploreLeave() { if (window.storyClose) storyClose(); Object.values(PANES).forEach(p => p.hide && p.hide()); }
function exSetPane(name) {
  if (PANES[E.pane].hide) PANES[E.pane].hide();
  E.pane = name;
  $$('#exSeg button').forEach(b => b.setAttribute('aria-selected', String(b.dataset.ex === name)));
  $$('.ex-pane').forEach(p => p.hidden = p.id !== `ex-${name}`);
  $('#exSeqWrap').hidden = !PANES[name].usesSequence;
  if (E.m && PANES[name].load && PANES[name].loadedFor !== E.id) { PANES[name].load(); }
  PANES[name].show && PANES[name].show();
}
$('#exSeg').onclick = e => { const b = e.target.closest('button'); if (b) exSetPane(b.dataset.ex); };

/* ---------- 1. Jumpy or smooth ---------- */

(() => {
  const P = { usesSequence: true, i: 0, playing: false, speed: 1, acc: 0, last: 0, token: 0 };
  PANES.smooth = P;
  const cL = $('#plL'), cR = $('#plR'), scrub = $('#plScrub'), TICK = 500;   // one output picture every half second at 1x

  P.load = () => {
    const m = E.m, ai = exAiTrack(m);
    P.loadedFor = E.id; P.i = 0; setPlay(false);
    $('#plTitleL').textContent = `What the satellite gives: one picture every ${minText(m.input_step_min)} minutes`;
    $('#plTitleR').textContent = `With Aviral: one picture every ${minText(m.output_step_min)} minutes`;
    scrub.max = m.times.length - 1; scrub.value = 0;
    $$('.pstage').forEach(s => { s.style.setProperty('--ar', `${m.width} / ${m.height}`); s.style.setProperty('--arn', m.width / m.height); });
    exPrefetch([...m.tracks.inputs.files.map((_, i) => exTrackUrl(m, E.id, 'inputs', i)),
      ...m.tracks[ai].files.map((_, i) => exTrackUrl(m, E.id, ai, i))]);
    render();
  };
  P.show = () => render();
  P.hide = () => setPlay(false);

  async function render() {
    const m = E.m; if (!m) return;
    const token = ++P.token, i = P.i, ai = exAiTrack(m);
    let l, r;
    try { [l, r] = await Promise.all([loadVals(exTrackUrl(m, E.id, 'inputs', i)), loadVals(exTrackUrl(m, E.id, ai, i))]); } catch (e) { return; }
    if (token !== P.token) return;
    const lut = getLut('colour', m);
    exPaint(cL, l, lut, m); exPaint(cR, r, lut, m);
    // the left picture is the latest real one: its own time can be older than "now"
    const held = Number((m.tracks.inputs.files[i].match(/_(\d+)\.png$/) || [])[1] ?? i);
    setBadge($('#plBadgeL'), 'Real satellite picture', false);
    setBadge($('#plBadgeR'), isAiMade(m, i) ? 'AI-made picture' : 'Real satellite picture', isAiMade(m, i));
    $('#plClockL').textContent = istText(m.times[held]);
    $('#plClockR').textContent = istText(m.times[i]);
    scrub.value = i;
  }
  function setPlay(on) {
    P.playing = on && !!E.m;
    $('#plPlay').textContent = P.playing ? 'Pause' : 'Play';
    if (P.playing) { P.last = performance.now(); P.acc = 0; requestAnimationFrame(loop); }
  }
  function loop(ts) {
    if (!P.playing) return;
    P.acc += ts - P.last; P.last = ts;
    const period = TICK / P.speed;
    if (P.acc >= period) {
      const next = (P.i + 1) % E.m.times.length, ai = exAiTrack(E.m);
      if (loaded.has(exTrackUrl(E.m, E.id, 'inputs', next)) && loaded.has(exTrackUrl(E.m, E.id, ai, next))) { P.acc = 0; P.i = next; render(); }
      else P.acc = period;
    }
    requestAnimationFrame(loop);
  }
  $('#plPlay').onclick = () => setPlay(!P.playing);
  $('#plSpeed').onchange = e => P.speed = Number(e.target.value);
  scrub.oninput = () => { P.i = Number(scrub.value); render(); };
  // space plays and pauses here too
  document.addEventListener('keydown', ev => {
    if (currentTab() !== 'explore' || E.pane !== 'smooth' || ev.key !== ' ' || ev.target.closest('button, select, input, a') || (window.storyIsOpen && storyIsOpen())) return;
    ev.preventDefault(); setPlay(!P.playing);
  });
})();

window.addEventListener('resize', () => { if (E.m && currentTab() === 'explore' && PANES[E.pane].resize) PANES[E.pane].resize(); });

/* ---------- 2. Spot the AI ---------- */

(() => {
  const P = { usesSequence: false };
  PANES.spot = P;
  const ROUNDS = 5;
  let G = null, busy = false;
  const cache = {};                                         // sequence id -> manifest

  // small seeded random generator: the same seed gives the same game, nothing is stored anywhere
  function mulberry32(a) {
    return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  async function pickRounds(rng) {
    const pool = [];
    for (const s of S.seqs.filter(s => s.has_truth && !s.synthetic)) {
      try {
        cache[s.id] = cache[s.id] || await api(`/api/sequences/${encodeURIComponent(s.id)}`);
        const m = cache[s.id], ai = m.tracks.aviral;
        if (!m.tracks.truth || !ai) continue;
        m.kinds.forEach((k, i) => { if (k !== 'observed' && ai.scores && ai.scores[i]) pool.push({ id: s.id, i }); });
      } catch (e) { /* skip this sequence */ }
    }
    const rounds = [];
    while (rounds.length < ROUNDS && pool.length) {
      const [r] = pool.splice(Math.floor(rng() * pool.length), 1);
      rounds.push({ ...r, aiLeft: rng() < 0.5 });
    }
    return rounds;
  }
  async function start() {
    const seed = (crypto.getRandomValues(new Uint32Array(1))[0]) >>> 0, rng = mulberry32(seed);
    $('#spotEnd').hidden = true; $('#spotPlay').hidden = false;
    $('#spotReveal').textContent = 'Getting pictures…'; $('#spotNext').hidden = true;
    const rounds = await pickRounds(rng);
    if (!rounds.length) { $('#spotReveal').textContent = 'The game needs a sequence with real hidden pictures to compare against. Make one with python -m aviral.export --window …'; return; }
    G = { rounds, n: 0, score: 0, answered: false };
    await showRound();
  }
  async function showRound() {
    const r = G.rounds[G.n], m = cache[r.id];
    G.answered = false; busy = true;
    $('#spotRound').textContent = `Round ${G.n + 1} of ${G.rounds.length}`;
    $('#spotReveal').textContent = 'Click the picture you think was made by AI.';
    $('#spotNext').hidden = true;
    const [truth, ai] = await Promise.all([loadVals(exTrackUrl(m, r.id, 'truth', r.i)), loadVals(exTrackUrl(m, r.id, 'aviral', r.i))]);
    const lut = getLut('colour', m), left = r.aiLeft ? ai : truth, right = r.aiLeft ? truth : ai;
    for (const [id, vals] of [['#choiceL', left], ['#choiceR', right]]) {
      const b = $(id); b.disabled = false; b.classList.remove('chosen');
      b.style.setProperty('--ar', `${m.width} / ${m.height}`); b.style.setProperty('--arn', m.width / m.height);
      exPaint($('canvas', b), vals, lut, m);
      $('.badge', b).hidden = true;
    }
    busy = false;
  }
  function answer(left) {
    if (!G || G.answered || busy) return;
    const r = G.rounds[G.n], m = cache[r.id], ok = left === r.aiLeft;
    G.answered = true; if (ok) G.score++;
    $('#choiceL').classList.toggle('chosen', left); $('#choiceR').classList.toggle('chosen', !left);
    for (const [id, isAi] of [['#choiceL', r.aiLeft], ['#choiceR', !r.aiLeft]]) {
      const b = $(id), badge = $('.badge', b); b.disabled = true;
      badge.hidden = false; badge.textContent = isAi ? 'AI-made picture' : 'Real satellite picture'; badge.classList.toggle('gen', isAi);
    }
    const err = m.tracks.aviral.scores[r.i].rmse;               // 1 K of difference is 1 °C of difference
    $('#spotReveal').textContent = `${ok ? 'You got it. ' : 'Not this time. '}This one was made by AI. Its typical error is ${err.toFixed(1)} °C.`;
    const last = G.n === G.rounds.length - 1;
    $('#spotNext').textContent = last ? 'See your score' : 'Next round'; $('#spotNext').hidden = false;
    $('#spotNext').focus();
  }
  function next() {
    if (!G || !G.answered) return;
    if (G.n < G.rounds.length - 1) { G.n++; showRound(); return; }
    $('#spotPlay').hidden = true; $('#spotEnd').hidden = false;
    $('#spotScore').textContent = `You spotted the AI ${G.score} out of ${G.rounds.length} times`;
    $('#spotAgain').focus();
  }
  $('#choiceL').onclick = () => answer(true);
  $('#choiceR').onclick = () => answer(false);
  $('#spotNext').onclick = next;
  $('#spotAgain').onclick = () => start();
  document.addEventListener('keydown', ev => {
    if (currentTab() !== 'explore' || E.pane !== 'spot' || !G || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (!G.answered && ev.key === 'ArrowLeft') answer(true);
    else if (!G.answered && ev.key === 'ArrowRight') answer(false);
  });
  P.show = () => { if (!G) start(); };
})();

/* ---------- 3. Story mode: a guided tour of Cyclone Arnab ---------- */

(() => {
  const TICK = 400, root = $('#story');
  const ST = { open: false, step: 0, m: null, id: null, geo: null, i: 0, acc: 0, elapsed: 0, last: 0, paused: false, storm: null, summary: null, token: 0 };
  const cv = $('#stCv'), map = $('#stMap'), ring = $('#stRing');

  // The biggest patch of very cold cloud (colder than -60 C) in the northern Bay of Bengal: the storm.
  function stormCentre(vals, m, geo) {
    if (!geo) return null;
    const g = geo.g, R = g.lat.length, C = g.lat[0].length, st = g.step, cold = new Uint8Array(R * C);
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
      const la = g.lat[r][c], lo = g.lon[r][c], v = vals[Math.min(m.height - 1, r * st) * m.width + Math.min(m.width - 1, c * st)];
      if (la != null && lo != null && v > 0 && la > 12 && lo > 80 && lo < 93 && m.bt_min + (v - 1) / 254 * (m.bt_max - m.bt_min) < 213.15) cold[r * C + c] = 1;
    }
    let best = [];
    const seen = new Uint8Array(R * C);
    for (let s = 0; s < R * C; s++) {
      if (!cold[s] || seen[s]) continue;
      const comp = [], stack = [s]; seen[s] = 1;
      while (stack.length) {
        const q = stack.pop(); comp.push(q);
        const r = Math.floor(q / C), c = q % C;
        for (const [dr, dc] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const rr = r + dr, cc = c + dc;
          if (rr >= 0 && rr < R && cc >= 0 && cc < C && cold[rr * C + cc] && !seen[rr * C + cc]) { seen[rr * C + cc] = 1; stack.push(rr * C + cc); }
        }
      }
      if (comp.length > best.length) best = comp;
    }
    if (!best.length) return null;
    return { x: best.reduce((a, q) => a + (q % C) * st, 0) / best.length, y: best.reduce((a, q) => a + Math.floor(q / C) * st, 0) / best.length };
  }

  const STEPS = [
    { dur: 7, focus: 'stage', track: 'aviral', still: 0, text: m => `This is India, seen from space by ISRO's ${m.satellite} satellite on ${dateText(m)}.` },
    { dur: 9, focus: 'storm', track: 'aviral', still: 0, ring: true, text: () => 'The bright, colourful swirl in the Bay of Bengal is Cyclone Arnab. Colder cloud tops mean taller, stronger storm clouds.' },
    { dur: 8, focus: 'storm', track: 'aviral', still: 0, ring: true, map: true, toCoast: true, text: () => 'It was moving towards the Andhra Pradesh coast.' },
    { dur: 10, focus: 'stage', track: 'inputs', play: true, realOnly: true, text: m => `The satellite takes one picture every ${minText(m.input_step_min)} minutes. Notice how the clouds jump.` },
    { dur: 12, focus: 'time', track: 'aviral', play: true, text: () => 'Aviral fills in the gaps. Every hollow dot on the timeline is a picture made by AI.' },
    { dur: 8, focus: 'bars', track: 'aviral', still: 0, bars: true, text: () => ST.best === 'aviral'
      ? 'Tested on real pictures it had never seen, Aviral was the most accurate of all the methods we compared.'
      : 'Tested on real pictures it had never seen, Aviral was compared with three other methods. The bars show how far off each one was.' },
    { dur: null, focus: 'stage', track: 'aviral', still: 'last', text: () => 'Smoother pictures help people follow fast storms, without a new satellite.' },
  ];
  function dateText(m) { const d = new Date(Date.parse(m.times[0]) + 330 * 60000); return `${d.getUTCDate()} ${['January','February','March','April','May','June','July','August','September','October','November','December'][d.getUTCMonth()]} ${d.getUTCFullYear()}`; }

  const storyId = () => (S.seqs.find(s => /cyclone-arnab/.test(s.id)) || {}).id;
  function updateButton() { const ok = !!storyId(); $('#storyBtn').disabled = !ok; $('#storyBtn').title = ok ? 'A one-minute guided tour of Cyclone Arnab' : 'The Cyclone Arnab sequence has not been made yet'; }
  const prevList = window.exploreListChanged;
  window.exploreListChanged = () => { prevList(); updateButton(); };

  async function open() {
    const id = storyId(); if (!id || ST.open) return;
    ST.open = true; root.hidden = false; document.body.style.overflow = 'hidden';
    $('#stText').textContent = 'Getting the story ready…';
    ST.token++;
    ST.m = await api(`/api/sequences/${encodeURIComponent(id)}`); ST.id = id; ST.geo = null;
    const m = ST.m, ai = exAiTrack(m);
    $('#stStage').style.setProperty('--arn', m.width / m.height);
    if (m.has_geo) api(`/api/sequences/${encodeURIComponent(id)}/geo`).then(g => { ST.geo = buildGeo(g); if (ST.open) draw(); }).catch(() => {});
    api('/api/summary').then(s => {
      const rm = (s.experiments['30to15'] || Object.values(s.experiments)[0]).methods;
      ST.bars = Object.entries(rm).map(([k, v]) => ({ k, label: s.labels[k] || k, rmse: v.rmse })).sort((a, b) => a.rmse - b.rmse);
      ST.best = ST.bars[0].k;
    }).catch(() => { ST.bars = null; ST.best = null; });
    buildTicks();
    await exPrefetch([...m.tracks.inputs.files.map((_, i) => exTrackUrl(m, id, 'inputs', i)), ...m.tracks[ai].files.map((_, i) => exTrackUrl(m, id, ai, i))].slice(0, 4));
    exPrefetch([...m.tracks[ai].files.map((_, i) => exTrackUrl(m, id, ai, i)), ...m.tracks.inputs.files.map((_, i) => exTrackUrl(m, id, 'inputs', i))]);
    go(0);
    ST.last = performance.now(); requestAnimationFrame(loop);
  }
  function close() {
    ST.open = false; root.hidden = true; document.body.style.overflow = '';
  }
  function buildTicks() {
    const m = ST.m, n = m.times.length;
    $('#stTicks').replaceChildren(...m.times.map((t, i) => el('span', { className: `tick ${m.kinds[i] === 'observed' ? 'real' : 'gen'}`, style: `--p:${n > 1 ? i / (n - 1) : 0}` })));
  }
  function go(k) {
    ST.step = Math.max(0, Math.min(STEPS.length - 1, k));
    const s = STEPS[ST.step], m = ST.m;
    ST.elapsed = 0; ST.acc = 0; ST.i = s.still === 'last' ? m.times.length - 1 : (s.still ?? 0);
    ST.track = s.track === 'aviral' ? exAiTrack(m) : s.track;
    $('#stText').textContent = s.text(m);
    $('#stStep').textContent = `Step ${ST.step + 1} of ${STEPS.length}`;
    $('#stDots').replaceChildren(...STEPS.map((_, j) => el('i', { className: j === ST.step ? 'now' : j < ST.step ? 'done' : '' })));
    $('#stBack').disabled = ST.step === 0;
    $('#stNext').textContent = ST.step === STEPS.length - 1 ? 'Finish' : 'Next';
    $('#stTime').classList.toggle('real-only', !!s.realOnly);
    const stage = $('#stStage'), time = $('#stTime'), cap = $('#stCaption');
    [stage, time].forEach(e => e.classList.remove('spot', 'dim'));
    if (s.focus === 'time') { stage.classList.add('dim'); time.classList.add('spot'); }
    else if (s.focus === 'bars') { time.classList.add('dim'); stage.classList.add('spot'); }
    else if (s.focus === 'storm') { time.classList.add('dim'); }
    else { stage.classList.add('spot'); time.classList.add('dim'); }
    const bars = $('#stBars');
    bars.hidden = !(s.bars && ST.bars);
    if (!bars.hidden) {
      const max = Math.max(...ST.bars.map(b => b.rmse));
      bars.replaceChildren(el('h3', { textContent: 'How far off each method was, on average (shorter is better)' }),
        ...ST.bars.map(b => el('div', { className: `row2${b.k === 'aviral' ? ' ours' : ''}` }, el('span', { textContent: b.label }),
          el('div', { className: 'track' }, el('div', { className: 'fill', style: `width:${b.rmse / max * 100}%` })), el('span', { textContent: `${b.rmse.toFixed(1)} °C` }))));
    }
    ST.storm = null;
    draw();
  }
  async function draw() {
    if (!ST.open || !ST.m) return;
    const m = ST.m, s = STEPS[ST.step], token = ++ST.token, i = ST.i;
    let vals;
    try { vals = await loadVals(exTrackUrl(m, ST.id, ST.track, i)); } catch (e) { return; }
    if (token !== ST.token) return;
    exPaint(cv, vals, getLut('colour', m), m);
    const ai = isAiMade(m, i) && ST.track !== 'inputs';
    setBadge($('#stBadge'), ai ? 'AI-made picture' : 'Real satellite picture', ai);
    const held = ST.track === 'inputs' ? Number((m.tracks.inputs.files[i].match(/_(\d+)\.png$/) || [])[1] ?? i) : i;
    $('#stClock').textContent = istText(m.times[held], true);
    $('#stHead').style.setProperty('--p', m.times.length > 1 ? i / (m.times.length - 1) : 0);
    if (s.ring && !ST.storm && ST.geo) ST.storm = stormCentre(vals, m, ST.geo);
    drawOverlays(s);
  }
  function drawOverlays(s) {
    const m = ST.m;
    drawMapFor(map, cv, m, ST.geo, !!s.map, true);
    const ctx = ring.getContext('2d'), r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    ring.width = Math.round(r.width * dpr); ring.height = Math.round(r.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, r.width, r.height);
    if (!s.ring || !ST.storm || !r.width) return;
    const sc = Math.min(r.width / m.width, r.height / m.height), ox = (r.width - m.width * sc) / 2, oy = (r.height - m.height * sc) / 2;
    const X = x => ox + (x + 0.5) * sc, Y = y => oy + (y + 0.5) * sc, cx = X(ST.storm.x), cy = Y(ST.storm.y), rad = Math.max(30, 90 * sc);
    ctx.lineWidth = 3; ctx.strokeStyle = '#7fa8ff'; ctx.beginPath(); ctx.arc(cx, cy, rad, 0, 7); ctx.stroke();
    if (s.toCoast && ST.geo) {                      // an arrow from the storm towards the Andhra Pradesh coast
      const coast = locate(ST.geo.g, 17.0, 82.3);
      if (coast) {
        const tx = X(coast.x), ty = Y(coast.y), a = Math.atan2(ty - cy, tx - cx), sx = cx + Math.cos(a) * (rad + 6), sy = cy + Math.sin(a) * (rad + 6);
        ctx.strokeStyle = '#fff'; ctx.fillStyle = '#fff'; ctx.lineWidth = 2.5; ctx.setLineDash([8, 6]);
        ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(tx - Math.cos(a) * 12, ty - Math.sin(a) * 12); ctx.stroke(); ctx.setLineDash([]);
        ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(tx - Math.cos(a - 0.4) * 16, ty - Math.sin(a - 0.4) * 16); ctx.lineTo(tx - Math.cos(a + 0.4) * 16, ty - Math.sin(a + 0.4) * 16); ctx.closePath(); ctx.fill();
      }
    }
  }
  function loop(ts) {
    if (!ST.open) return;
    const dt = ts - ST.last; ST.last = ts;
    if (!ST.paused && ST.m) {
      const s = STEPS[ST.step];
      ST.elapsed += dt;
      if (s.play) {
        ST.acc += dt;
        if (ST.acc >= TICK) {
          const next = (ST.i + 1) % ST.m.times.length;
          if (loaded.has(exTrackUrl(ST.m, ST.id, ST.track, next))) { ST.acc = 0; ST.i = next; draw(); } else ST.acc = TICK;
        }
      }
      $('#stProg').style.width = s.dur ? `${Math.min(100, ST.elapsed / (s.dur * 1000) * 100)}%` : '0%';
      if (s.dur && ST.elapsed >= s.dur * 1000 && ST.step < STEPS.length - 1) go(ST.step + 1);
    }
    requestAnimationFrame(loop);
  }
  $('#storyBtn').onclick = () => open().catch(console.error);
  $('#stExit').onclick = close;
  $('#stNext').onclick = () => ST.step === STEPS.length - 1 ? close() : go(ST.step + 1);
  $('#stBack').onclick = () => go(ST.step - 1);
  $('#stPause').onclick = () => { ST.paused = !ST.paused; $('#stPause').textContent = ST.paused ? 'Resume' : 'Pause'; };
  document.addEventListener('keydown', ev => {
    if (!ST.open || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (ev.key === 'Escape') { close(); ev.preventDefault(); }
    else if (ev.key === 'ArrowRight') { $('#stNext').click(); ev.preventDefault(); }
    else if (ev.key === 'ArrowLeft') { if (ST.step > 0) go(ST.step - 1); ev.preventDefault(); }
    else if (ev.key === ' ' && !ev.target.closest('button')) { $('#stPause').click(); ev.preventDefault(); }
  });
  window.addEventListener('resize', () => { if (ST.open) draw(); });
  window.storyIsOpen = () => ST.open;
  window.storyClose = close;
  PANES.smooth.__story = ST;
})();

/* ---------- 4. Your city ---------- */

(() => {
  const P = { usesSequence: true };
  PANES.city = P;
  const COLD = 233.15;                                     // -40 C: "stormy clouds"
  const C = { name: null, series: null, frame: 0, px: null, token: 0, times: null };
  const cv = $('#cityCv'), mark = $('#cityMark'), strip = $('#cityStrip');

  function hasGeo() { return !!(E.m && E.m.has_geo); }
  function buttons() {
    const box = $('#cityBtns'); box.replaceChildren();
    for (const [name] of CITIES) {
      const spot = E.geo && E.geo.cities.find(c => c.name === name);
      const b = el('button', { textContent: name, disabled: !spot, title: spot ? '' : 'This city is not in this picture' });
      b.setAttribute('aria-pressed', String(C.name === name));
      b.onclick = () => select(name);
      box.append(b);
    }
    const note = $('#cityNote');
    note.hidden = hasGeo();
    note.textContent = hasGeo() ? '' : 'This sequence has no latitude and longitude, so cities cannot be placed on it. Choose an INSAT sequence above.';
    $('#cityBtns').hidden = !hasGeo();
  }
  P.load = () => { P.loadedFor = E.id; C.series = null; C.px = null; $('#cityMain').hidden = true; buttons(); };
  P.geo = () => { buttons(); if (C.name) select(C.name); };
  P.show = () => { buttons(); if (C.name && E.geo && !C.series) select(C.name); };
  P.resize = () => { if (C.series) { drawMark(); drawStrip(); } };

  async function select(name) {
    const spot = E.geo && E.geo.cities.find(c => c.name === name);
    if (!spot) return;
    C.name = name; C.px = spot; buttons();
    const m = E.m, id = E.id, track = exAiTrack(m), token = ++C.token;
    $('#cityMain').hidden = false;
    $('#citySentence').textContent = 'Looking at the clouds…';
    $('#cityStage').style.setProperty('--arn', m.width / m.height); $('#cityStage').style.setProperty('--ar', `${m.width} / ${m.height}`);
    const all = await Promise.all(m.tracks[track].files.map((_, i) => loadVals(exTrackUrl(m, id, track, i))));
    if (token !== C.token || E.id !== id) return;
    // mean of the 3x3 pixels around the city (kelvin); pixels with no data are left out
    const cx = Math.round(spot.x), cy = Math.round(spot.y);
    C.series = all.map(vals => {
      let sum = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const x = cx + dx, y = cy + dy;
        if (x < 0 || y < 0 || x >= m.width || y >= m.height) continue;
        const v = vals[y * m.width + x];
        if (v > 0) { sum += m.bt_min + (v - 1) / 254 * (m.bt_max - m.bt_min); n++; }
      }
      return n ? sum / n : null;
    });
    const cold = C.series.map((k, i) => [k, i]).filter(([k]) => k != null).sort((a, b) => a[0] - b[0])[0];
    C.frame = cold && cold[0] < COLD ? cold[1] : 0;          // start on the stormiest moment
    $('#citySentence').textContent = sentence(name);
    drawKey(); await showFrame(C.frame);
  }
  const noZone = t => t.replace(' IST', '');
  function sentence(name) {
    const m = E.m, runs = [];
    let start = null;
    C.series.forEach((k, i) => {
      const on = k != null && k < COLD;
      if (on && start == null) start = i;
      if ((!on || i === C.series.length - 1) && start != null) { runs.push([start, on ? i : i - 1]); start = null; }
    });
    if (!runs.length) return `No stormy clouds passed over ${name} in this period.`;
    const txt = runs.map(([a, b]) => a === b ? `at ${istText(m.times[a])}` : `from ${noZone(istText(m.times[a]))} to ${istText(m.times[b])}`);
    return `Stormy clouds (colder than -40 °C) were over ${name} ${txt.join(' and ')}.`;
  }
  async function showFrame(i) {
    const m = E.m, track = exAiTrack(m), token = ++C.token;
    C.frame = i;
    const vals = await loadVals(exTrackUrl(m, E.id, track, i));
    if (token !== C.token) return;
    exPaint(cv, vals, getLut('colour', m), m);
    const ai = isAiMade(m, i);
    setBadge($('#cityBadge'), ai ? 'AI-made picture' : 'Real satellite picture', ai);
    drawMark(); drawStrip();
    const k = C.series[i];
    $('#cityNow').textContent = `${istText(m.times[i])}: ${k == null ? 'no data' : `${(k - 273.15).toFixed(0).replace('-', '−')} °C over ${C.name}`}. ${ai ? 'This picture was made by AI.' : 'This is a real satellite picture.'}`;
  }
  function drawMark() {
    const m = E.m, ctx = mark.getContext('2d'), r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    mark.width = Math.round(r.width * dpr); mark.height = Math.round(r.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, r.width, r.height);
    if (!C.px || !r.width) return;
    const sc = Math.min(r.width / m.width, r.height / m.height), ox = (r.width - m.width * sc) / 2, oy = (r.height - m.height * sc) / 2;
    const x = ox + (C.px.x + 0.5) * sc, y = oy + (C.px.y + 0.5) * sc;
    ctx.lineWidth = 3; ctx.strokeStyle = '#fff'; ctx.beginPath(); ctx.arc(x, y, 12, 0, 7); ctx.stroke();
    ctx.lineWidth = 1.5; ctx.strokeStyle = 'rgba(4,7,13,0.9)'; ctx.beginPath(); ctx.arc(x, y, 14.5, 0, 7); ctx.stroke();
    ctx.font = '600 15px system-ui, sans-serif'; ctx.lineWidth = 4; ctx.strokeStyle = 'rgba(4,7,13,0.85)'; ctx.fillStyle = '#fff'; ctx.lineJoin = 'round';
    const tx = x + 20 + ctx.measureText(C.name).width > r.width ? x - 20 - ctx.measureText(C.name).width : x + 20;
    ctx.strokeText(C.name, tx, y + 5); ctx.fillText(C.name, tx, y + 5);
  }
  // one coloured cell per picture, same infrared colours as everywhere else; filled dot = real, hollow dot = AI-made
  function drawStrip() {
    if (!C.series) return;
    const m = E.m, n = C.series.length, r = strip.getBoundingClientRect(), dpr = window.devicePixelRatio || 1, W = r.width, H = 92;
    strip.width = Math.round(W * dpr); strip.height = Math.round(H * dpr);
    const ctx = strip.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    const cw = W / n, top = 2, ch = 38;
    C.series.forEach((k, i) => {
      const c = k == null ? NODATA : colourAt(k, 'colour');
      ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; ctx.fillRect(i * cw, top, Math.ceil(cw), ch);
    });
    ctx.lineWidth = 2; ctx.strokeStyle = '#7fa8ff'; ctx.strokeRect(C.frame * cw + 1, top + 1, cw - 2, ch - 2);
    ctx.lineWidth = 2; ctx.strokeStyle = '#aab6cc'; ctx.fillStyle = '#aab6cc';
    for (let i = 0; i < n; i++) {
      const x = (i + 0.5) * cw, y = top + ch + 12;
      ctx.beginPath(); ctx.arc(x, y, Math.min(4, cw / 3), 0, 7);
      if (m.kinds[i] === 'observed') ctx.fill(); else ctx.stroke();
    }
    ctx.font = '11px system-ui, sans-serif'; ctx.fillStyle = '#8493ab'; ctx.textBaseline = 'top';
    const every = Math.max(1, Math.ceil(92 / cw));
    for (let i = 0; i < n; i += every) {
      const t = istText(m.times[i]), w = ctx.measureText(t).width, x = Math.min(W - w, Math.max(0, (i + 0.5) * cw - w / 2));
      ctx.fillText(t, x, top + ch + 26);
    }
    ctx.textBaseline = 'alphabetic'; ctx.fillStyle = '#8493ab';
    ctx.fillText('● real satellite picture   ○ AI-made picture', 0, H - 2);
  }
  function drawKey() {
    const m = E.m, c = $('#cityKey'), ctx = c.getContext('2d'), img = ctx.createImageData(c.width, 1), px = new Uint32Array(img.data.buffer);
    for (let x = 0; x < c.width; x++) px[x] = pack(colourAt(m.bt_min + (x + 0.5) / c.width * (m.bt_max - m.bt_min), 'colour'));
    ctx.putImageData(img, 0, 0);
    const lo = m.bt_min - K0, hi = m.bt_max - K0, box = $('#cityKeyTicks');
    box.replaceChildren(...[-80, -60, -40, -20, 0, 20, 40].map(t => el('span', { textContent: minus(String(t)), style: `left:${(t - lo) / (hi - lo) * 100}%` })));
  }
  strip.addEventListener('click', ev => {
    if (!C.series) return;
    const r = strip.getBoundingClientRect();
    showFrame(Math.min(C.series.length - 1, Math.max(0, Math.floor((ev.clientX - r.left) / r.width * C.series.length))));
  });
})();
