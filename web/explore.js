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
function exploreLeave() { Object.values(PANES).forEach(p => p.hide && p.hide()); }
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
    if (currentTab() !== 'explore' || E.pane !== 'smooth' || ev.key !== ' ' || ev.target.closest('button, select, input, a')) return;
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
