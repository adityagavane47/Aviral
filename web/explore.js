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
