'use strict';

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const K0 = 273.15;           // kelvin -> °C
const FPS = 3;               // frames per second at 1× speed
const ORDER = ['truth', 'inputs', 'aviral', 'rife', 'farneback', 'linear'];
const GENERATED = new Set(['aviral', 'rife', 'farneback', 'linear', 'persistence']);

const S = {
  seqs: [], id: null, m: null, i: 0, playing: false, speed: 1,
  mode: 'side', scale: 'colour', overlay: false, map: false, channel: 'tir1', a: null, b: null, split: 0.5, hover: null,
};
const cur = { a: null, b: null };     // raw 8-bit values of the frame on screen
let renderToken = 0;

/* ---------- small helpers ---------- */

const pad = n => String(n).padStart(2, '0');
const utc = iso => { const d = new Date(iso); return { t: `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`,
  d: `${d.getUTCDate()} ${['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][d.getUTCMonth()]} ${d.getUTCFullYear()}` }; };
const minus = s => s.replace('-', '−');
const fmt = (v, d = 2) => (v == null || Number.isNaN(v)) ? '–' : minus(Number(v).toFixed(d));
const api = async url => { const r = await fetch(url); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); };
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const trackKeys = m => [...ORDER.filter(k => m.tracks[k]), ...Object.keys(m.tracks).filter(k => !ORDER.includes(k))];
const fileUrl = (name) => `/api/sequences/${encodeURIComponent(S.id)}/files/${name}`;

/* ---------- colour scales (same for every frame and every method) ---------- */

// Enhanced infrared: greys for warm areas, then blue, green, yellow, red, purple below 243 K.
const IR_STOPS = [[330, [14, 18, 26]], [243, [212, 216, 222]], [242, [58, 108, 236]], [233, [52, 200, 110]],
  [223, [248, 222, 60]], [213, [232, 60, 44]], [200, [150, 40, 176]], [180, [238, 214, 255]]];
const OVERLAY1 = [0, 224, 255], OVERLAY2 = [255, 61, 203];     // classical flow off / Aviral off
const NODATA = [4, 7, 13];
const lutCache = {};

const pack = ([r, g, b]) => ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;
const lerp = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));

function colourAt(K, scale) {
  if (scale === 'grey') { const g = Math.round(10 + 235 * Math.min(1, Math.max(0, (330 - K) / 150))); return [g, g, g]; }
  if (K >= IR_STOPS[0][0]) return IR_STOPS[0][1];
  for (let i = 1; i < IR_STOPS.length; i++) {
    const [k1, c1] = IR_STOPS[i - 1], [k2, c2] = IR_STOPS[i];
    if (K >= k2) return lerp(c1, c2, (k1 - K) / (k1 - k2));
  }
  return IR_STOPS[IR_STOPS.length - 1][1];
}
function getLut(scale, m) {
  const key = `${scale}${m.bt_min}${m.bt_max}`;
  if (!lutCache[key]) {
    const l = new Uint32Array(256);
    l[0] = pack(NODATA);
    for (let v = 1; v < 256; v++) l[v] = pack(colourAt(m.bt_min + (v - 1) / 254 * (m.bt_max - m.bt_min), scale));
    lutCache[key] = l;
  }
  return lutCache[key];
}
// Difference: blue (generated colder) - dark - red (generated warmer), ±20 K. Index = vb - va + 254.
const DIFF_MID = [22, 29, 44], DIFF_BLUE = [47, 120, 235], DIFF_RED = [235, 74, 58];
function diffColour(dK) { const t = Math.max(-1, Math.min(1, dK / 20)); return t < 0 ? lerp(DIFF_MID, DIFF_BLUE, -t) : lerp(DIFF_MID, DIFF_RED, t); }
function getDiffLut(m) {
  if (!lutCache.diff) {
    const k = (m.bt_max - m.bt_min) / 254, l = new Uint32Array(509);
    for (let d = -254; d <= 254; d++) l[d + 254] = pack(diffColour(d * k));
    lutCache.diff = l;
  }
  return lutCache.diff;
}

/* ---------- loading frames ---------- */

const scratch = document.createElement('canvas');
const sctx = scratch.getContext('2d', { willReadFrequently: true });
const frameCache = new Map();    // url -> Promise<Uint8Array>
const loaded = new Set();

function loadVals(url) {
  if (!frameCache.has(url)) {
    const p = fetch(url).then(r => { if (!r.ok) throw new Error(`Could not load ${url}`); return r.blob(); })
      .then(b => createImageBitmap(b, { colorSpaceConversion: 'none' }))
      .then(bm => {
        scratch.width = bm.width; scratch.height = bm.height;
        sctx.drawImage(bm, 0, 0);
        const px = sctx.getImageData(0, 0, bm.width, bm.height).data, out = new Uint8Array(bm.width * bm.height);
        for (let i = 0; i < out.length; i++) out[i] = px[i * 4];
        bm.close(); loaded.add(url);
        return out;
      }).catch(e => { frameCache.delete(url); throw e; });
    frameCache.set(url, p);
  }
  return frameCache.get(url);
}
const trackUrl = (key, i) => fileUrl(S.m.tracks[key].files[i]);

async function prefetchUrls(files) {
  const id = S.id;
  let next = 0;
  const worker = async () => {
    while (next < files.length && S.id === id) {
      const u = files[next++];
      try { await loadVals(u); } catch (e) { /* shown when the frame is needed */ }
      showLoading();
    }
  };
  await Promise.all([worker(), worker(), worker()]);
  showLoading();
}
async function prefetch(key) {
  if (!S.m || !key || !S.m.tracks[key]) return;
  return prefetchUrls(S.m.tracks[key].files.map((_, i) => trackUrl(key, i)));
}
function prefetchLeft() {
  if (chanActive()) prefetchUrls(S.m.channels[S.channel].files.filter(Boolean).map(fileUrl)); else prefetch(S.a);
}
// every image the screen needs for frame i
function urlsFor(i) {
  const u = [leftSource(i).url, trackUrl(S.b, i)];
  if (S.overlay && overlayOk() && !chanActive()) u.push(trackUrl('truth', i), trackUrl('aviral', i), trackUrl('farneback', i));
  return [...new Set(u)];
}
function showLoading() {
  if (!S.m) return;
  const keys = [...new Set([chanActive() ? null : S.a, S.b, ...(S.overlay && !chanActive() ? ['truth', 'aviral', 'farneback'] : [])])].filter(k => k && S.m.tracks[k]);
  const all = keys.flatMap(k => S.m.tracks[k].files.map((_, i) => trackUrl(k, i)));
  if (chanActive()) all.push(...S.m.channels[S.channel].files.filter(Boolean).map(fileUrl));
  const n = all.filter(u => loaded.has(u)).length;
  const box = $('#loading');
  box.hidden = n >= all.length;
  box.textContent = `Loading frames ${n} of ${all.length}`;
}
const frameReady = i => urlsFor(i).every(u => loaded.has(u));

/* ---------- other satellite channels (left viewer only; not interpolated) ---------- */

const chanActive = () => !!(S.m && S.m.channels && S.channel !== 'tir1' && S.m.channels[S.channel]);
// The real observation closest in time to frame i (the earlier one if two are equally close).
function nearestReal(ch, i) {
  const t = S.tms; let best = -1, bd = Infinity;
  ch.files.forEach((f, j) => { if (f && Math.abs(t[j] - t[i]) < bd) { bd = Math.abs(t[j] - t[i]); best = j; } });
  return best;
}
function leftSource(i) {
  const m = S.m;
  if (!chanActive()) return { url: trackUrl(S.a, i), lo: m.bt_min, hi: m.bt_max, key: null, j: i };
  const ch = m.channels[S.channel], j = nearestReal(ch, i);
  return { url: fileUrl(ch.files[j]), lo: ch.min, hi: ch.max, key: S.channel, ch, j };
}
const WV_STOPS = [[0, [10, 22, 60]], [0.4, [30, 80, 170]], [0.75, [120, 175, 235]], [1, [250, 252, 255]]];
// Colour of value x (kelvin, or albedo % for visible) in channel `key`.
function channelColour(key, x, lo, hi) {
  if (key === 'vis') { const t = Math.min(1, Math.max(0, x / 100)); const g = Math.round(8 + 247 * Math.pow(t, 0.7)); return [g, g, g]; }
  if (key === 'wv') {                                   // warm = dry = dark blue, cold = moist = white
    const t = Math.min(1, Math.max(0, (hi - x) / (hi - lo)));
    for (let i = 1; i < WV_STOPS.length; i++) if (t <= WV_STOPS[i][0]) {
      const [t0, c0] = WV_STOPS[i - 1], [t1, c1] = WV_STOPS[i]; return lerp(c0, c1, (t - t0) / (t1 - t0));
    }
    return WV_STOPS[WV_STOPS.length - 1][1];
  }
  return colourAt(x, S.scale);                          // TIR2 and MIR use the infrared scale
}
function lutFor(src) {
  if (!src.ch) return getLut(S.scale, S.m);
  const k = `ch${src.key}${src.lo}${src.hi}${S.scale}`;
  if (!lutCache[k]) {
    const l = new Uint32Array(256); l[0] = pack(NODATA);
    for (let v = 1; v < 256; v++) l[v] = pack(channelColour(src.key, src.lo + (v - 1) / 254 * (src.hi - src.lo), src.lo, src.hi));
    lutCache[k] = l;
  }
  return lutCache[k];
}
function drawChannelKey() {
  const on = chanActive();
  $('#chKey').hidden = !on;
  $('#viewerBody').classList.toggle('chan-on', on);
  if (!on) return;
  const ch = S.m.channels[S.channel], c = $('#chBar'), ctx = c.getContext('2d'), img = ctx.createImageData(c.width, 1), px = new Uint32Array(img.data.buffer);
  const pct = S.channel === 'vis', lo = ch.min, hi = ch.max;
  for (let x = 0; x < c.width; x++) px[x] = pack(channelColour(S.channel, lo + (x + 0.5) / c.width * (hi - lo), lo, hi));
  ctx.putImageData(img, 0, 0);
  $('#chTitle').textContent = `Left viewer: ${ch.label} (${pct ? '%' : '°C'})`;
  const a = pct ? lo : lo - K0, b = pct ? hi : hi - K0, box = $('#chTicks'), step = pct ? 20 : 20;
  box.replaceChildren();
  for (let t = Math.ceil(a / step) * step; t <= b; t += step) box.append(el('span', { textContent: minus(String(t)), style: `left:${(t - a) / (b - a) * 100}%` }));
}
function fillChannels() {
  const m = S.m, wrap = $('#chanWrap'), pick = $('#pickChannel');
  const keys = ['vis', 'wv', 'tir2', 'mir'].filter(k => m.channels && m.channels[k]);
  wrap.hidden = !keys.length;
  pick.replaceChildren(el('option', { value: 'tir1', textContent: 'Thermal IR' }), ...keys.map(k => el('option', { value: k, textContent: m.channels[k].label })));
  if (!keys.includes(S.channel)) S.channel = 'tir1';
  pick.value = S.channel;
}
$('#pickChannel').onchange = e => {
  S.channel = e.target.value;
  if (chanActive() && S.mode === 'diff') S.mode = 'side';      // a difference between different channels means nothing
  applyMode(); drawChannelKey(); prefetchLeft(); showLoading();
};

/* ---------- drawing ---------- */

const offA = document.createElement('canvas'), offB = document.createElement('canvas');
const cvA = $('#cvA'), cvB = $('#cvB'), cvX = $('#cvX');

function overlayOk() {
  const t = S.m && S.m.tracks;
  return !!(t && t.truth && t.aviral && t.farneback);
}
async function overlayMask(i) {
  const m = S.m;
  if (!S.overlay || !overlayOk() || chanActive() || m.kinds[i] === 'observed') return null;
  const [tr, av, fb] = await Promise.all(['truth', 'aviral', 'farneback'].map(k => loadVals(trackUrl(k, i))));
  const thr = 5 / ((m.bt_max - m.bt_min) / 254), mask = new Uint8Array(tr.length);
  for (let p = 0; p < tr.length; p++) {
    if (!tr[p] || !av[p] || !fb[p]) continue;
    const avBad = Math.abs(av[p] - tr[p]) > thr, fbBad = Math.abs(fb[p] - tr[p]) > thr;
    mask[p] = fbBad && !avBad ? 1 : avBad && !fbBad ? 2 : 0;
  }
  return mask;
}
function paint(canvas, vals, lut, mask) {
  const m = S.m, img = new ImageData(m.width, m.height), px = new Uint32Array(img.data.buffer);
  const c1 = pack(OVERLAY1), c2 = pack(OVERLAY2);
  for (let p = 0; p < vals.length; p++) px[p] = lut[vals[p]];
  if (mask) for (let p = 0; p < mask.length; p++) if (mask[p]) px[p] = mask[p] === 1 ? c1 : c2;
  canvas.getContext('2d').putImageData(img, 0, 0);
}

async function render() {
  const m = S.m;
  if (!m) return;
  const token = ++renderToken, i = S.i;
  let a, b, mask;
  const srcA = leftSource(i);
  try {
    [a, b, mask] = await Promise.all([loadVals(srcA.url), loadVals(trackUrl(S.b, i)), overlayMask(i)]);
  } catch (e) { $('#loading').hidden = false; $('#loading').textContent = e.message; return; }
  if (token !== renderToken) return;
  cur.a = a; cur.b = b; cur.srcA = srcA;

  if (S.mode === 'diff') {
    const l = getDiffLut(m), img = new ImageData(m.width, m.height), px = new Uint32Array(img.data.buffer), nd = pack(NODATA);
    for (let p = 0; p < a.length; p++) px[p] = (a[p] && b[p]) ? l[b[p] - a[p] + 254] : nd;
    cvX.getContext('2d').putImageData(img, 0, 0);
  } else {
    const lut = getLut(S.scale, m);
    paint(offA, a, lutFor(srcA), mask); paint(offB, b, lut, mask);
    if (S.mode === 'side') { cvA.getContext('2d').drawImage(offA, 0, 0); cvB.getContext('2d').drawImage(offB, 0, 0); }
    else drawSwipe();
  }
  updateBadges(); updateScores(); updateLegends(mask); drawChannelKey(); drawMaps();
  if (S.hover) updateHover();
}

function drawSwipe() {
  if (S.mode !== 'swipe' || !cur.a) return;
  const m = S.m, ctx = cvX.getContext('2d'), r = cvX.getBoundingClientRect();
  const sc = Math.min(r.width / m.width, r.height / m.height), ox = (r.width - m.width * sc) / 2;
  const sx = Math.round(Math.min(m.width, Math.max(0, (S.split * r.width - ox) / sc)));
  ctx.drawImage(offA, 0, 0);
  if (sx < m.width) ctx.drawImage(offB, sx, 0, m.width - sx, m.height, sx, 0, m.width - sx, m.height);
  const dv = $('#divider');
  dv.style.left = `${S.split * 100}%`;
  dv.setAttribute('aria-valuenow', Math.round(S.split * 100));
}

function badgeFor(key, i) {
  const kind = S.m.kinds[i];
  if (kind === 'observed' || key === 'truth') return { text: 'Real frame', gen: false };
  if (key === 'inputs') return { text: 'Held from the last real frame', gen: false };
  return { text: kind === 'forecast' ? 'Generated forecast' : 'Generated', gen: true };
}
function updateBadges() {
  for (const [ids, key] of [[['badgeA', 'badgeXA'], S.a], [['badgeB', 'badgeXB'], S.b]]) {
    let b = badgeFor(key, S.i);
    if (key === S.a && chanActive()) {      // other channels are never generated
      b = { text: leftSource(S.i).j === S.i ? 'Real observation' : 'Nearest real observation, not interpolated', gen: false };
    }
    ids.forEach(id => { const e = $('#' + id); e.textContent = b.text; e.classList.toggle('gen', b.gen); });
  }
}

/* ---------- map: lat/lon lines and cities, placed with the sequence's own lat/lon grid ---------- */

const CITIES = [['Mumbai', 19.08, 72.88], ['Delhi', 28.61, 77.21], ['Kolkata', 22.57, 88.36],
  ['Chennai', 13.08, 80.27], ['Visakhapatnam', 17.69, 83.22]];
let geo = null;          // { g: raw grid, lines: [[x1,y1,x2,y2]...], labels: [{x,y,text,kind}], cities: [{name,x,y}] }

// Contour lines of one field (latitude or longitude) every 5 degrees, found cell by cell on the grid
// (marching squares), so they follow the real, curved pixel layout. Coordinates are pixel indices.
function contourField(F, st, kind) {
  const R = F.length, C = F[0].length, lines = [], cand = {};
  let lo = Infinity, hi = -Infinity;
  F.forEach(r => r.forEach(v => { if (v != null) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
  for (let L = Math.ceil(lo / 5) * 5; L <= hi; L += 5) {
    for (let r = 0; r < R - 1; r++) for (let c = 0; c < C - 1; c++) {
      const v = [F[r][c], F[r][c + 1], F[r + 1][c + 1], F[r + 1][c]];       // top-left, top-right, bottom-right, bottom-left
      if (v.some(x => x == null)) continue;
      const pts = [[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]], hit = [];
      for (let e = 0; e < 4; e++) {                                         // edges: top, right, bottom, left
        const a = v[e], b = v[(e + 1) % 4];
        if ((a < L) !== (b < L)) {
          const t = (L - a) / (b - a), p = pts[e], q = pts[(e + 1) % 4];
          hit.push({ e, x: (p[0] + (q[0] - p[0]) * t) * st, y: (p[1] + (q[1] - p[1]) * t) * st });
        }
      }
      for (let k = 0; k + 1 < hit.length; k += 2) lines.push([hit[k].x, hit[k].y, hit[k + 1].x, hit[k + 1].y]);
      hit.forEach(h => {                                                    // where a line leaves the picture: label it there
        const edge = h.e === 3 && c === 0 ? 'left' : h.e === 1 && c === C - 2 ? 'right' : h.e === 2 && r === R - 2 ? 'bottom' : h.e === 0 && r === 0 ? 'top' : null;
        if (edge) (cand[L] = cand[L] || []).push({ ...h, edge });
      });
    }
  }
  const labels = [], want = kind === 'lat' ? ['left', 'right'] : ['bottom', 'top'];
  Object.entries(cand).forEach(([L, list]) => {
    const pick = list.find(h => h.edge === want[0]) || list.find(h => h.edge === want[1]);
    if (pick) labels.push({ x: pick.x, y: pick.y, edge: pick.edge, text: `${minus(String(Math.abs(L)))}°${kind === 'lat' ? (L < 0 ? 'S' : 'N') : (L < 0 ? 'W' : 'E')}` });
  });
  return { lines, labels };
}
// Find the pixel of a lat/lon point: locate the grid cell that contains it, then solve the bilinear map inside it.
function locate(g, lat, lon) {
  const R = g.lat.length, C = g.lat[0].length, st = g.step;
  for (let r = 0; r < R - 1; r++) for (let c = 0; c < C - 1; c++) {
    const A = [g.lat[r][c], g.lat[r][c + 1], g.lat[r + 1][c + 1], g.lat[r + 1][c]], O = [g.lon[r][c], g.lon[r][c + 1], g.lon[r + 1][c + 1], g.lon[r + 1][c]];
    if (A.some(x => x == null) || O.some(x => x == null)) continue;
    if (lat < Math.min(...A) || lat > Math.max(...A) || lon < Math.min(...O) || lon > Math.max(...O)) continue;
    let u = 0.5, v = 0.5;
    for (let it = 0; it < 12; it++) {                                        // Newton's method on the bilinear patch
      const w = [(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v];
      const fa = w.reduce((s, x, i) => s + x * A[i], 0) - lat, fo = w.reduce((s, x, i) => s + x * O[i], 0) - lon;
      const dau = (A[1] - A[0]) * (1 - v) + (A[2] - A[3]) * v, dav = (A[3] - A[0]) * (1 - u) + (A[2] - A[1]) * u;
      const dou = (O[1] - O[0]) * (1 - v) + (O[2] - O[3]) * v, dov = (O[3] - O[0]) * (1 - u) + (O[2] - O[1]) * u;
      const det = dau * dov - dav * dou;
      if (Math.abs(det) < 1e-12) break;
      u -= (fa * dov - fo * dav) / det; v -= (dau * fo - dou * fa) / det;
    }
    if (u >= -1e-3 && u <= 1.001 && v >= -1e-3 && v <= 1.001) return { x: (c + u) * st, y: (r + v) * st };
  }
  return null;
}
function buildGeo(g) {
  const st = g.step, la = contourField(g.lat, st, 'lat'), lo = contourField(g.lon, st, 'lon');
  return { g, lines: [...la.lines, ...lo.lines], labels: [...la.labels, ...lo.labels],
    cities: CITIES.map(([name, lat, lon]) => ({ name, ...locate(g, lat, lon) })).filter(c => c.x != null) };
}
// Latitude and longitude at a pixel (bilinear between the four nearest grid points).
function latLonAt(p) {
  if (!geo) return null;
  const g = geo.g, st = g.step, R = g.lat.length, C = g.lat[0].length;
  const fc = Math.min(C - 1, Math.max(0, p.x / st)), fr = Math.min(R - 1, Math.max(0, p.y / st));
  const c = Math.min(C - 2, Math.floor(fc)), r = Math.min(R - 2, Math.floor(fr)), u = fc - c, v = fr - r;
  const at = (F) => [F[r][c], F[r][c + 1], F[r + 1][c + 1], F[r + 1][c]];
  const w = [(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], A = at(g.lat), O = at(g.lon);
  if (A.some(x => x == null) || O.some(x => x == null)) return null;
  return { lat: w.reduce((s, x, i) => s + x * A[i], 0), lon: w.reduce((s, x, i) => s + x * O[i], 0) };
}
const latLonText = ll => ll ? `${Math.abs(ll.lat).toFixed(2)}°${ll.lat < 0 ? 'S' : 'N'} ${Math.abs(ll.lon).toFixed(2)}°${ll.lon < 0 ? 'W' : 'E'}` : '';

function drawMap(overlay, canvas) { drawMapFor(overlay, canvas, S.m, geo, S.map); }
// Draws lat/lon lines, degree labels and cities for sequence `m` with grid `geo` (also used by the Explore tab).
function drawMapFor(overlay, canvas, m, geo, on, cities = true) {
  const ctx = overlay.getContext('2d'), r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  overlay.width = Math.round(r.width * dpr); overlay.height = Math.round(r.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, r.width, r.height);
  if (!on || !geo || !r.width) return;
  const sc = Math.min(r.width / m.width, r.height / m.height), ox = (r.width - m.width * sc) / 2, oy = (r.height - m.height * sc) / 2;
  const X = x => ox + (x + 0.5) * sc, Y = y => oy + (y + 0.5) * sc;
  ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(220,229,244,0.28)'; ctx.beginPath();
  geo.lines.forEach(([x1, y1, x2, y2]) => { ctx.moveTo(X(x1), Y(y1)); ctx.lineTo(X(x2), Y(y2)); });
  ctx.stroke();
  ctx.font = '11px system-ui, sans-serif'; ctx.fillStyle = 'rgba(220,229,244,0.75)'; ctx.strokeStyle = 'rgba(4,7,13,0.8)'; ctx.lineWidth = 3; ctx.lineJoin = 'round';
  const placed = [];                                          // skip a degree label that would sit on top of another one
  geo.labels.forEach(l => {
    const w = ctx.measureText(l.text).width;
    let x = X(l.x), y = Y(l.y);
    if (l.edge === 'left') { x += 4; y -= 3; } else if (l.edge === 'right') { x -= w + 4; y -= 3; }
    else if (l.edge === 'bottom') { x -= w / 2; y -= 5; } else { x -= w / 2; y += 12; }
    const box = [x - 3, y - 11, x + w + 3, y + 3];
    if (placed.some(b => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) return;
    placed.push(box);
    ctx.strokeText(l.text, x, y); ctx.fillText(l.text, x, y);
  });
  ctx.font = '12px system-ui, sans-serif'; ctx.fillStyle = '#fff';
  (cities ? geo.cities : []).forEach(c => {
    const x = X(c.x), y = Y(c.y);
    ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(4,7,13,0.85)'; ctx.strokeText(c.name, x + 7, y + 4); ctx.fillText(c.name, x + 7, y + 4);
    ctx.beginPath(); ctx.arc(x, y, 3, 0, 7); ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = 'rgba(4,7,13,0.9)'; ctx.stroke();
  });
}
function drawMaps() {
  const pairs = S.mode === 'side' ? [['mapA', cvA], ['mapB', cvB]] : [['mapX', cvX]];
  pairs.forEach(([id, cv]) => drawMap($('#' + id), cv));
}
$('#mapToggle').onchange = e => { S.map = e.target.checked; drawMaps(); };
window.addEventListener('resize', () => { if (S.m) drawMaps(); });

/* ---------- hover: temperature in both viewers ---------- */

function pixelAt(ev, node) {
  const m = S.m, r = node.getBoundingClientRect(), sc = Math.min(r.width / m.width, r.height / m.height);
  const ox = (r.width - m.width * sc) / 2, oy = (r.height - m.height * sc) / 2;
  const x = Math.floor((ev.clientX - r.left - ox) / sc), y = Math.floor((ev.clientY - r.top - oy) / sc);
  return (x < 0 || y < 0 || x >= m.width || y >= m.height) ? null : { x, y };
}
function tempText(vals, p, src = { lo: S.m.bt_min, hi: S.m.bt_max, key: null }) {
  const v = vals && vals[p.y * S.m.width + p.x];
  if (v === undefined) return '';
  if (v === 0) return 'No data';
  const x = src.lo + (v - 1) / 254 * (src.hi - src.lo);
  return src.key === 'vis' ? `${x.toFixed(1)} %` : `${minus((x - K0).toFixed(1))} °C`;
}
function placeCross(cross, canvas, p) {
  const m = S.m, r = canvas.getBoundingClientRect(), sc = Math.min(r.width / m.width, r.height / m.height);
  cross.style.left = `${(r.width - m.width * sc) / 2 + (p.x + 0.5) * sc}px`;
  cross.style.top = `${(r.height - m.height * sc) / 2 + (p.y + 0.5) * sc}px`;
  cross.hidden = false;
}
function updateHover() {
  const p = S.hover;
  if (!p) { $$('.cross').forEach(c => c.hidden = true); ['tempA', 'tempB'].forEach(id => $('#' + id).textContent = ''); $('#diffReadout').hidden = true; return; }
  const ll = latLonText(latLonAt(p)), sep = ll ? ' · ' : '';
  $('#tempA').textContent = tempText(cur.a, p, cur.srcA) + sep + ll;
  $('#tempB').textContent = tempText(cur.b, p) + sep + ll;
  if (S.mode === 'side') { placeCross($('#crossA'), cvA, p); placeCross($('#crossB'), cvB, p); }
  else placeCross($('#crossX'), cvX, p);
  const chip = $('#diffReadout');
  if (S.mode === 'diff' && cur.a && cur.b) {
    const i = p.y * S.m.width + p.x, a = cur.a[i], b = cur.b[i];
    chip.hidden = false;
    chip.textContent = (a && b) ? `${(b - a) >= 0 ? '+' : ''}${fmt((b - a) * (S.m.bt_max - S.m.bt_min) / 254, 1)} K` : 'No data';
  } else chip.hidden = true;
}
for (const cv of [cvA, cvB, cvX]) {
  cv.addEventListener('pointermove', ev => { if (S.m) { S.hover = pixelAt(ev, cv); updateHover(); } });
  cv.addEventListener('pointerleave', () => { S.hover = null; updateHover(); });
}

/* ---------- swipe divider ---------- */

(() => {
  const dv = $('#divider'), stage = $('.sX');
  let drag = false;
  const move = ev => { const r = stage.getBoundingClientRect(); S.split = Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)); drawSwipe(); };
  dv.addEventListener('pointerdown', ev => { drag = true; dv.setPointerCapture(ev.pointerId); ev.preventDefault(); });
  dv.addEventListener('pointermove', ev => { if (drag) move(ev); });
  dv.addEventListener('pointerup', () => drag = false);
  dv.addEventListener('keydown', ev => {
    if (ev.key === 'ArrowUp' || ev.key === 'ArrowDown') { S.split = Math.min(1, Math.max(0, S.split + (ev.key === 'ArrowUp' ? 0.05 : -0.05))); drawSwipe(); ev.preventDefault(); }
  });
})();

/* ---------- legends, key, scores ---------- */

// coldest on the left, warmest on the right
function drawKeyBar() {
  const m = S.m, c = $('#keyBar'), ctx = c.getContext('2d'), img = ctx.createImageData(c.width, 1), px = new Uint32Array(img.data.buffer);
  for (let x = 0; x < c.width; x++) px[x] = pack(colourAt(m.bt_min + (x + 0.5) / c.width * (m.bt_max - m.bt_min), S.scale));
  ctx.putImageData(img, 0, 0);
  const lo = m.bt_min - K0, hi = m.bt_max - K0, box = $('#keyTicks');
  box.replaceChildren();
  for (let t = Math.ceil(lo / 20) * 20; t <= hi; t += 20)
    box.append(el('span', { textContent: minus(String(t)), style: `left:${(t - lo) / (hi - lo) * 100}%` }));
  $('.key h2').textContent = 'Temperature (°C)';
}
function drawDiffBar() {
  const c = $('#diffBar'), ctx = c.getContext('2d'), img = ctx.createImageData(c.width, 1), px = new Uint32Array(img.data.buffer);
  for (let x = 0; x < c.width; x++) px[x] = pack(diffColour((x + 0.5) / c.width * 40 - 20));
  ctx.putImageData(img, 0, 0);
}
function updateLegends(mask) {
  const m = S.m;
  const ovOn = S.overlay && overlayOk() && S.mode !== 'diff';
  $('#ovKey').hidden = !ovOn;
  $('#sw1').style.background = `rgb(${OVERLAY1})`; $('#sw2').style.background = `rgb(${OVERLAY2})`;
  $('#ovNote').textContent = m.kinds[S.i] === 'observed' ? 'This is a real frame, so there is nothing to highlight.' : 'Shown on both images.';
  $('#diffKey').hidden = S.mode !== 'diff';
  if (S.mode === 'diff') {
    $('#diffTitle').textContent = `Difference: ${m.tracks[S.b].label} minus ${m.tracks[S.a].label}`;
  }
}
function updateScores() {
  const m = S.m, i = S.i, box = $('#scoreBody');
  const rows = trackKeys(m).filter(k => m.tracks[k].scores && m.tracks[k].scores[i]);
  box.replaceChildren();
  if (!rows.length) {
    const real = m.kinds[i] === 'observed' && m.tracks.truth;
    box.append(el('p', { className: 'muted', textContent: real ? 'This is a real frame, so there is nothing to score.' : 'No real frame to compare' }));
    return;
  }
  const cols = [['rmse', 'RMSE', 'K', false, 2], ['ssim', 'SSIM', '', true, 3], ['motion_err', 'Cloud position error', 'km', false, 2]];
  const best = cols.map(([k, , , hi]) => { const v = rows.map(r => m.tracks[r].scores[i][k]).filter(x => x != null); return v.length ? (hi ? Math.max(...v) : Math.min(...v)) : null; });
  const head = el('tr', {}, el('th', { textContent: 'Method' }));
  cols.forEach(([, l, u]) => head.append(el('th', { textContent: u ? `${l} (${u})` : l })));
  const table = el('table', {}, el('thead', {}, head));
  const body = el('tbody');
  rows.forEach(r => {
    const tr = el('tr', { className: r === S.b ? 'sel' : '' }, el('td', { textContent: m.tracks[r].label }));
    cols.forEach(([k, , , , d], ci) => {
      const v = m.tracks[r].scores[i][k];
      tr.append(el('td', { textContent: fmt(v, d), className: v != null && v === best[ci] ? 'best' : '' }));
    });
    body.append(tr);
  });
  table.append(body); box.append(table);
}

/* ---------- storm chart (right viewer's method) ---------- */

const stats = { key: null, data: null };
let stormOpen = (() => {
  try { const v = localStorage.getItem('aviral.storm'); if (v) return v === 'open'; } catch (e) { /* no storage */ }
  return window.innerHeight >= 900;           // on small screens it starts folded so the scores stay in view
})();
const SVGNS = 'http://www.w3.org/2000/svg';
const svgEl = (tag, attrs = {}) => { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };

function niceTicks(lo, hi, n = 3) {
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(f => f * mag).find(x => x >= raw) || 10 * mag;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(Math.round(t * 1e6) / 1e6);
  return out.length >= 2 ? out : [lo, hi];
}
function drawChart(svg, values, label, digits) {
  const m = S.m, n = m.times.length, W = Math.max(200, svg.clientWidth || 300), H = 104;
  const L = 52, R = 8, T = 6, B = 18, w = W - L - R, h = H - T - B;
  svg.replaceChildren(); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const ok = values.filter(v => v != null);
  if (!ok.length) return;
  const ticks = niceTicks(Math.min(...ok), Math.max(...ok)), lo = Math.min(ticks[0], ...ok), hi = Math.max(ticks[ticks.length - 1], ...ok);
  const X = i => L + (n > 1 ? i / (n - 1) : 0.5) * w, Y = v => T + (1 - (v - lo) / (hi - lo || 1)) * h;
  ticks.forEach(t => {
    svg.append(svgEl('line', { class: 'grid', x1: L, x2: W - R, y1: Y(t), y2: Y(t) }));
    const tx = svgEl('text', { class: 'tick-label', x: L - 6, y: Y(t) + 4, 'text-anchor': 'end' });
    tx.textContent = minus(Number(t).toLocaleString('en-US', { maximumFractionDigits: digits }));
    svg.append(tx);
  });
  [0, n - 1].forEach((i, k) => {
    const tx = svgEl('text', { class: 'tick-label', x: X(i), y: H - 3, 'text-anchor': k ? 'end' : 'start' });
    tx.textContent = utc(m.times[i]).t; svg.append(tx);
  });
  let d = '';
  values.forEach((v, i) => { d += v == null ? '' : `${d && values[i - 1] != null ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`; });
  svg.append(svgEl('path', { class: 'line', d }));
  svg.append(svgEl('line', { class: 'now', x1: X(S.i), x2: X(S.i), y1: T, y2: T + h }));
  values.forEach((v, i) => {
    if (v == null) return;
    const real = m.kinds[i] === 'observed', c = svgEl('circle', { class: `pt ${real ? 'real' : 'gen'}`, cx: X(i), cy: Y(v), r: 3.5 });
    const t = svgEl('title'); t.textContent = `${utc(m.times[i]).t}, ${real ? 'real' : 'generated'} frame: ${minus(Number(v).toLocaleString('en-US'))} ${label}`;
    c.append(t); svg.append(c);
  });
  const v = values[S.i];
  if (v != null) svg.append(svgEl('circle', { class: 'now-dot', cx: X(S.i), cy: Y(v), r: 6.5 }));
  svg._x = i => X(i);
}
function updateChart() {
  const box = $('#storm');
  box.classList.toggle('closed', !stormOpen);
  $('#viewerBody').classList.toggle('chart-open', stormOpen);
  $('#stormToggle').textContent = stormOpen ? 'Hide' : 'Show';
  $('#stormToggle').setAttribute('aria-expanded', String(stormOpen));
  if (!S.m) return;
  $('#stormFor').textContent = `for ${S.m.tracks[S.b].label}`;
  const note = $('#stormNote');
  if (!stormOpen) return;
  if (!stats.data || stats.key !== `${S.id}|${S.b}`) {
    note.hidden = false; note.textContent = stats.error || 'Loading storm numbers…';
    ensureStats(); return;
  }
  note.hidden = true;
  drawChart($('#chartCold'), stats.data.coldest_c, '°C', 0);
  drawChart($('#chartArea'), stats.data.area_km2, 'km²', 0);
}
async function ensureStats() {
  const key = `${S.id}|${S.b}`;
  if (!S.m || stats.key === key || stats.loading === key) return;
  stats.loading = key; stats.error = null;
  try {
    const d = await api(`/api/sequences/${encodeURIComponent(S.id)}/stats?track=${encodeURIComponent(S.b)}`);
    if (`${S.id}|${S.b}` !== key) return;
    stats.key = key; stats.data = d;
  } catch (e) { stats.error = `Could not compute storm numbers: ${e.message}`; }
  stats.loading = null;
  updateChart();
}
['#chartCold', '#chartArea'].forEach(id => $(id).addEventListener('click', ev => {
  const svg = ev.currentTarget;
  if (!S.m || !svg._x) return;
  const r = svg.getBoundingClientRect(), W = svg.viewBox.baseVal.width, x = (ev.clientX - r.left) * W / r.width;
  let best = 0;
  S.m.times.forEach((_, i) => { if (Math.abs(svg._x(i) - x) < Math.abs(svg._x(best) - x)) best = i; });
  setPlaying(false); setFrame(best);
}));
$('#stormToggle').onclick = () => {
  stormOpen = !stormOpen;
  try { localStorage.setItem('aviral.storm', stormOpen ? 'open' : 'closed'); } catch (e) { /* ignore */ }
  updateChart();
};
window.addEventListener('resize', () => { if (S.m && stormOpen) updateChart(); });

/* ---------- timeline ---------- */

function buildTimeline() {
  const m = S.m, n = m.times.length, ticks = $('#ticks');
  ticks.replaceChildren();
  m.times.forEach((t, i) => {
    const kind = m.kinds[i];
    ticks.append(el('span', { className: `tick ${kind === 'observed' ? 'real' : 'gen'}`, title: `${utc(t).t}, ${kind === 'observed' ? 'real' : 'generated'}`,
      style: `--p:${n > 1 ? i / (n - 1) : 0}` }));
  });
  $('#tStart').textContent = `${utc(m.times[0]).t}`; $('#tEnd').textContent = `${utc(m.times[n - 1]).t}`;
  $('#scrub').setAttribute('aria-valuemin', 1); $('#scrub').setAttribute('aria-valuemax', n);
}
function updateClock() {
  const m = S.m, n = m.times.length, u = utc(m.times[S.i]);
  $('#clockTime').textContent = u.t; $('#clockDate').textContent = u.d;
  $('#clockFrame').textContent = `Frame ${S.i + 1} of ${n}`;
  $('#playhead').style.setProperty('--p', n > 1 ? S.i / (n - 1) : 0);
  $('#scrub').setAttribute('aria-valuenow', S.i + 1);
  $('#scrub').setAttribute('aria-valuetext', `${u.t}, ${m.kinds[S.i] === 'observed' ? 'real' : 'generated'} frame`);
}
function setFrame(i) {
  const n = S.m.times.length;
  S.i = Math.min(n - 1, Math.max(0, i));
  updateClock(); updateChart(); render();
}
(() => {
  const sc = $('#scrub');
  let drag = false;
  const at = ev => {
    if (!S.m) return;
    const r = sc.getBoundingClientRect(), n = S.m.times.length;
    setFrame(Math.round(Math.min(1, Math.max(0, (ev.clientX - r.left - 10) / (r.width - 20))) * (n - 1)));
  };
  sc.addEventListener('pointerdown', ev => { drag = true; sc.setPointerCapture(ev.pointerId); at(ev); });
  sc.addEventListener('pointermove', ev => { if (drag) at(ev); });
  sc.addEventListener('pointerup', () => drag = false);
  sc.addEventListener('keydown', ev => {
    if (ev.key === 'Home') setFrame(0); else if (ev.key === 'End') setFrame(S.m.times.length - 1); else return;
    ev.preventDefault();
  });
})();

/* playback */
let lastTs = 0, acc = 0;
function loop(ts) {
  if (!S.playing) return;
  acc += ts - lastTs; lastTs = ts;
  const period = 1000 / (FPS * S.speed);
  if (acc >= period) {
    const next = (S.i + 1) % S.m.times.length;
    if (frameReady(next)) { acc = 0; setFrame(next); } else { acc = period; urlsFor(next).forEach(u => loadVals(u).catch(() => {})); }
  }
  requestAnimationFrame(loop);
}
function setPlaying(on) {
  if (!S.m) on = false;
  S.playing = on;
  $('#play').textContent = on ? 'Pause' : 'Play';
  if (on) { lastTs = performance.now(); acc = 0; requestAnimationFrame(loop); }
}
$('#play').onclick = () => setPlaying(!S.playing);
$('#prev').onclick = () => { setPlaying(false); setFrame(S.i - 1); };
$('#next').onclick = () => { setPlaying(false); setFrame(S.i + 1); };
$('#speed').onchange = e => S.speed = Number(e.target.value);

document.addEventListener('keydown', ev => {
  if (currentTab() !== 'viewer' || !S.m || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const tag = ev.target.tagName;
  if (tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA') return;
  if (ev.key === ' ' && tag !== 'BUTTON' && tag !== 'A') { ev.preventDefault(); setPlaying(!S.playing); }
  else if (ev.key === 'ArrowLeft' && ev.target.id !== 'divider') { ev.preventDefault(); setPlaying(false); setFrame(S.i - 1); }
  else if (ev.key === 'ArrowRight' && ev.target.id !== 'divider') { ev.preventDefault(); setPlaying(false); setFrame(S.i + 1); }
});

/* ---------- viewer controls ---------- */

function fillPicker(sel, m, value) {
  sel.replaceChildren(...trackKeys(m).map(k => el('option', { value: k, textContent: m.tracks[k].label })));
  sel.value = value;
}
function setSeg(seg, attr, value) { $$('button', seg).forEach(b => b.setAttribute('aria-checked', String(b.dataset[attr] === value))); }

function applyMode() {
  const v = $('#viewers');
  v.classList.toggle('side', S.mode === 'side');
  v.classList.toggle('single', S.mode !== 'side');
  v.classList.toggle('swipe', S.mode === 'swipe');
  v.classList.toggle('diff', S.mode === 'diff');
  setSeg($('#modeSeg'), 'mode', S.mode);
  const ch = chanActive();
  $('#modeSeg [data-mode=diff]').disabled = ch;
  $('#modeSeg [data-mode=diff]').title = ch ? 'Difference needs thermal infrared on the left' : '';
  $('#pickA').disabled = ch;
  const noOv = S.mode === 'diff' || !overlayOk() || ch;
  $('#overlayToggle').disabled = noOv; $('#overlayWrap').classList.toggle('off', noOv);
  $('#overlayWrap').title = !overlayOk() ? 'Needs real frames, Aviral and classical optical flow in this sequence'
    : ch ? 'The overlay works with thermal infrared on the left'
    : S.mode === 'diff' ? 'Switch to side by side or swipe to use the overlay' : 'Highlights where Aviral and classical optical flow differ from the real frame by more than 5 K';
  $('#viewers').style.setProperty('--ar', S.m ? `${S.m.width} / ${S.m.height}` : '5 / 3');
  $('#viewers').style.setProperty('--arn', S.m ? S.m.width / S.m.height : 1.667);
  if (S.m) render();
}
$('#modeSeg').onclick = e => { const b = e.target.closest('button'); if (b) { S.mode = b.dataset.mode; applyMode(); } };
$('#scaleSeg').onclick = e => {
  const b = e.target.closest('button'); if (!b) return;
  S.scale = b.dataset.scale; setSeg($('#scaleSeg'), 'scale', S.scale);
  if (S.m) { drawKeyBar(); render(); }
};
$('#overlayToggle').onchange = e => {
  S.overlay = e.target.checked;
  if (S.overlay) ['truth', 'aviral', 'farneback'].forEach(prefetch);
  render(); showLoading();
};
$('#pickA').onchange = e => { S.a = e.target.value; prefetch(S.a); render(); };
$('#pickB').onchange = e => { S.b = e.target.value; prefetch(S.b); updateChart(); render(); };

/* ---------- sequences ---------- */

async function refreshSequences() {
  let list;
  try { list = await api('/api/sequences'); } catch (e) { return; }
  const same = list.length === S.seqs.length && list.every((s, i) => s.id === S.seqs[i].id && s.title === S.seqs[i].title);
  S.seqs = list;
  if (same) return;
  const pick = $('#seqPicker');
  pick.replaceChildren(...list.map(s => el('option', { value: s.id, textContent: s.title + (s.synthetic ? ' (synthetic)' : '') })));
  $('#empty').hidden = list.length > 0;
  $('#viewerBody').hidden = list.length === 0;
  if (!list.length) { S.m = null; S.id = null; setPlaying(false); showBanner(); return; }
  if (window.exploreListChanged) exploreListChanged();
  if (!list.some(s => s.id === S.id)) { if (currentTab() === 'viewer') await loadSequence(list[0].id); else S.m = null; } else pick.value = S.id;
}

async function loadSequence(id) {
  const m = await api(`/api/sequences/${encodeURIComponent(id)}`);
  setPlaying(false);
  frameCache.clear(); loaded.clear();
  S.id = id; S.m = m; S.i = 0; S.hover = null; S.tms = m.times.map(t => Date.parse(t));
  fillChannels();
  $('#seqPicker').value = id;
  const keys = trackKeys(m);
  if (!(S.a && m.tracks[S.a])) S.a = m.tracks.truth ? 'truth' : 'inputs';
  if (!(S.b && m.tracks[S.b])) S.b = m.tracks.aviral ? 'aviral' : (keys.find(k => GENERATED.has(k)) || keys[0]);
  fillPicker($('#pickA'), m, S.a); fillPicker($('#pickB'), m, S.b);
  for (const c of [cvA, cvB, cvX, offA, offB]) { c.width = m.width; c.height = m.height; }
  S.overlay = S.overlay && overlayOk(); $('#overlayToggle').checked = S.overlay;
  $('#subtitle').textContent = [m.satellite, `${m.input_step_min} to ${m.output_step_min} min`, `${m.pixel_km} km pixels`,
    m.task === 'forecast' ? 'forecast' : null].filter(Boolean).join(' · ');
  stats.key = stats.data = null; geo = null;
  $('#mapWrap').hidden = !m.has_geo;
  if (m.has_geo) api(`/api/sequences/${encodeURIComponent(id)}/geo`).then(g => { if (S.id === id) { geo = buildGeo(g); drawMaps(); } }).catch(console.error);
  showBanner(); applyMode(); buildTimeline(); drawKeyBar(); drawDiffBar(); updateClock(); updateChart();
  if (currentTab() === 'viewer') history.replaceState(null, '', `#viewer/${id}`);
  prefetchLeft(); prefetch(S.b);
  render();
}
$('#seqPicker').onchange = e => loadSequence(e.target.value).catch(console.error);

function showBanner(summarySynthetic) {
  $('#banner').hidden = !((currentTab() === 'viewer' && S.m && S.m.synthetic) || (currentTab() === 'results' && summarySynthetic));
}

/* ---------- tabs ---------- */

function currentTab() { return (location.hash.slice(1).split('/')[0]) || 'viewer'; }
async function route() {
  const [tab, id] = location.hash.slice(1).split('/');
  const t = ['viewer', 'explore', 'results', 'run'].includes(tab) ? tab : 'viewer';
  $$('.tab').forEach(s => s.hidden = s.id !== `tab-${t}`);
  $$('.tabs a').forEach(a => a.dataset.tab === t ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  $('#seqWrap').hidden = t !== 'viewer';
  if (t !== 'viewer') setPlaying(false);
  if (t !== 'explore' && window.exploreLeave) exploreLeave();
  showBanner(resultsSynthetic);
  if (t === 'explore') { await refreshSequences(); exploreShow(); }
  if (t === 'viewer') {
    await refreshSequences();
    if (!S.m && S.seqs.length) await loadSequence(S.seqs[0].id).catch(console.error);
    if (id && id !== S.id && S.seqs.some(s => s.id === id)) await loadSequence(id).catch(console.error);
    else if (S.m) render();
  }
  if (t === 'results') showResults();
}
window.addEventListener('hashchange', route);
window.addEventListener('focus', refreshSequences);
setInterval(() => { if (!document.hidden) refreshSequences(); }, 8000);
window.addEventListener('resize', () => { if (S.m && S.mode === 'swipe') drawSwipe(); });

/* ---------- results ---------- */

function verdictFor(exp, names) {
  const mine = exp.methods.aviral && exp.methods.aviral.rmse;
  const others = Object.entries(exp.methods).filter(([k, v]) => k !== 'aviral' && v.rmse != null);
  if (mine == null || !others.length) return '';
  const [nk, nv] = others.reduce((a, b) => (b[1].rmse < a[1].rmse ? b : a));
  const lower = (1 - mine / nv.rmse) * 100;
  const w = exp.wins ? Math.min(...Object.values(exp.wins)) : null;     // share of frames Aviral beat every method
  const tail = w == null ? '' : w >= 1 ? ' It had the lowest error on every one of those frames.'
    : ` It had the lowest error on ${Math.round(w * 100)}% of those frames.`;
  return `On ${exp.frames} hidden real frames from ${exp.windows} test period${exp.windows === 1 ? '' : 's'}, Aviral's RMSE is ${mine.toFixed(2)} K, `
    + `${lower.toFixed(1)}% lower than the next best method (${names[nk] || nk}, ${nv.rmse.toFixed(2)} K).${tail}`;
}

let summary = null, resultsSynthetic = false, expKey = null;
async function showResults() {
  const box = $('#resultsBody');
  if (!summary) {
    try { summary = await api('/api/summary'); }
    catch (e) { box.replaceChildren(el('p', { className: 'muted', textContent: 'No accuracy report yet. Create one with: python -m aviral.evaluate' })); return; }
  }
  resultsSynthetic = !!summary.synthetic; showBanner(resultsSynthetic);
  const keys = Object.keys(summary.experiments);
  if (!expKey || !summary.experiments[expKey]) expKey = keys[0];
  const exp = summary.experiments[expKey], names = summary.labels;
  const cols = Object.keys(summary.metrics);
  box.replaceChildren();
  const verdict = verdictFor(exp, names);
  if (verdict) box.append(el('p', { className: 'verdict', textContent: verdict }));

  const row = el('div', { className: 'results-row' });
  if (keys.length > 1) {
    const seg = el('div', { className: 'seg', role: 'radiogroup', ariaLabel: 'Experiment' });
    keys.forEach(k => {
      const b = el('button', { role: 'radio', textContent: summary.experiments[k].label });
      b.setAttribute('aria-checked', String(k === expKey));
      b.onclick = () => { expKey = k; showResults(); };
      seg.append(b);
    });
    row.append(seg);
  }
  row.append(el('span', { className: 'muted', textContent: `${exp.frames} real frames from ${exp.windows} test periods` }));
  box.append(row);

  const best = {};
  cols.forEach(c => {
    const hi = summary.metrics[c].higher_is_better;
    if (hi == null) return;
    const v = Object.values(exp.methods).map(mm => mm[c]).filter(x => x != null && !Number.isNaN(x));
    if (v.length) best[c] = hi ? Math.max(...v) : Math.min(...v);
  });
  const head = el('tr', {}, el('th', { textContent: 'Method' }));
  cols.forEach(c => {
    const d = summary.metrics[c];
    head.append(el('th', {}, d.label + (d.unit ? ` (${d.unit})` : ''),
      el('small', { textContent: c === 'sharpness' ? '1 = as sharp as real' : d.higher_is_better == null ? '' : d.higher_is_better ? 'higher is better' : 'lower is better' })));
  });
  const tbody = el('tbody');
  Object.entries(exp.methods).forEach(([k, vals]) => {
    const tr = el('tr', { className: k === 'aviral' ? 'ours' : '' }, el('td', { textContent: names[k] || k }));
    cols.forEach(c => {
      const v = vals[c], digits = ['rmse', 'mse', 'psnr', 'motion_err'].includes(c) ? 2 : 3;
      tr.append(el('td', { textContent: fmt(v, digits), className: v != null && v === best[c] ? 'best' : '' }));
    });
    tbody.append(tr);
  });
  box.append(el('div', { className: 'table-wrap' }, el('table', {}, el('thead', {}, head), tbody)));
  box.append(el('p', { className: 'muted', textContent: 'The best value in each column is in bold. Every score compares a generated frame with the real satellite frame at the same time.' }));
  if (exp.wins) {
    const w = Object.entries(exp.wins).map(([k, v]) => `${names[k] || k}: ${Math.round(v * 100)}%`).join(', ');
    box.append(el('p', { className: 'muted', textContent: `Share of frames where Aviral had the lower error. ${w}.` }));
  }
  box.append(el('p', {}, el('a', { href: '/report/report.html', target: '_blank', rel: 'noopener', textContent: 'Open the full report' })));
}

/* ---------- run ---------- */

const run = { files: [], step: '15', busy: false, seq: null, nc: null };
function renderFiles() {
  const list = $('#fileList');
  list.replaceChildren(...run.files.map(f => el('li', {}, el('span', { textContent: f.name }),
    el('span', { className: 'muted', textContent: `${(f.size / 1048576).toFixed(1)} MB` }))));
  $('#startRun').disabled = run.busy || run.files.length < 2;
  $('#dropText').textContent = run.files.length ? `${run.files.length} files selected. Choose others to replace them.` : 'Choose files, or drop them here';
}
function addFiles(files) {
  const all = [...files], ok = all.filter(f => /\.(nc|h5)$/i.test(f.name));
  run.files = ok; renderFiles();
  if (ok.length < all.length) setRunMsg(`Skipped ${all.length - ok.length} file(s): only .nc and .h5 are accepted.`, true);
  else $('#runStatus').hidden = true;
}
function setRunMsg(text, error = false, progress = null) {
  $('#runStatus').hidden = false;
  const p = $('#runMsg'); p.textContent = text; p.className = error ? 'error' : '';
  if (progress != null) $('#runBar').style.width = `${Math.round(progress * 100)}%`;
  $('#runActions').hidden = true;
}
$('#fileInput').onchange = e => addFiles(e.target.files);
const drop = $('#drop');
['dragenter', 'dragover'].forEach(n => drop.addEventListener(n, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(n => drop.addEventListener(n, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => addFiles(e.dataTransfer.files));
$('#stepSeg').onclick = e => { const b = e.target.closest('button'); if (b) { run.step = b.dataset.step; setSeg($('#stepSeg'), 'step', run.step); } };

$('#startRun').onclick = () => {
  const fd = new FormData();
  run.files.forEach(f => fd.append('files', f, f.name));
  fd.append('step', run.step);
  run.busy = true; renderFiles(); setRunMsg('Uploading 0%', false, 0);
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/runs');
  xhr.upload.onprogress = e => { if (e.lengthComputable) setRunMsg(`Uploading ${Math.round(e.loaded / e.total * 100)}%`, false, 0); };
  xhr.onerror = () => { run.busy = false; renderFiles(); setRunMsg('The upload failed. Is the server still running?', true); };
  xhr.onload = () => {
    let body = {}; try { body = JSON.parse(xhr.responseText); } catch (e) { /* not JSON */ }
    if (xhr.status !== 200) { run.busy = false; renderFiles(); setRunMsg(body.detail || 'The upload was rejected.', true); return; }
    pollRun(body.id);
  };
  xhr.send(fd);
};
async function pollRun(id) {
  let job;
  try { job = await api(`/api/runs/${id}`); }
  catch (e) { run.busy = false; renderFiles(); setRunMsg(`Lost track of the run: ${e.message}`, true); return; }
  if (job.state === 'error') { run.busy = false; renderFiles(); setRunMsg(job.message, true, 0); return; }
  if (job.state === 'done') {
    run.busy = false; renderFiles();
    setRunMsg(`Done. ${job.generated} generated frames.`, false, 1);
    run.seq = job.sequence; run.nc = job.nc;
    $('#runActions').hidden = false;
    const dl = $('#downloadNc'); dl.hidden = !job.nc;
    if (job.nc) dl.href = `/api/sequences/${encodeURIComponent(job.sequence)}/files/${job.nc}`;
    return;
  }
  setRunMsg(job.state === 'running' ? `${job.message}… ${Math.round(job.progress * 100)}%` : `${job.message}…`, false, job.progress);
  setTimeout(() => pollRun(id), 900);
}
$('#openResult').onclick = async () => {
  S.seqs = [];                                  // force the picker to be rebuilt
  location.hash = `#viewer/${run.seq}`;
};

/* ---------- download time-lapse ---------- */

async function download(format) {
  if (!S.m) return;
  const btn = format === 'mp4' ? $('#dlMp4') : $('#dlGif'), label = btn.dataset.label || btn.textContent;
  btn.dataset.label = label;
  $$('.dl').forEach(b => b.disabled = true); btn.textContent = 'Making the video…'; let done = 'Saved';
  try {
    const r = await fetch(`/api/sequences/${encodeURIComponent(S.id)}/timelapse?track=${encodeURIComponent(S.b)}&format=${format}`);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    const url = URL.createObjectURL(await r.blob());
    const a = el('a', { href: url, download: `${S.id}_${S.b}.${format}` });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch (e) { done = 'Could not save'; btn.title = e.message; console.error(e); }
  btn.textContent = done; $$('.dl').forEach(b => b.disabled = false);
  setTimeout(() => { btn.textContent = label; }, 2500);
}
$('#dlGif').onclick = () => download('gif');
$('#dlMp4').onclick = () => download('mp4');
api('/api/capabilities').then(c => { $('#dlMp4').hidden = !c.mp4; }).catch(() => {});

/* ---------- start ---------- */
renderFiles();
route();
