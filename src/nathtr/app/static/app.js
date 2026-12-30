// The page behind `python -m nathtr.app`. A line moves through three states: new, reading, read (or failed).
{
const $ = id => document.getElementById(id);
const still = matchMedia('(prefers-reduced-motion:reduce)');
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const DOUBT = 0.8; // letters below this probability are marked
const SAMPLES = [['ferry', 'the last ferry'], ['letter', 'a letter in a book'], ['garden', 'plants and a gate'], ['notes', 'trial results']];
const PALETTES = [['forest', 'Forest'], ['graphite', 'Graphite'], ['copper', 'Copper'], ['ocean', 'Ocean'], ['plum', 'Plum'], ['daylight', 'Daylight']];

const server = {
  info: async () => (await fetch('api/info')).json(),
  read: async line => {
    let answer;
    try { const blob = line.blob || await (await fetch(line.src)).blob(); answer = await fetch('api/read', { method: 'POST', body: blob }); }
    catch { throw Error('The app is not running. Start it again, then retry.'); }
    if (!answer.ok) throw Error((await answer.json().catch(() => ({}))).detail || 'This line could not be read. Try again.');
    return answer.json();
  },
};
const api = window.NATHTR_API || server;

let lines = SAMPLES.map(([id, name]) => ({ id, name, src: `samples/${id}.webp` }));
let line = null, mode = 'line', sel = 0, frame = 0, strokes = [], stroke = null, box = null;

/* ---------- colours ---------- */
const root = document.documentElement;
$('palettes').innerHTML = PALETTES.map(([id, name]) =>
  `<button role="radio" data-id="${id}"><span class="chip" data-palette="${id}"><i></i><i></i><i></i></span>${name}</button>`).join('');
const swatches = [...$('palettes').children];
function paint(id) {
  if (!PALETTES.some(p => p[0] === id)) id = 'forest';
  root.dataset.palette = id;
  try { localStorage.setItem('nathtr-palette', id); } catch { /* private window: the choice lasts until reload */ }
  for (const b of swatches) { b.setAttribute('aria-checked', b.dataset.id === id); b.tabIndex = b.dataset.id === id ? 0 : -1; }
  draw();
}
function menu(open, back) {
  $('palettes').hidden = !open;
  $('colour').setAttribute('aria-expanded', open);
  if (open) swatches.find(b => b.tabIndex === 0).focus();
  else if (back) $('colour').focus();
}
$('colour').onclick = () => menu($('palettes').hidden);
$('palettes').onclick = e => { const b = e.target.closest('button'); if (b) { paint(b.dataset.id); b.focus(); } };
$('palettes').onkeydown = e => {
  const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
  if (step) {
    e.preventDefault(); e.stopPropagation();
    const b = swatches[(swatches.indexOf(document.activeElement) + step + swatches.length) % swatches.length];
    paint(b.dataset.id); b.focus();
  } else if (e.key === 'Escape' || e.key === 'Enter') { e.preventDefault(); menu(false, true); }
  else if (e.key === 'Tab') menu(false);
};
addEventListener('pointerdown', e => { if (!e.target.closest('.colours')) menu(false); });

/* ---------- lines ---------- */
function size(src) {
  return new Promise((ok, no) => {
    const im = new Image();
    im.onload = () => ok(im);
    im.onerror = () => no(Error('This file could not be opened as an image. Try a JPG or PNG.'));
    im.src = src;
  });
}
function say(text) { $('text').className = 'msg'; $('text').textContent = text; }

async function open(l) {
  cancelAnimationFrame(frame);
  line = l; mode = 'line';
  if (!l.im) {
    try { l.im = await size(l.src); } catch (e) { if (line === l) { say(e.message); layout(); } return; }
    if (line !== l) return;
  }
  $('img').src = l.src; $('img').alt = l.name ? `Handwriting: ${l.name}` : 'Your line';
  if (l.reading) { show(); return; }
  if (l.busy) { say('Reading'); layout(); return; }
  l.busy = true; say('Reading'); layout();
  try {
    l.reading = await api.read(l);
  } catch (e) { l.error = e.message; }
  l.busy = false;
  if (line !== l || mode !== 'line') return;
  if (l.reading) show(); else { say(l.error); layout(); }
}
function add(blob, name) {
  const l = { id: `own-${Date.now()}-${lines.length}`, name, blob, src: URL.createObjectURL(blob), own: true };
  lines.unshift(l);
  for (const old of lines.splice(16)) if (old.own) URL.revokeObjectURL(old.src);
  $('strip').scrollTo({ left: 0 });
  open(l);
}
function layout() {
  const read = mode === 'line' && !!line?.reading, pen = mode === 'pen', cut = mode === 'crop';
  const letters = read && line.reading.chars.length > 0;
  $('track').hidden = $('box').hidden = $('letter').hidden = !letters;
  $('details').hidden = $('acts').hidden = !letters;
  $('pen').hidden = $('penbar').hidden = !pen;
  $('img').hidden = pen;
  $('cropbar').hidden = $('crop').hidden = !cut;
  $('axis').classList.toggle('lined', letters); $('axis').classList.toggle('fit', cut);
  $('slab').classList.toggle('cut', cut); $('slab').classList.toggle('busy', mode === 'line' && !!line?.busy);
  const im = cut ? box?.im : line?.im;
  $('slab').style.setProperty('--r', pen ? 5.4 : im ? im.naturalWidth / im.naturalHeight : 6.6);
  $('strip').innerHTML = lines.map((l, i) => `<button data-i="${i}" aria-pressed="${mode === 'line' && l === line}" aria-label="${esc(l.reading?.text || l.name || 'Your line')}"><img src="${l.src}" alt=""></button>`).join('');
  $('undo').disabled = $('clear').disabled = $('readpen').disabled = !strokes.length;
  draw();
}
$('strip').onclick = e => { const b = e.target.closest('button'); if (b) { const l = lines[+b.dataset.i]; l.error = null; open(l); document.querySelector('#strip [aria-pressed=true]')?.focus({ preventScroll: true }); } };

/* ---------- one reading ---------- */
const low = c => c.p < DOUBT;
function span(i) { // the stretch of paper shown for a letter: halfway to its neighbours, within reason
  const C = line.reading.chars, x = C[i].x, most = 0.6 * line.im.naturalHeight / line.im.naturalWidth;
  const a = i ? (C[i - 1].x + x) / 2 : 0, b = i < C.length - 1 ? (x + C[i + 1].x) / 2 : 1;
  return [Math.max(a, x - most / 2), Math.min(b, x + most / 2)];
}
function compare(a, b) { // which words of a are missing from b, by longest common subsequence
  const A = a.split(' '), B = b.split(' '), T = Array.from({ length: A.length + 1 }, () => Array(B.length + 1).fill(0));
  for (let i = A.length - 1; i >= 0; i--) for (let j = B.length - 1; j >= 0; j--) T[i][j] = A[i] === B[j] ? T[i + 1][j + 1] + 1 : Math.max(T[i + 1][j], T[i][j + 1]);
  const odd = [];
  for (let i = 0, j = 0; i < A.length;) if (j < B.length && A[i] === B[j]) { i++; j++; } else if (j < B.length && T[i][j + 1] >= T[i + 1][j]) j++; else odd.push(i++);
  return odd;
}
function pieces(list, odd) { // keep the pieces apart for slow motion, and underline whole words that differ
  let word = 0, html = '';
  for (const [text] of list) html += `<span class="in">${text.split(/(\s+)/).map(s => { if (/^\s+$/.test(s)) { word++; return ' '; } return s && odd.includes(word) ? `<mark>${esc(s)}</mark>` : esc(s); }).join('')}</span>`;
  return html;
}
function show() {
  const r = line.reading, C = r.chars, t = r.trocr;
  if (!C.length) { say('No letters found. Crop close to one line of dark writing on light paper.'); layout(); return; }
  $('text').className = r.text.length > 60 ? 'long' : '';
  let n = 0;
  $('text').innerHTML = r.text.split(' ').map(w => { const s = [...w].map(c => { const h = `<span class="ch${low(C[n]) ? ' low' : ''}" data-n="${n}">${esc(c)}</span>`; n++; return h; }).join(''); n++; return `<span class="word">${s}</span>`; }).join(' ');
  $('letters').innerHTML = C.map((c, i) => c.c === ' ' ? '' : `<span class="${low(c) ? 'low' : ''}" data-n="${i}" style="left:${c.x * 100}%">${esc(c.c)}</span>`).join('');
  $('m1').hidden = !t;
  $('vs').textContent = t ? 'Compared with TrOCR' : 'Reading time';
  $('p0').innerHTML = pieces([[r.text]], t ? compare(r.text, t.text) : []);
  $('p1').innerHTML = t ? pieces(t.pieces, compare(t.text, r.text)) : '';
  $('fine').textContent = (t ? 'NAT-HTR finds every letter in one pass. TrOCR writes the text one piece after another. ' : 'Every letter is found in one pass. ') + where;
  layout(); settle();
  const worst = C.reduce((m, c, i) => c.c !== ' ' && (m < 0 || c.p < C[m].p) ? i : m, -1);
  pick(worst, true);
  const s = $('scroll'); s.scrollLeft = C[sel].x * $('slab').clientWidth - s.clientWidth / 2;
}
function pick(n, quiet) {
  const C = line.reading.chars, c = C[n];
  sel = n;
  document.querySelectorAll('[data-n]').forEach(e => e.classList.toggle('on', +e.dataset.n === n));
  const [a, b] = span(n);
  $('box').style.left = `${a * 100}%`; $('box').style.width = `${(b - a) * 100}%`; $('box').className = low(c) ? 'low' : '';
  const letters = C.filter(k => k.c !== ' '), worst = letters.every(k => k.p >= c.p);
  $('which').textContent = worst ? 'Least certain letter' : `Letter ${letters.indexOf(c) + 1} of ${letters.length}`;
  const W = line.im.naturalWidth, H = line.im.naturalHeight, k = 104 / H * 1.5;
  $('zoom').style.backgroundImage = `url("${line.src}")`; $('zoom').style.backgroundSize = `${W * k}px ${H * k}px`;
  $('zoom').style.backgroundPosition = `${52 - c.x * W * k}px 50%`;
  $('cand').className = `cand${low(c) ? ' low' : ''}`;
  $('cand').innerHTML = [[c.c, c.p], ...c.others].map(([t, p]) => `<li><span>${t === '' ? '<small>none</small>' : t === ' ' ? '<small>space</small>' : esc(t)}</span><i style="transform:scaleX(${Math.max(p, .006)})"></i><em>${p < .01 ? '&lt;1' : Math.min(99, Math.round(p * 100))}%</em></li>`).join('');
  const s = $('scroll');
  if (!quiet && s.scrollWidth > s.clientWidth) s.scrollTo({ left: c.x * $('slab').clientWidth - s.clientWidth / 2, behavior: still.matches ? 'auto' : 'smooth' });
  draw();
}
function draw() {
  if (mode === 'pen') { ink(); return; }
  if ($('track').hidden || !line?.reading) return;
  const c = $('plot'), r = c.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2);
  if (!r.width) return;
  const css = getComputedStyle(root), v = n => css.getPropertyValue(n).trim(), g = c.getContext('2d');
  c.width = r.width * d; c.height = r.height * d; g.scale(d, d);
  const T = line.reading.trace, C = line.reading.chars, step = r.width / T.length, w = Math.min(3, step * 0.55), base = r.height - 14;
  let k = 0;
  T.forEach((p, i) => {
    const x = (i + 0.5) / T.length;
    while (k < C.length - 1 && Math.abs(C[k + 1].x - x) <= Math.abs(C[k].x - x)) k++;
    g.fillStyle = v(p < .04 ? '--rest' : low(C[k]) ? '--doubt' : k === sel ? '--main' : '--bar');
    g.globalAlpha = p >= .04 && low(C[k]) && k !== sel ? .7 : 1;
    const h = p < .04 ? 2 : Math.max(3, p * 52);
    g.beginPath(); g.roundRect(x * r.width - w / 2, base - h, w, h, w / 2); g.fill();
  });
}

/* ---------- time and slow motion ---------- */
let where = '';
const ms = v => `${v < 10 ? v.toFixed(1) : Math.round(v)} <small>ms</small>`;
const times = () => [line.reading.ms, line.reading.trocr?.ms ?? 0];
function bars(now) { const t = times(), top = Math.max(...t); t.forEach((v, i) => { const x = Math.min(v, now); $(`b${i}`).style.transform = `scaleX(${x / top})`; $(`o${i}`).innerHTML = ms(x); }); }
function settle() {
  cancelAnimationFrame(frame); bars(Infinity);
  for (const id of ['p0', 'p1', 'text', 'track']) $(id).classList.remove('wait');
  document.querySelectorAll('.model p span').forEach(s => s.classList.add('in'));
  $('play').textContent = 'Slow motion';
}
$('play').onclick = () => {
  const r = line.reading, t = times(), end = Math.max(...t), rate = 2200 / end; // the slower model takes 2.2 seconds
  settle(); if (still.matches) return;
  const nat = $('p0').firstChild, out = [...$('p1').children];
  for (const id of ['p0', 'p1', 'text', 'track']) $(id).classList.add('wait');
  [nat, ...out].forEach(s => s.classList.remove('in'));
  if (rate >= 1.5) $('play').textContent = `${Math.round(rate)} times slower`;
  const start = performance.now();
  const tick = at => {
    const now = Math.max(0, at - start) / rate;
    bars(now);
    if (now >= t[0]) { nat.classList.add('in'); $('text').classList.remove('wait'); $('track').classList.remove('wait'); }
    out.forEach((s, i) => s.classList.toggle('in', now >= r.trocr.pieces[i][1]));
    if (now < end) frame = requestAnimationFrame(tick); else settle();
  };
  frame = requestAnimationFrame(tick);
};

/* ---------- picking letters ---------- */
function nearest(e) {
  const r = $('slab').getBoundingClientRect(), x = (e.clientX - r.left) / r.width, C = line.reading.chars;
  return C.reduce((m, c, i) => c.c !== ' ' && (m < 0 || Math.abs(c.x - x) < Math.abs(C[m].x - x)) ? i : m, -1);
}
const ready = () => mode === 'line' && line?.reading?.chars.length;
for (const el of [$('track'), $('slab')]) {
  el.addEventListener('pointermove', e => { if (ready() && e.pointerType === 'mouse') { const n = nearest(e); if (n !== sel) pick(n, true); } });
  el.addEventListener('click', e => { if (ready()) pick(nearest(e), true); });
}
$('text').onclick = e => { const c = e.target.closest('[data-n]'); if (c && ready()) pick(+c.dataset.n); };
addEventListener('keydown', e => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (!step || !ready() || e.ctrlKey || e.metaKey || e.altKey) return;
  e.preventDefault();
  const C = line.reading.chars; let n = sel;
  do n += step; while (C[n]?.c === ' ');
  if (C[n]) pick(n);
});

/* ---------- text out ---------- */
function flash(b, text) { const was = b.dataset.t ||= b.textContent; b.textContent = text; clearTimeout(b.timer); b.timer = setTimeout(() => b.textContent = was, 1300); }
$('copy').onclick = async () => { try { await navigator.clipboard.writeText(line.reading.text); flash($('copy'), 'Copied'); } catch { flash($('copy'), 'Copy failed'); } };
$('save').onclick = () => {
  const a = document.createElement('a'), u = URL.createObjectURL(new Blob([line.reading.text + '\n'], { type: 'text/plain' }));
  a.href = u; a.download = `${line.own ? 'line' : line.id}.txt`; a.click(); setTimeout(() => URL.revokeObjectURL(u), 1000);
};

/* ---------- images in ---------- */
async function take(file) {
  if (!file) return;
  cancelAnimationFrame(frame);
  if (!file.type.startsWith('image/')) { line = null; mode = 'line'; $('img').removeAttribute('src'); say('That file is not an image. Choose a JPG or PNG.'); layout(); return; }
  const src = URL.createObjectURL(file);
  let im;
  try { im = await size(src); } catch (e) { say(e.message); return; }
  if (im.naturalWidth / im.naturalHeight >= 4) { URL.revokeObjectURL(src); add(file, 'your image'); return; }
  // Taller than one line of writing usually is, so let the reader choose the line.
  mode = 'crop'; box = { im, file, r: [.04, .36, .92, .28] };
  $('img').src = src; $('img').alt = 'Your image'; say('Which line should be read?'); layout(); place();
}
$('file').onchange = e => { const f = e.target.files[0]; e.target.value = ''; take(f); };
addEventListener('paste', e => { const f = [...e.clipboardData.files].find(f => f.type.startsWith('image/')); if (f) take(f); });
let over = 0;
addEventListener('dragenter', e => { if (e.dataTransfer.types.includes('Files')) { over++; document.body.classList.add('drop'); } });
addEventListener('dragleave', () => { if (over && !--over) document.body.classList.remove('drop'); });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => { e.preventDefault(); over = 0; document.body.classList.remove('drop'); take(e.dataTransfer.files[0]); });

/* the part of the slab that the picture covers */
function frameOf(im) { const r = $('slab').getBoundingClientRect(), k = Math.min(r.width / im.naturalWidth, r.height / im.naturalHeight), w = im.naturalWidth * k, h = im.naturalHeight * k; return { x: (r.width - w) / 2, y: (r.height - h) / 2, w, h, left: r.left, top: r.top }; }
function place() { const f = frameOf(box.im), [x, y, w, h] = box.r; Object.assign($('crop').style, { left: `${f.x + x * f.w}px`, top: `${f.y + y * f.h}px`, width: `${w * f.w}px`, height: `${h * f.h}px` }); $('readcrop').disabled = w * f.w < 24 || h * f.h < 10; }
const at = e => { const f = frameOf(box.im), c = v => Math.max(0, Math.min(1, v)); return [c((e.clientX - f.left - f.x) / f.w), c((e.clientY - f.top - f.y) / f.h)]; };
let from = null;
$('slab').addEventListener('pointerdown', e => { if (mode !== 'crop') return; $('slab').setPointerCapture(e.pointerId); from = at(e); });
$('slab').addEventListener('pointermove', e => { if (!from || mode !== 'crop') return; const [x, y] = at(e), [p, q] = from; box.r = [Math.min(x, p), Math.min(y, q), Math.abs(x - p), Math.abs(y - q)]; place(); });
for (const t of ['pointerup', 'pointercancel']) $('slab').addEventListener(t, () => from = null);
function cut([x, y, w, h]) { const c = document.createElement('canvas'), W = box.im.naturalWidth, H = box.im.naturalHeight, k = Math.min(1, 3000 / (w * W)); c.width = Math.max(8, w * W * k); c.height = Math.max(8, h * H * k); c.getContext('2d').drawImage(box.im, x * W, y * H, w * W, h * H, 0, 0, c.width, c.height); c.toBlob(b => add(b, 'your image'), 'image/png'); }
$('readcrop').onclick = () => cut(box.r);
$('whole').onclick = () => cut([0, 0, 1, 1]);

/* ---------- writing ---------- */
const pen = $('pen');
const spot = e => { const r = pen.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; };
function trace(g, w, h) {
  g.strokeStyle = '#1c2442'; g.lineCap = 'round';
  for (const s of strokes) s.forEach(([x, y], i) => { const [p, q] = s[Math.max(0, i - 1)]; g.lineWidth = Math.max(1.9, 4 - Math.hypot((x - p) * w, (y - q) * h) * .13); g.beginPath(); g.moveTo(p * w, q * h); g.lineTo(x * w + .01, y * h); g.stroke(); });
}
function ink() {
  const r = pen.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2), g = pen.getContext('2d');
  pen.width = r.width * d; pen.height = r.height * d; g.scale(d, d);
  g.strokeStyle = '#c9d6dc'; g.beginPath(); g.moveTo(0, r.height * .68); g.lineTo(r.width, r.height * .68); g.stroke();
  trace(g, r.width, r.height);
}
pen.onpointerdown = e => { pen.setPointerCapture(e.pointerId); stroke = [spot(e)]; strokes.push(stroke); layout(); };
pen.onpointermove = e => { if (!stroke) return; const more = e.getCoalescedEvents?.() ?? []; for (const p of more.length ? more : [e]) stroke.push(spot(p)); ink(); };
pen.onpointerup = pen.onpointercancel = () => stroke = null;
$('write').onclick = () => { cancelAnimationFrame(frame); strokes = []; mode = 'pen'; say('Write one line of English on the sheet.'); layout(); };
$('undo').onclick = () => { strokes.pop(); layout(); };
$('clear').onclick = () => { strokes = []; layout(); };
$('readpen').onclick = () => { // crop to the ink with a small margin, without the ruled line
  const r = pen.getBoundingClientRect(), P = strokes.flat(), xs = P.map(p => p[0] * r.width), ys = P.map(p => p[1] * r.height), m = 16;
  const x = Math.min(...xs) - m, y = Math.min(...ys) - m, w = Math.max(...xs) + m - x, h = Math.max(...ys) + m - y, c = document.createElement('canvas');
  c.width = w * 2; c.height = h * 2;
  const g = c.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); g.scale(2, 2); g.translate(-x, -y); trace(g, r.width, r.height);
  c.toBlob(b => add(b, 'your writing'), 'image/png');
};

/* ---------- start ---------- */
new ResizeObserver(() => { draw(); if (mode === 'crop') place(); }).observe($('slab'));
paint(root.dataset.palette);
(async () => {
  try { const i = await api.info(); $('status').textContent = i.note || `Running on ${i.device}`; where = i.times || `Times are for this line on this ${i.device === 'CPU' ? 'computer' : i.device}.`; }
  catch { $('status').textContent = 'Not connected'; }
  open(lines[0]);
})();
}
