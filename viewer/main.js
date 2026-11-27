// Prototype viewer: loads the whole simplewiki bundle at once (no tiling yet).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';

const OUT_COLOR = new THREE.Color(0x5cd0ff);
const IN_COLOR = new THREE.Color(0xffa040);
const MAX_OUT_ARCS = 5000; // out-link arcs drawn (more than any simplewiki page has)
const MAX_IN_ARCS = 5000;   // in-link arcs drawn when toggled on: the most important linking pages
const CURVE_SEGMENTS = 14;

// Look-and-feel knobs.
const STYLE = {
  sizeScale: 0.5,      // multiplies the exported star diameters (world units)
  maxPx: 36,           // largest on-screen star core, CSS px
  haloFrom: 6,         // stars smaller than this (px) get no halo...
  haloFull: 22,        // ...and full halo from here
  exposure: 1.4,       // overall star brightness
  bloom: { strength: 0.6, radius: 0.4, threshold: 0.32 },
};

const $ = (id) => document.getElementById(id);
const status = $('status');

// ---------------------------------------------------------------- data
const dump = new URLSearchParams(location.search).get('dump') ?? 'simplewiki-20261101';
const base = `../data/build/${dump}/viewer/`;

async function load(name, Type) {
  const res = await fetch(base + name);
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  return Type ? new Type(await res.arrayBuffer()) : res.json();
}

let data;
try {
  const [meta, positions, colors, sizes, outOff, outTgt, inOff, inSrc, comm0, comm1, titles] = await Promise.all([
    load('meta.json'),
    load('positions.f32', Float32Array), load('colors.u8', Uint8Array), load('sizes.f32', Float32Array),
    load('out_offsets.u32', Uint32Array), load('out_targets.u32', Uint32Array),
    load('in_offsets.u32', Uint32Array), load('in_sources.u32', Uint32Array),
    load('community0.i32', Int32Array), load('community1.i32', Int32Array),
    load('titles.json'),
  ]);
  data = { meta, positions, colors, sizes, outOff, outTgt, inOff, inSrc, comm0, comm1, titles };
} catch (err) {
  status.textContent = `Failed to load ${base}: ${err.message}. Run the pipeline export stage and serve the repo root.`;
  throw err;
}
const { meta, positions, colors, sizes, titles } = data;
const N = meta.n;

// ---------------------------------------------------------------- scene
const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

const labelRenderer = new CSS2DRenderer();
labelRenderer.setSize(innerWidth, innerHeight);
// z-index 1 keeps floating labels underneath the HUD panels (z-index 10).
Object.assign(labelRenderer.domElement.style, { position: 'fixed', top: '0', pointerEvents: 'none', zIndex: '1' });
document.body.appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x02030a);
const camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.5, 60000);
camera.position.set(0, 900, 3400);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.zoomToCursor = true;
controls.minDistance = 3;
controls.maxDistance = 15000;

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const { strength, radius, threshold } = STYLE.bloom;
const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), strength, radius, threshold);
composer.addPass(bloom);
composer.addPass(new OutputPass());

let focal = 1; // CSS px per world unit at distance 1
function updateFocal() {
  focal = (innerHeight / 2) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
}
updateFocal();

// ---------------------------------------------------------------- stars
const starUniforms = {
  uFocal: { value: focal },
  uPixelRatio: { value: renderer.getPixelRatio() },
  uSizeScale: { value: STYLE.sizeScale },
  uMaxPx: { value: STYLE.maxPx },
  uHalo: { value: new THREE.Vector2(STYLE.haloFrom, STYLE.haloFull) },
  uExposure: { value: STYLE.exposure },
};

function starMaterial(uniforms) {
  return new THREE.ShaderMaterial({
    uniforms,
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: /* glsl */ `
      attribute float size;
      uniform float uFocal;
      uniform float uPixelRatio;
      uniform float uSizeScale;
      uniform float uMaxPx;
      uniform vec2 uHalo;
      varying vec3 vColor;
      varying float vAlpha;
      varying float vHalo;
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        float px = size * uSizeScale * uFocal / -mv.z;   // apparent diameter, CSS px
        // Sub-pixel stars: draw a 1.5px dot whose brightness falls with apparent
        // size, so dense regions don't saturate to white.
        vAlpha = clamp(pow(px / 1.5, 1.6), 0.02, 1.0);
        // Only stars that are big on screen get room for a halo.
        vHalo = smoothstep(uHalo.x, uHalo.y, px);
        gl_PointSize = clamp(px, 1.5, uMaxPx) * mix(1.0, 2.5, vHalo) * uPixelRatio;
        vColor = color;
      }`,
    fragmentShader: /* glsl */ `
      uniform float uExposure;
      varying vec3 vColor;
      varying float vAlpha;
      varying float vHalo;
      void main() {
        float d = length(gl_PointCoord - 0.5) * 2.0;
        if (d > 1.0) discard;
        float coreEdge = mix(1.0, 0.4, vHalo);
        float core = smoothstep(coreEdge, 0.0, d);
        float halo = pow(1.0 - d, 3.0) * 0.3 * vHalo;
        gl_FragColor = vec4(vColor * (core + halo) * vAlpha * uExposure, 1.0);
      }`,
  });
}

const starGeo = new THREE.BufferGeometry();
starGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
starGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3, true));
starGeo.setAttribute('size', new THREE.BufferAttribute(sizes, 1));
const stars = new THREE.Points(starGeo, starMaterial(starUniforms));
stars.frustumCulled = false;
scene.add(stars);

// ---------------------------------------------------------------- labels
const labels = meta.labels.map((l) => {
  const el = document.createElement('div');
  el.className = `label l${l.level}`;
  el.textContent = l.text;
  const obj = new CSS2DObject(el);
  obj.position.fromArray(l.pos);
  obj.userData = l;
  scene.add(obj);
  return obj;
});
let labelsOn = true;
// Biggest communities claim screen space first; overlapping smaller labels hide.
labels.sort((a, b) => a.userData.level - b.userData.level || b.userData.size - a.userData.size);
const projected = new THREE.Vector3();

function updateLabels() {
  const placed = [];
  for (const obj of labels) {
    const d = camera.position.distanceTo(obj.position);
    // galaxies fade out up close; sub-clusters fade in up close
    let visible = labelsOn && (obj.userData.level === 0 ? d > 350 : d < 1500 && d > 30);
    if (visible) {
      projected.copy(obj.position).project(camera);
      const x = (projected.x * 0.5 + 0.5) * innerWidth, y = (0.5 - projected.y * 0.5) * innerHeight;
      const hw = obj.userData.text.length * (obj.userData.level === 0 ? 6.5 : 4) + 6, hh = 11;
      visible = projected.z < 1 && !placed.some((p) => Math.abs(p.x - x) < p.hw + hw && Math.abs(p.y - y) < p.hh + hh);
      if (visible) placed.push({ x, y, hw, hh });
    }
    obj.visible = visible;
  }
}

// ---------------------------------------------------------------- selection
const linkGroup = new THREE.Group();
scene.add(linkGroup);
let selected = -1;
let showIn = false; // in-link arcs off by default (toggle in panel or press I)

const markerMat = starMaterial(starUniforms);

function pos(i, v = new THREE.Vector3()) {
  return v.set(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]);
}

function hash01(i) {
  let x = (i ^ 0x9e3779b9) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
}

function topLinks(offsets, values, i, cap) {
  let ids = Array.from(values.subarray(offsets[i], offsets[i + 1]));
  if (ids.length > cap) ids = ids.sort((a, b) => sizes[b] - sizes[a] || a - b).slice(0, cap);
  return ids;
}

// Quadratic Bezier arcs from the selected star to each neighbor's true position.
function buildArcs(i, ids, color) {
  const a = pos(i), b = new THREE.Vector3(), mid = new THREE.Vector3(), ctrl = new THREE.Vector3();
  const dir = new THREE.Vector3(), p1 = new THREE.Vector3(), p2 = new THREE.Vector3(), q = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0), side = new THREE.Vector3(1, 0, 0);
  const verts = new Float32Array(ids.length * CURVE_SEGMENTS * 6);
  const cols = new Float32Array(ids.length * CURVE_SEGMENTS * 6);
  const strength = Math.min(0.7, Math.max(0.04, 5 / Math.sqrt(ids.length)));
  let k = 0;
  for (const j of ids) {
    pos(j, b);
    dir.subVectors(b, a);
    const len = dir.length();
    dir.normalize();
    p1.crossVectors(dir, Math.abs(dir.y) > 0.9 ? side : up).normalize();
    p2.crossVectors(dir, p1);
    const theta = hash01(j) * Math.PI * 2;
    mid.addVectors(a, b).multiplyScalar(0.5);
    ctrl.copy(mid).addScaledVector(p1, Math.cos(theta) * len * 0.18).addScaledVector(p2, Math.sin(theta) * len * 0.18);
    let prev = a.clone();
    for (let s = 1; s <= CURVE_SEGMENTS; s++) {
      const t = s / CURVE_SEGMENTS, u = 1 - t;
      q.set(0, 0, 0).addScaledVector(a, u * u).addScaledVector(ctrl, 2 * u * t).addScaledVector(b, t * t);
      const t0 = (s - 1) / CURVE_SEGMENTS;
      for (const [p, tt] of [[prev, t0], [q, t]]) {
        // Dim where all arcs converge on the selected star, brightest mid-flight.
        const f = strength * (0.12 + 0.88 * THREE.MathUtils.smoothstep(tt, 0, 0.35)) * (1 - 0.45 * tt);
        verts[k] = p.x; verts[k + 1] = p.y; verts[k + 2] = p.z;
        cols[k] = color.r * f; cols[k + 1] = color.g * f; cols[k + 2] = color.b * f;
        k += 3;
      }
      prev.copy(q);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  const mat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
  return new THREE.LineSegments(geo, mat);
}

// Bright markers on the endpoints so small target stars stay findable.
function buildMarkers(i, outIds, inIds) {
  const all = [[i, new THREE.Color(1, 1, 1), 1]];
  for (const j of outIds) all.push([j, OUT_COLOR, 0.5]);
  for (const j of inIds) all.push([j, IN_COLOR, 0.5]);
  const p = new Float32Array(all.length * 3), c = new Float32Array(all.length * 3), s = new Float32Array(all.length);
  all.forEach(([j, col, f], k) => {
    p[3 * k] = positions[3 * j]; p[3 * k + 1] = positions[3 * j + 1]; p[3 * k + 2] = positions[3 * j + 2];
    c[3 * k] = col.r * f; c[3 * k + 1] = col.g * f; c[3 * k + 2] = col.b * f;
    s[k] = k === 0 ? Math.max(sizes[j] * 1.6, 6) : Math.max(sizes[j], 2.5);
  });
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(p, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(c, 3));
  geo.setAttribute('size', new THREE.BufferAttribute(s, 1));
  const pts = new THREE.Points(geo, markerMat);
  pts.frustumCulled = false;
  return pts;
}

function clearLinks() {
  for (const child of [...linkGroup.children]) {
    child.geometry.dispose();
    if (child.material !== markerMat) child.material.dispose();
    linkGroup.remove(child);
  }
}

function communityName(level, id) {
  return id < 0 ? 'Unconnected' : meta.communities[level][id] ?? '?';
}

function select(i, { fly = true } = {}) {
  const previous = selected;
  selected = i;
  const info = $('info');
  if (i < 0) { clearLinks(); info.hidden = true; return; }
  drawLinks(i);
  if (i !== previous) Object.assign(listState, { filter: '', page: 0 });
  renderPanel(i);
  if (fly) flyTo(i);
}

// Arcs = the first N links in Importance order (all out-links in practice; top
// MAX_IN_ARCS in-links when in-links are toggled on).
function drawLinks(i) {
  clearLinks();
  const outIds = topLinks(data.outOff, data.outTgt, i, MAX_OUT_ARCS);
  const inIds = showIn ? topLinks(data.inOff, data.inSrc, i, MAX_IN_ARCS) : [];
  if (inIds.length) linkGroup.add(buildArcs(i, inIds, IN_COLOR));
  if (outIds.length) linkGroup.add(buildArcs(i, outIds, OUT_COLOR));
  linkGroup.add(buildMarkers(i, outIds, inIds));
}

function setShowIn(on) {
  showIn = on;
  if (selected < 0) return;
  drawLinks(selected);
  const box = $('info').querySelector('.arc-toggle input');
  if (box) box.checked = on;
  renderList(selected);
}

// ---------------------------------------------------------------- link list panel
const PAGE_SIZE = 100;
const listState = { dir: 'out', sort: 'importance', filter: '', page: 0 }; // dir & sort persist across selections
const collator = new Intl.Collator(undefined, { sensitivity: 'base', numeric: true });
const fmt = (n) => n.toLocaleString();

function linkIds(i, dir) {
  return dir === 'out'
    ? data.outTgt.subarray(data.outOff[i], data.outOff[i + 1])
    : data.inSrc.subarray(data.inOff[i], data.inOff[i + 1]);
}

// In-links have no meaningful "article order", so they fall back to importance.
const effectiveSort = () => (listState.dir === 'in' && listState.sort === 'article' ? 'importance' : listState.sort);

function sortedLinks(i) {
  let ids = Array.from(linkIds(i, listState.dir));
  const q = listState.filter.trim().toLowerCase();
  if (q) ids = ids.filter((j) => lowerTitles[j].includes(q));
  const sort = effectiveSort();
  if (sort === 'importance') ids.sort((a, b) => sizes[b] - sizes[a] || a - b);
  else if (sort === 'alpha') ids.sort((a, b) => collator.compare(titles[a], titles[b]));
  return ids;
}

function renderPanel(i) {
  const info = $('info');
  const title = titles[i];
  info.hidden = false;
  info.innerHTML = `
    <header>
      <h2><a target="_blank" rel="noopener"></a></h2>
      <button class="close" title="Close (Esc)" aria-label="Close and deselect">×</button>
    </header>
    <div class="where"></div>
    <div class="path-actions">
      <button data-end="from" title="Use as the start of a path search">Path from here</button>
      <button data-end="to" title="Use as the end of a path search">Path to here</button>
    </div>
    <div class="tabs">
      <button class="tab out" data-dir="out">↗ ${fmt(data.outOff[i + 1] - data.outOff[i])} out</button>
      <button class="tab in" data-dir="in">↙ ${fmt(data.inOff[i + 1] - data.inOff[i])} in</button>
    </div>
    <label class="arc-toggle"><input type="checkbox"> Show in-link arcs <span>(top ${fmt(MAX_IN_ARCS)}, <kbd>I</kbd>)</span></label>
    <div class="tools">
      <input class="filter" placeholder="Filter links…" spellcheck="false" autocomplete="off">
      <select class="sort" aria-label="Sort links">
        <option value="importance">Importance</option>
        <option value="article">Article order</option>
        <option value="alpha">A–Z</option>
      </select>
    </div>
    <div class="note"></div>
    <ol class="links"></ol>
    <div class="pager">
      <button class="prev" aria-label="Previous page">‹ Prev</button>
      <span class="range"></span>
      <button class="next" aria-label="Next page">Next ›</button>
    </div>`;
  const q = (sel) => info.querySelector(sel);
  const link = q('h2 a');
  link.textContent = title;
  link.href = meta.wiki_base + encodeURIComponent(title.replaceAll(' ', '_'));
  q('.where').textContent = `${communityName(0, data.comm0[i])} › ${communityName(1, data.comm1[i])}`;
  q('.close').onclick = () => select(-1);
  for (const btn of info.querySelectorAll('.path-actions button')) btn.onclick = () => setPathEnd(btn.dataset.end, i);
  const arcBox = q('.arc-toggle input');
  arcBox.checked = showIn;
  arcBox.onchange = () => setShowIn(arcBox.checked);
  for (const tab of info.querySelectorAll('.tab')) {
    tab.onclick = () => { Object.assign(listState, { dir: tab.dataset.dir, page: 0 }); renderList(i); };
  }
  const filter = q('.filter');
  filter.value = listState.filter;
  filter.oninput = () => { Object.assign(listState, { filter: filter.value, page: 0 }); renderList(i); };
  q('.sort').onchange = (ev) => { Object.assign(listState, { sort: ev.target.value, page: 0 }); renderList(i); };
  q('.prev').onclick = () => { listState.page--; renderList(i); };
  q('.next').onclick = () => { listState.page++; renderList(i); };
  renderList(i);
}

function renderList(i) {
  const info = $('info');
  const q = (sel) => info.querySelector(sel);
  const { dir } = listState;
  for (const tab of info.querySelectorAll('.tab')) tab.classList.toggle('active', tab.dataset.dir === dir);
  const sortEl = q('.sort');
  sortEl.querySelector('[value=article]').disabled = dir === 'in';
  sortEl.value = effectiveSort();

  const ids = sortedLinks(i);
  const pages = Math.max(1, Math.ceil(ids.length / PAGE_SIZE));
  listState.page = Math.min(Math.max(listState.page, 0), pages - 1);
  const start = listState.page * PAGE_SIZE;

  const ol = q('.links');
  ol.replaceChildren();
  ol.style.counterReset = `link ${start}`;
  for (const j of ids.slice(start, start + PAGE_SIZE)) {
    const li = Object.assign(document.createElement('li'), { textContent: titles[j], title: titles[j] });
    li.onclick = () => select(j);
    ol.append(li);
  }
  ol.scrollTop = 0;

  q('.range').textContent = ids.length
    ? `${fmt(start + 1)}–${fmt(Math.min(start + PAGE_SIZE, ids.length))} of ${fmt(ids.length)}`
    : 'No matches';
  q('.prev').disabled = listState.page === 0;
  q('.next').disabled = listState.page >= pages - 1;
  q('.pager').hidden = ids.length <= PAGE_SIZE;

  const total = linkIds(i, dir).length;
  const cap = dir === 'out' ? MAX_OUT_ARCS : MAX_IN_ARCS;
  q('.note').textContent =
    dir === 'in' && !showIn ? 'In-link arcs are off.'
    : total > cap ? `Arcs show the top ${fmt(cap)} of ${fmt(total)} (the first ${fmt(cap)} in Importance order).`
    : '';
}

// ---------------------------------------------------------------- camera flight
let flight = null;
function flyTo(i) {
  flyToPoint(pos(i), THREE.MathUtils.clamp(sizes[i] * STYLE.sizeScale * 40, 40, 300));
}
function flyToPoint(target, dist) {
  const dir = camera.position.clone().sub(controls.target).normalize();
  flight = {
    t0: performance.now(), dur: 1400,
    fromT: controls.target.clone(), toT: target.clone(),
    fromP: camera.position.clone(), toP: target.clone().addScaledVector(dir, dist),
  };
}
// Fit a set of nodes in view (used to show a whole path).
function frameNodes(ids) {
  const box = new THREE.Box3();
  for (const j of ids) box.expandByPoint(pos(j));
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  const fit = sphere.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2));
  flyToPoint(sphere.center, Math.max(fit * 1.15, 80));
}
function stepFlight(now) {
  if (!flight) return;
  const x = Math.min(1, (now - flight.t0) / flight.dur);
  const s = x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  controls.target.lerpVectors(flight.fromT, flight.toT, s);
  camera.position.lerpVectors(flight.fromP, flight.toP, s);
  if (x >= 1) flight = null;
}

// ---------------------------------------------------------------- picking (screen space)
const viewProj = new THREE.Matrix4();
function pick(cx, cy, radius = 9) {
  camera.updateMatrixWorld();
  viewProj.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const e = viewProj.elements, w = innerWidth, h = innerHeight;
  let best = -1, bestScore = Infinity;
  for (let i = 0; i < N; i++) {
    const x = positions[3 * i], y = positions[3 * i + 1], z = positions[3 * i + 2];
    const cw = e[3] * x + e[7] * y + e[11] * z + e[15];
    if (cw <= 0.5) continue;
    const sx = ((e[0] * x + e[4] * y + e[8] * z + e[12]) / cw * 0.5 + 0.5) * w;
    const dx = sx - cx;
    if (dx > 64 || dx < -64) continue;
    const sy = (0.5 - (e[1] * x + e[5] * y + e[9] * z + e[13]) / cw * 0.5) * h;
    const dy = sy - cy;
    const apparent = sizes[i] * STYLE.sizeScale * focal / cw / 2;
    const d = Math.sqrt(dx * dx + dy * dy);
    if (d > Math.max(radius, apparent)) continue;
    const score = d - apparent;
    if (score < bestScore) { bestScore = score; best = i; }
  }
  return best;
}

const tooltip = $('tooltip');
let hoverPending = false, lastMove = null, downAt = null;
renderer.domElement.addEventListener('pointermove', (ev) => {
  lastMove = ev;
  if (ev.buttons || hoverPending) return;
  hoverPending = true;
  setTimeout(() => {
    hoverPending = false;
    const i = pick(lastMove.clientX, lastMove.clientY);
    tooltip.hidden = i < 0;
    if (i >= 0) {
      tooltip.textContent = titles[i];
      tooltip.style.left = `${lastMove.clientX}px`;
      tooltip.style.top = `${lastMove.clientY}px`;
    }
  }, 50);
});
renderer.domElement.addEventListener('pointerdown', (ev) => { downAt = [ev.clientX, ev.clientY]; tooltip.hidden = true; });
renderer.domElement.addEventListener('pointerup', (ev) => {
  if (!downAt || ev.button !== 0) return;
  const moved = Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]);
  downAt = null;
  if (moved > 4) return;
  const i = pick(ev.clientX, ev.clientY);
  if (i >= 0) select(i);
});

// ---------------------------------------------------------------- autocomplete (search + path fields)
const lowerTitles = titles.map((t) => t.toLowerCase());

function titleMatches(text, limit = 10) {
  const q = text.trim().toLowerCase();
  if (q.length < 2) return [];
  const hits = [];
  for (let i = 0; i < N && hits.length < 400; i++) if (lowerTitles[i].startsWith(q)) hits.push(i);
  hits.sort((a, b) => (lowerTitles[b] === q) - (lowerTitles[a] === q) || sizes[b] - sizes[a]);
  return hits.slice(0, limit);
}

// Prefix-match dropdown under `input`; calls onChoose(idx) when a title is picked.
function autocomplete(input, list, onChoose) {
  let results = [], active = 0;
  const render = () => {
    list.replaceChildren(...results.map((i, k) => {
      const li = Object.assign(document.createElement('li'), { textContent: titles[i] });
      if (k === active) li.className = 'active';
      li.onmousedown = (ev) => { ev.preventDefault(); choose(i); };
      return li;
    }));
  };
  const choose = (i) => { results = []; render(); input.value = titles[i]; onChoose(i); };
  input.addEventListener('input', () => { results = titleMatches(input.value); active = 0; render(); });
  input.addEventListener('keydown', (ev) => {
    if (ev.key === 'ArrowDown') { active = Math.min(active + 1, results.length - 1); render(); ev.preventDefault(); }
    else if (ev.key === 'ArrowUp') { active = Math.max(active - 1, 0); render(); ev.preventDefault(); }
    else if (ev.key === 'Enter' && results.length) { ev.preventDefault(); choose(results[active]); }
    else if (ev.key === 'Escape') { results = []; render(); input.blur(); }
  });
  input.addEventListener('blur', () => setTimeout(() => { results = []; render(); }, 100));
}

const searchEl = $('search');
autocomplete(searchEl, $('results'), (i) => { searchEl.blur(); select(i); });

// ---------------------------------------------------------------- path search
const PATH_COLOR = new THREE.Color(0xffd36b);
const pathGroup = new THREE.Group();
scene.add(pathGroup);
const pathState = { from: -1, to: -1, path: null, line: null, tour: null, requestId: 0 };
const pathPanel = $('pathpanel'), pathOpenBtn = $('path-open'), pathResultEl = $('path-result');
const pathFields = { from: $('path-from'), to: $('path-to') };

// Gold route as a screen-space fat line (WebGL ignores lineWidth on regular lines).
// Pulses travel from start to end, i.e. in the direction you click through links.
const PATH_LINE_PX = 3;

function buildPathLine(path) {
  const SEG = 40;
  const pts = [], along = [];
  const a = new THREE.Vector3(), b = new THREE.Vector3(), mid = new THREE.Vector3(), ctrl = new THREE.Vector3();
  const dir = new THREE.Vector3(), side = new THREE.Vector3(), q = new THREE.Vector3();
  pos(path[0], a);
  pts.push(a.x, a.y, a.z);
  along.push(0);
  for (let h = 0; h < path.length - 1; h++) {
    pos(path[h], a);
    pos(path[h + 1], b);
    dir.subVectors(b, a);
    const len = dir.length() || 1;
    side.crossVectors(dir, Math.abs(dir.y / len) > 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0)).normalize();
    mid.addVectors(a, b).multiplyScalar(0.5);
    ctrl.copy(mid).addScaledVector(side, len * 0.12);
    for (let s = 1; s <= SEG; s++) {
      const t = s / SEG, u = 1 - t;
      q.set(0, 0, 0).addScaledVector(a, u * u).addScaledVector(ctrl, 2 * u * t).addScaledVector(b, t * t);
      pts.push(q.x, q.y, q.z);
      along.push(h + t);
    }
  }
  const geo = new LineGeometry();
  geo.setPositions(pts);
  geo.setColors(new Array(pts.length).fill(1));
  const mat = new LineMaterial({
    vertexColors: true, linewidth: PATH_LINE_PX, worldUnits: false,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const line = new Line2(geo, mat);
  line.frustumCulled = false;
  line.userData.along = Float32Array.from(along);
  return line;
}

// Per-frame pulse: recolor segment endpoints (a path is only a few hundred vertices).
function animatePath(seconds) {
  const line = pathState.line;
  if (!line) return;
  const along = line.userData.along;
  const data = line.geometry.attributes.instanceColorStart.data; // interleaved: start rgb, end rgb
  const arr = data.array;
  const glow = (x) => {
    const phase = (((x * 1.5 - seconds * 0.7) % 1) + 1) % 1;
    return 0.5 + 1.6 * THREE.MathUtils.smoothstep(phase, 0.7, 1.0);
  };
  for (let k = 0; k < along.length - 1; k++) {
    const g0 = glow(along[k]), g1 = glow(along[k + 1]), o = 6 * k;
    arr[o] = PATH_COLOR.r * g0; arr[o + 1] = PATH_COLOR.g * g0; arr[o + 2] = PATH_COLOR.b * g0;
    arr[o + 3] = PATH_COLOR.r * g1; arr[o + 4] = PATH_COLOR.g * g1; arr[o + 5] = PATH_COLOR.b * g1;
  }
  data.needsUpdate = true;
}

function buildPathMarkers(path) {
  const p = new Float32Array(path.length * 3), c = new Float32Array(path.length * 3), s = new Float32Array(path.length);
  path.forEach((j, k) => {
    p.set([positions[3 * j], positions[3 * j + 1], positions[3 * j + 2]], 3 * k);
    c.set([PATH_COLOR.r, PATH_COLOR.g, PATH_COLOR.b], 3 * k);
    const end = k === 0 || k === path.length - 1;
    s[k] = Math.max(sizes[j] * (end ? 2.2 : 1.6), end ? 9 : 6);
  });
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(p, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(c, 3));
  geo.setAttribute('size', new THREE.BufferAttribute(s, 1));
  const pts = new THREE.Points(geo, markerMat);
  pts.frustumCulled = false;
  return pts;
}

function clearPath() {
  stopTour();
  pathState.path = null;
  pathState.line = null;
  for (const child of [...pathGroup.children]) {
    pathGroup.remove(child); // CSS2DObjects remove their DOM element on 'removed'
    child.geometry?.dispose();
    if (child.isLine2) child.material.dispose();
  }
}

function drawPath(path) {
  clearPath();
  pathState.path = path;
  pathState.line = buildPathLine(path);
  pathGroup.add(pathState.line, buildPathMarkers(path));
  path.forEach((j, k) => {
    // CSS2DRenderer owns the outer element's transform, so style an inner span.
    const el = document.createElement('div');
    const tag = Object.assign(document.createElement('span'), { className: 'path-label' });
    tag.innerHTML = `<b>${k + 1}</b>`;
    tag.append(titles[j]);
    el.append(tag);
    const obj = new CSS2DObject(el);
    pos(j, obj.position);
    pathGroup.add(obj);
  });
}

function setPathEnd(end, i, { run = true } = {}) {
  pathState[end] = i;
  pathFields[end].value = i >= 0 ? titles[i] : '';
  openPathPanel();
  if (run && pathState.from >= 0 && pathState.to >= 0) findPath();
}

function openPathPanel() {
  pathPanel.hidden = false;
  pathOpenBtn.hidden = true;
}

function closePathPanel() {
  clearPath();
  pathPanel.hidden = true;
  pathOpenBtn.hidden = false;
  pathResultEl.replaceChildren();
}

function pathMessage(text, cls = '') {
  pathResultEl.replaceChildren(Object.assign(document.createElement('p'), { className: `msg ${cls}`, textContent: text }));
}

async function findPath() {
  const { from, to } = pathState;
  if (from < 0 || to < 0) return pathMessage('Pick both articles from the suggestions.', 'warn');
  clearPath();
  pathMessage('Searching…');
  const requestId = ++pathState.requestId;
  let body;
  try {
    const res = await fetch(`/api/path?dump=${encodeURIComponent(dump)}&from=${from}&to=${to}`);
    body = await res.json();
    if (!res.ok) throw new Error(body.error ?? `HTTP ${res.status}`);
  } catch (err) {
    if (requestId !== pathState.requestId) return;
    return pathMessage(
      `Path search needs the API server. Start it with “uv run wikiverse serve” in pipeline/ and open the viewer from it. (${err.message})`,
      'error');
  }
  if (requestId !== pathState.requestId) return; // a newer search started meanwhile
  if (!body.path) return pathMessage(body.reason ?? 'No path found.', 'warn');
  drawPath(body.path);
  renderPathResult(body);
  frameNodes(body.path);
}

function renderPathResult(body) {
  const summary = Object.assign(document.createElement('div'), { className: 'summary' });
  summary.innerHTML = `<strong>${body.hops} ${body.hops === 1 ? 'click' : 'clicks'}</strong>
    <span>${fmt(body.explored)} articles searched · ${body.ms} ms</span>`;
  const actions = Object.assign(document.createElement('div'), { className: 'actions' });
  const tourBtn = Object.assign(document.createElement('button'), { className: 'tour', textContent: '▶ Fly the path' });
  tourBtn.onclick = () => (pathState.tour ? stopTour() : startTour());
  const frameBtn = Object.assign(document.createElement('button'), { textContent: 'Show whole path' });
  frameBtn.onclick = () => { stopTour(); frameNodes(pathState.path); };
  actions.append(tourBtn, frameBtn);
  const ol = Object.assign(document.createElement('ol'), { className: 'steps' });
  body.path.forEach((j, k) => {
    const li = Object.assign(document.createElement('li'), { textContent: titles[j], title: titles[j] });
    li.dataset.step = k;
    li.onclick = () => { stopTour(); select(j); };
    ol.append(li);
  });
  pathResultEl.replaceChildren(summary, actions, ol);
}

// Camera tour: fly to each step, pause, continue. Any manual camera move stops it.
function startTour() {
  if (!pathState.path) return;
  pathState.tour = { k: 0, waitUntil: null };
  flyTo(pathState.path[0]);
  updateTourUI();
}
function stopTour() {
  if (!pathState.tour) return;
  pathState.tour = null;
  updateTourUI();
}
function stepTour(now) {
  const t = pathState.tour;
  if (!t || flight) return;
  if (t.waitUntil === null) { t.waitUntil = now + 1100; return; }
  if (now < t.waitUntil) return;
  if (++t.k >= pathState.path.length) { stopTour(); return; }
  t.waitUntil = null;
  flyTo(pathState.path[t.k]);
  updateTourUI();
}
function updateTourUI() {
  const k = pathState.tour?.k ?? -1;
  for (const li of pathResultEl.querySelectorAll('.steps li')) li.classList.toggle('current', Number(li.dataset.step) === k);
  const btn = pathResultEl.querySelector('.tour');
  if (btn) btn.textContent = pathState.tour ? '■ Stop' : '▶ Fly the path';
}
controls.addEventListener('start', () => stopTour());

for (const end of ['from', 'to']) {
  const input = pathFields[end];
  autocomplete(input, $(`path-${end}-results`), (i) => setPathEnd(end, i));
  input.addEventListener('input', () => { pathState[end] = -1; }); // typed text no longer matches the pick
}
$('path-swap').onclick = () => {
  const { from, to } = pathState;
  setPathEnd('from', to, { run: false });
  setPathEnd('to', from);
};
$('path-go').onclick = () => findPath();
pathPanel.querySelector('.close').onclick = () => closePathPanel();
pathOpenBtn.onclick = () => { openPathPanel(); pathFields.from.focus(); };

// ---------------------------------------------------------------- keys, resize, loop
let bloomOn = new URLSearchParams(location.search).get('bloom') === '1';
addEventListener('keydown', (ev) => {
  // Typing in the search box or the link filter shouldn't trigger shortcuts.
  if (ev.target.closest?.('input, select, textarea')) {
    if (ev.key === 'Escape' && ev.target !== searchEl) ev.target.blur();
    return;
  }
  const k = ev.key.toLowerCase();
  if (k === 'escape') select(-1);
  else if (k === 'l') labelsOn = !labelsOn;
  else if (k === 'b') bloomOn = !bloomOn;
  else if (k === 'i') setShowIn(!showIn);
  else if (k === 'p') { if (pathPanel.hidden) { openPathPanel(); pathFields.from.focus(); ev.preventDefault(); } else closePathPanel(); }
  else if (k === '/') { ev.preventDefault(); searchEl.focus(); }
});

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  composer.setSize(innerWidth, innerHeight);
  labelRenderer.setSize(innerWidth, innerHeight);
  updateFocal();
  starUniforms.uFocal.value = focal;
});

const urlParams = new URLSearchParams(location.search);
const initial = urlParams.get('article');
if (initial) {
  const i = titles.indexOf(initial);
  if (i >= 0) select(i);
}
// ?from=Title&to=Title runs a path search on load.
if (urlParams.has('from') || urlParams.has('to')) {
  setPathEnd('from', titles.indexOf(urlParams.get('from') ?? ''), { run: false });
  setPathEnd('to', titles.indexOf(urlParams.get('to') ?? ''));
}

status.textContent = `${N.toLocaleString()} articles · ${meta.edges.toLocaleString()} links · ${meta.dump}`;
status.classList.add('corner');

renderer.setAnimationLoop((now) => {
  stepFlight(now);
  stepTour(now);
  animatePath(now / 1000);
  controls.update();
  updateLabels();
  if (bloomOn) composer.render(); else renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
});
