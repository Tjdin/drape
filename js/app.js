// Drape. Camera in, depth out, mesh over the room, things in it.

import * as THREE from 'three';
import { Cloth } from './cloth.js';
import { Camera, toColours, guessFocal } from './camera.js';
import { Motion } from './motion.js';
import { Room } from './room.js';
import { Stage } from './stage.js';
import { Tracker, poseCenter, mul3, transpose3 } from './tracker.js';
import { loadDepth } from './depth.js';
import { CATALOG, makeItem } from './items.js';

const $ = (id) => document.getElementById(id);
const options = new URLSearchParams(location.search);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const V3 = THREE.Vector3;

const cloth = new Cloth($('cloth'));
let camera;
let motion;
let stage;
let room;
let tracker;
let depth;
let layout;
let running = false;
let sampling = false;

// ---- starting ---------------------------------------------------------------------------------------------

$('open').onclick = () => begin(false);
$('sample').onclick = () => begin(true);

async function begin(sample) {
  // The motion question has to come straight from the tap, before anything is awaited.
  const allowed = sample ? Promise.resolve(false) : Motion.ask();
  sampling = sample;
  if (tracker) clean();                                          // another try, or from the camera to the sample
  motion?.stop();
  cloth.stop();
  $('start').hidden = true;
  $('live').hidden = false;
  document.body.classList.add('live', 'waiting');
  $('dock').style.visibility = 'visible';
  if (!stage) {
    try { stage = new Stage($('view')); } catch (e) {
      console.warn(e);
      trouble('No 3D graphics here', 'This browser has WebGL switched off, and Drape needs it to draw. Close other tabs and reload, or open this page in an up-to-date Safari or Chrome.');
      return;
    }
    stage.setView(state.view);
    room = new Room();
    room.onmesh = (m) => {
      stage.updateChunks(m.chunks);
      state.quads = m.quads;
      if (m.floor !== null) { state.floor = m.floor; stage.roomMaterials.net.uniforms.uFloor.value = m.floor; }
    };
    room.onaround = (a) => stage.setAround(a.pixels, a.w, a.h, a.mean);
    room.onfail = (why) => trouble('The mapping stopped', `${why}. Reload the page to start again.`);
    buildTray();
    measureDock();
  }
  say(sample ? 'Opening the sample room' : 'Starting the camera');
  camera = new Camera($('video'));
  await allowed;                                                 // one question at a time
  try {
    if (sample) await camera.openClip('media/room.mp4');
    else await camera.open();
  } catch (e) {
    cameraTrouble(e);
    return;
  }
  motion = new Motion();
  if (!sample) motion.start();                                   // without permission it simply stays quiet
  stage.setVideo(camera.video);
  arrange();
  running = true;
  last = performance.now();
  if (!ticking) { ticking = true; requestAnimationFrame(tick); }
  navigator.wakeLock?.request('screen').catch(() => {});
  wakeDepth();
}

const MB = globalThis.drapeSize ?? 26;                          // for the progress text
let loading = false;
async function wakeDepth() {
  if (depth || loading) return;
  loading = true;
  try {
    const from = performance.now();
    depth = await loadDepth({
      layout,
      force: (state.losses ?? 0) > 1 ? 'cpu' : options.get('depth'),
      onProgress(part, kept) {
        if (kept) say('Waking up the depth model');
        else say(part < 1 ? `Getting the depth model, ${Math.round(part * MB)} of ${MB} MB` : 'Waking up the depth model', part);
      },
    });
    state.loadMs = performance.now() - from;
  } catch (e) {
    trouble('The depth model didn’t load', `${e.message}. Check your connection, then try again.`);
  }
  loading = false;
}

function cameraTrouble(e) {
  if (e.name === 'NotAllowedError' || e.name === 'SecurityError') trouble('Drape can’t see', 'The camera is turned off for this page. Allow it in your browser’s settings, then try again. If you opened this link inside another app, open it in Safari or Chrome instead.');
  else if (e.name === 'NotFoundError' || e.name === 'NoCamera' || e.name === 'OverconstrainedError') trouble('No camera here', 'Open this page on a phone, or have a look around the sample room.');
  else trouble('The camera didn’t start', `${e.message || e.name}. Another app may be using it. Close that app, then try again.`);
}

function trouble(title, text) {
  running = false;
  say(null);
  const d = $('trouble');
  d.querySelector('h2').textContent = title;
  d.querySelector('p').textContent = text;
  if (!d.open) d.showModal();
}
$('trouble').addEventListener('click', (e) => {
  const what = e.target.dataset?.trouble;
  if (!what) return;
  $('trouble').close();
  camera?.close();
  begin(what === 'sample' || sampling);
});

// ---- setting up for the current camera picture --------------------------------------------------------------

const state = { depthMs: 0, trackMs: 0, fps: 0, quads: 0, floor: null, busy: false, rested: 0, sharp: 0, waited: 0, hits: 0, misses: 0, loadMs: 0 };

const lensKey = () => `${camera.label}|${Math.max(layout.w, layout.h)}x${Math.min(layout.w, layout.h)}`;
const savedLenses = () => { try { return JSON.parse(localStorage.getItem('drape-lens')) ?? {}; } catch { return {}; } };

/**
 * (Re)start tracking for the camera's current shape. Keeps the scan if there is one.
 * @param grow  start the scan afresh from here, this many times bigger
 */
function arrange(grow) {
  const before = tracker;
  layout = camera.layout();
  const { track } = layout;
  const guess = guessFocal(layout, camera.millimetres);
  const known = savedLenses()[lensKey()];
  let f = guess * (known ?? 1);
  let lensError = known ? 0.02 : 0.08;
  if (before?.keyframes.length) { f = before.fx; lensError = Math.min(0.08, Math.max(0.01, 1 / Math.sqrt(before.lens.info))); }
  if (sampling) { f = SAMPLE_FOCAL * track.h; lensError = 0; }
  tracker = new Tracker({ width: track.w, height: track.h, fx: f, lensError });
  tracker.solveElsewhere = (job) => room.solve(job);
  tracker.onlens = (ratio, unsure) => {
    applyLens();
    if (unsure < 0.012 && Math.abs(ratio - 1) < 0.2) {
      try { localStorage.setItem('drape-lens', JSON.stringify({ ...savedLenses(), [lensKey()]: tracker.fx / guess })); } catch { /* fine */ }
    }
  };
  if (before?.keyframes.length) {
    const { pose, imu } = before.last;
    const { a, b } = before.affine;
    // Where we were and which way we faced, for the new tracker to continue from. When the phone was
    // turned on its side, only the motion sensors know how far.
    if (grow) tracker.carry = { a: a / grow, b: b / grow, fresh: true, center: [0, 0, 0], pitch: Math.asin(Math.max(-1, Math.min(1, -pose.R[7]))) };
    else if (imu) tracker.carry = { a, b, center: poseCenter(pose) };
    else setTimeout(startOver, 0);
    if (imu && tracker.carry) tracker.carry.align = mul3(transpose3(pose.R), transpose3(imu));
  }
  for (const it of placed) it.anchor = tracker.addAnchor(it.goal.toArray());
  applyLens();
}

function applyLens() {
  const { track, crop, w, h } = layout;
  stage.setLens(tracker.fx, track.w, track.h, crop, { w, h });
}
// The sample clip was rendered with this lens (focal length over picture height).
const SAMPLE_FOCAL = 0.8;

// ---- every frame ------------------------------------------------------------------------------------------------

let last = 0;
let ticking = false;
let frames = 0;
let framesSince = 0;

function tick(now) {
  requestAnimationFrame(tick);
  if (document.hidden) { last = now; return; }
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (running && camera.take()) {
    const l = camera.layout();
    if (l.w !== layout.w || l.h !== layout.h) { arrange(); stage.resize(); }
    see(now);
  }
  frames++;
  if (now - framesSince > 1000) { state.fps = Math.round((frames * 1000) / (now - framesSince)); frames = 0; framesSince = now; pace(); checkSize(); report(); }
  if (tracker) { live(now, dt); stage.render(dt, state.view === 'model' ? orbit.camera : undefined); }
}

/** One new camera picture: work out where we are, and hand it to the depth network if it's free. */
function see(now) {
  stage.uploadVideo();
  const gray = camera.gray(layout);
  // When was this picture taken? Not every browser says, and some say something else.
  const taken = camera.captured > now - 400 && camera.captured <= now ? camera.captured : now - 55;
  const imu = motion.active ? motion.at(taken) : null;
  const how = tracker.process(gray, now / 1000, imu);
  state.trackMs += 0.1 * (tracker.stats.ms - state.trackMs);
  stage.setPose(tracker.last.pose);
  coach(how, now);
  // Lost before there was much of a map: a fresh start is quicker than finding the way back.
  if (how !== 'lost') state.lostAt = 0;
  else if (!state.lostAt) state.lostAt = now;
  else if (now - state.lostAt > 1500 && tracker.keyframes.length < 4 && !placed.length) { state.lostAt = 0; startOver(); return; }

  if (!depth || state.busy || how === 'lost' || now - state.rested < state.gap) return;
  // Prefer a sharp picture: wait a frame or two if this one is smeared.
  const { gx, gy } = tracker.last.thumb;
  let edge = 0;
  for (let i = 0; i < gx.length; i += 3) edge += Math.abs(gx[i]) + Math.abs(gy[i]);
  state.sharp = Math.max(edge, state.sharp * 0.97);
  if (edge < state.sharp * 0.75 && state.waited < 3) { state.waited++; return; }
  state.waited = 0;
  measure(now);
}

/** Some phones leave graphics work hanging after a trip to the background. Don't wait for ever. */
function patiently(work) {
  let timer;
  const late = new Promise((_, no) => { timer = setTimeout(() => no(new Error('no answer from the graphics chip')), 20000); });
  return Promise.race([work, late]).finally(() => clearTimeout(timer));
}

async function measure(now) {
  state.busy = true;
  const { era } = tracker;
  const mine = tracker;
  const l = layout;
  try {
    if (depth.tall !== l.tall) { await depth.setLayout(l); depth.tall = l.tall; return; }
    const token = tracker.beginDepth();
    const grid = depth.input(l);
    const rgba = camera.forDepth({ ...l, grid });
    const colours = toColours(rgba, grid.w * 14, grid.h * 14, grid.w * 8, grid.h * 8);
    const { value, w, h } = await patiently(depth.run(rgba));
    const took = performance.now() - now;
    state.depthMs += (state.depthMs ? 0.2 : 1) * (took - state.depthMs);
    if (mine === tracker && tracker.carry && !tracker.carry.fresh && !tracker.keyframes.length) await fitToScan(token, value, w, h);
    if (mine !== tracker || era !== tracker.era) return;
    const r = tracker.finishDepth(token, value, w, h);
    if (r) {
      const s = w / l.track.w;
      const f = tracker.fx;
      stage.setDepth({ value, w, h, a: r.a, b: r.b, R: r.pose.R, t: r.pose.t, f, trackW: l.track.w, trackH: l.track.h });
      const steady = (r.spread ?? 0.05) < 0.13 && (tracker.quality > 0.25 || tracker.keyframes.length < 3);
      if (steady && room.fusing < 3) {
        room.fuse({
          value, rgb: colours, w, h, a: r.a, b: r.b,
          fx: f * s, fy: f * s, cx: w / 2 - 0.5, cy: h / 2 - 0.5, R: r.pose.R, t: r.pose.t,
          time: stage.time, trust: Math.min(1.2, Math.max(0.35, 0.06 / (r.spread || 0.05))), paint: true,
        });
      }
      document.body.classList.remove('waiting');
    }
  } catch (e) {
    if (depth?.lost || /lost|destroyed|no answer/i.test(e.message)) {
      // The browser took the graphics chip away (it does that in the background). Ask for it again,
      // and after a second time make do with the processor.
      state.losses = (state.losses ?? 0) + 1;
      state.wrong = e.message;
      depth?.destroy?.();
      depth = null;
      wakeDepth();
    } else { state.wrong = e.message; console.warn(e); }
  } finally {
    state.busy = false;
    state.rested = performance.now();
  }
}

/** After the phone was turned: find the size that makes the first new depth map match the existing scan. */
async function fitToScan(token, value, w, h) {
  const { R } = token.frame.pose;
  const { fx, carry } = tracker;
  const { track } = layout;
  const across = 16;
  const down = Math.round((across * track.h) / track.w);
  const dirs = new Float32Array(across * down * 3);
  const flat = [];
  const v = [];
  for (let j = 0, k = 0; j < down; j++) for (let i = 0; i < across; i++, k += 3) {
    const u = (i + 0.5) / across;
    const q = (j + 0.5) / down;
    const x = ((u - 0.5) * track.w) / fx;
    const y = ((q - 0.5) * track.h) / fx;
    const m = 1 / Math.hypot(x, y, 1);
    for (let c = 0; c < 3; c++) dirs[k + c] = (R[c] * x + R[3 + c] * y + R[6 + c]) * m;
    flat.push(m);                                                // from along the ray to straight ahead
    v.push(value[Math.floor(q * h) * w + Math.floor(u * w)]);
  }
  const far = await room.probe(carry.center, dirs);
  const pairs = [];
  far.forEach((d, i) => { if (d > 0) pairs.push([v[i], 1 / (d * flat[i])]); });
  if (pairs.length < 40) return;
  let keep = pairs;
  let fit = null;
  for (let pass = 0; pass < 8; pass++) {
    let n = 0; let sx = 0; let sy = 0; let sxx = 0; let sxy = 0;
    for (const [x, y] of keep) { n++; sx += x; sy += y; sxx += x * x; sxy += x * y; }
    const det = n * sxx - sx * sx;
    if (det < 1e-6) return;
    const a = (n * sxy - sx * sy) / det;
    fit = { a, b: (sy - a * sx) / n };
    const off = pairs.map(([x, y]) => Math.abs(fit.a * x + fit.b - y));
    const limit = [...off].sort((p, q) => p - q)[Math.floor(off.length * 0.7)];
    keep = pairs.filter((_, i) => off[i] <= limit);
  }
  if (fit.a > 0) Object.assign(carry, fit);
}

/**
 * The first look only guesses the size of things, and a desk is easily taken for the floor. Once the
 * real floor turns up and it would put the phone at the height of a ceiling, start again at a likelier
 * size. Only before anything has been placed.
 */
function checkSize() {
  if (sampling || placed.length || state.floor === null || tracker?.state !== 'tracking' || tracker.keyframes.length < 2) { state.odd = 0; return; }
  const heights = tracker.keyframes.map((k) => poseCenter(k.pose)[1] - state.floor).sort((p, q) => p - q);
  const h = heights[heights.length >> 1];
  state.odd = h > 1.9 || h < 0.65 ? (state.odd ?? 0) + 1 : 0;
  if (state.odd < 2 || (state.resized ?? 0) > 2) return;
  state.odd = 0;
  state.resized = (state.resized ?? 0) + 1;
  wipe();
  arrange(1.35 / Math.max(0.2, h));
}

/** Leave the graphics chip room to breathe, and drop picture sharpness before dropping frames. */
function pace() {
  state.gap = depth?.kind === 'gpu' ? Math.max(12, Math.min(60, state.depthMs * 0.35)) : 60;
  if (state.fps && state.fps < 24 && stage.quality > 0.6 && frames !== undefined && tracker?.keyframes.length > 3) {
    state.slow = (state.slow ?? 0) + 1;
    if (state.slow > 3) { state.slow = 0; stage.resize(Math.max(0.6, stage.quality - 0.15)); }
  } else state.slow = 0;
}

// ---- telling people what to do next --------------------------------------------------------------------------------------

let said = null;
let saidUntil = 0;

function say(text, progress) {
  const p = $('say');
  if (text === null) { p.hidden = true; said = null; return; }
  if (text !== said) { p.querySelector('span').textContent = text; said = text; }
  p.hidden = false;
  const bar = p.querySelector('progress');
  bar.hidden = progress === undefined;
  if (progress !== undefined) bar.value = progress;
}

/** A passing remark: shows for a few seconds, over whatever the coach would say. */
function remark(text, seconds = 3) { say(text); saidUntil = performance.now() + seconds * 1000; }

function coach(how, now) {
  if (!depth || now < saidUntil) return;
  if (state.view === 'model') { say(null); return; }
  if (camera.brightness < 0.07) say('Too dark to see the room. Turn on a light.');
  else if (how === 'waiting') say('Reading the room');
  else if (how === 'lost') say('Lost my place. Point back at something already scanned.');
  else if (tracker.keyframes.length < 3 && !placed.length) say('Move slowly from side to side');
  else if (tracker.quality < 0.22) say('Slow down a little');
  else if (!placed.length && !state.everPlaced) say('Pick something below and it lands in the ring');
  else say(null);
}

// ---- the tray ----------------------------------------------------------------------------------------------------------------

const placed = [];
let chosen = null;                                               // what a tap on the room puts down
let selected = null;
let photo = null;
let ownModel = null;

function buildTray() {
  $('tray').replaceChildren(...CATALOG.map(({ id, name }) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.dataset.item = id;
    b.setAttribute('aria-pressed', 'false');
    const i = new Image(58, 58);
    i.src = `img/items/${id}.webp`;
    i.alt = '';
    b.append(i, name);
    return b;
  }));
  // Tap: lands in the ring. Drag up out of the tray: follows the finger.
  let grab = null;
  $('tray').addEventListener('click', (e) => {
    const id = e.target.closest('button')?.dataset.item;
    if (id && !grab?.moved) pick(id);
    grab = null;
  });
  $('tray').addEventListener('pointerdown', (e) => {
    const id = e.target.closest('button')?.dataset.item;
    if (id && id !== 'ball') grab = { id, x: e.clientX, y: e.clientY, pointer: e.pointerId, moved: false };
  });
  addEventListener('pointermove', (e) => {
    if (!grab || e.pointerId !== grab.pointer) return;
    if (!grab.moved && e.clientY - grab.y < -26 && Math.abs(e.clientX - grab.x) < 60) { grab.moved = true; choose(grab.id); }
    if (grab.moved) dragNew(grab, e);
  });
  addEventListener('pointerup', (e) => { if (grab?.moved && e.pointerId === grab.pointer) { if (grab.ask) $('pickPhoto').click(); finishDrag(); setTimeout(() => { grab = null; }, 0); } });
  addEventListener('pointercancel', () => { if (grab?.moved) finishDrag(); grab = null; });
}

function choose(id) {
  chosen = id;
  for (const b of $('tray').children) b.setAttribute('aria-pressed', String(b.dataset.item === id));
}

async function pick(id) {
  choose(id);
  if (!ready()) return;
  if (state.view === 'model') setView('mesh');
  if (id === 'ball') { throwBall(innerWidth / 2, innerHeight * 0.42); return; }
  if (id === 'picture' && !photo) { $('pickPhoto').click(); return; }
  await put(id, centre());
}

const ready = () => {
  if (tracker?.keyframes.length && depth) return true;
  remark('Still reading the room. Give it a moment.', 2);
  return false;
};
const centre = () => {
  const r = $('view').getBoundingClientRect();
  return [r.width / 2, r.height * 0.42];
};

/** A ray into the room through a point on the screen. */
function ray(x, y) {
  const c = stage.camera;
  const from = new V3().setFromMatrixPosition(c.matrixWorld);
  const dir = new V3((x / stage.width) * 2 - 1, 1 - (y / stage.height) * 2, 0.5).applyMatrix4(c.projectionMatrixInverse).applyMatrix4(c.matrixWorld).sub(from).normalize();
  return { from, dir };
}

async function find(x, y) {
  const { from, dir } = ray(x, y);
  const hit = await room.surface(from.toArray(), dir.toArray());
  return hit && { ...hit, point: new V3(...hit.point), normal: new V3(...hit.normal) };
}

/** Fit a surface to what the item needs: floors for furniture, walls for windows. */
function suit(on, hit) {
  if (!hit) return null;
  if (on === 'wall') return hit.kind === 'wall' ? hit : null;
  if (hit.kind === 'level' || hit.kind === 'slope') return hit;
  if (hit.kind === 'wall' && state.floor !== null) {
    // Aimed at a wall: stand it on the floor just in front.
    const point = hit.point.clone().addScaledVector(hit.normal, 0.38);
    point.y = state.floor;
    return { point, normal: new V3(0, 1, 0), kind: 'level' };
  }
  return null;
}

async function put(id, [x, y], { quiet } = {}) {
  const on = id === 'model' ? 'floor' : CATALOG.find((c) => c.id === id).on;
  const hit = suit(on, await find(x, y));
  if (!hit) {
    if (!quiet) remark(on === 'wall' ? 'This one hangs up. Point at a wall.' : 'Nothing to stand on there. Point at a floor or a table.');
    return null;
  }
  const it = add(id, hit);
  select(it);
  if (!state.taught) { state.taught = true; remark('Drag it to move. Pinch and twist to size and turn it.', 5); }
  return it;
}

function add(id, hit, from) {
  const made = makeItem(id, { photo, model: id === 'model' ? ownModel() : undefined });
  const holder = new THREE.Group();                              // position and lean
  const spin = new THREE.Group();                                // turn and size
  holder.add(spin);
  const shadow = stage.shadowFor(made);
  spin.add(made.group);
  if (shadow) spin.add(shadow);
  stage.prepare(made.group);
  if (made.portal) openPortal(made, spin, shadow);
  stage.scene.add(holder);
  const it = { ...made, holder, spin, shadow, size: from?.size ?? 1, turn: 0, goal: hit.point.clone(), born: stage.time, kind: hit.kind, bounds: new THREE.Box3().setFromObject(made.group) };
  made.group.updateMatrixWorld(true);
  const inverse = made.group.matrixWorld.clone().invert();
  it.bounds.applyMatrix4(inverse);
  lean(it, hit);
  const eye = new V3().setFromMatrixPosition(stage.camera.matrixWorld);
  it.turn = from?.turn ?? (made.on === 'wall' ? 0 : Math.atan2(eye.x - hit.point.x, eye.z - hit.point.z));
  holder.position.copy(hit.point);
  it.anchor = tracker.addAnchor(hit.point.toArray());
  placed.push(it);
  state.everPlaced = true;
  if (performance.now() > saidUntil) say(null);
  return it;
}

/** Face out from walls. Everything else stands upright, even where the scan is a little bumpy. */
function lean(it, hit) {
  if (it.on === 'wall') it.holder.quaternion.setFromUnitVectors(new V3(0, 0, 1), hit.normal);
  else it.holder.quaternion.identity();
}

// Trapdoors and windows: their insides draw only through the opening.
let portals = 0;
function openPortal(made, spin, shadow) {
  const ref = (portals++ % 200) + 1;
  const { mask, inside } = made.portal;
  mask.material = new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, stencilWrite: true, stencilRef: ref, stencilZPass: THREE.ReplaceStencilOp });
  stage.hideable(mask.material);
  mask.renderOrder = -4;
  if (shadow) Object.assign(shadow.material, { stencilWrite: true, stencilRef: ref, stencilFunc: THREE.NotEqualStencilFunc });
  inside.traverse((o) => {
    if (!o.material) return;
    o.material = o.material.clone();
    o.material.stencilWrite = true;
    o.material.stencilRef = ref;
    o.material.stencilFunc = THREE.EqualStencilFunc;
    o.renderOrder = -3 + (o.renderOrder || 0) * 0.1;
  });
  spin.add(mask, inside);
}

function remove(it) {
  stage.scene.remove(it.holder);
  it.shadow?.userData.free();
  tracker.removeAnchor(it.anchor);
  placed.splice(placed.indexOf(it), 1);
  if (selected === it) select(null);
}

function select(it) {
  selected = it;
  state.touched = performance.now();
  const tools = $('tools');
  tools.hidden = !it;
  if (!it) return;
  tools.querySelector('[data-do=light]').hidden = !it.toggle;
  tools.querySelector('[data-do=next]').hidden = !it.next;
  tools.querySelector('[data-do=photo]').hidden = it.id !== 'picture';
}

$('tools').addEventListener('click', async (e) => {
  const what = e.target.closest('button')?.dataset.do;
  const it = selected;
  if (!what || !it) return;
  state.touched = performance.now();
  if (what === 'smaller') it.size = Math.max(0.1, it.size / 1.18);
  if (what === 'bigger') it.size = Math.min(12, it.size * 1.18);
  if (what === 'turn') it.turn += Math.PI / 8;
  if (what === 'light') it.toggle();
  if (what === 'next') it.next();
  if (what === 'photo') $('pickPhoto').click();
  if (what === 'remove') remove(it);
  if (what === 'copy') {
    const side = new V3(1, 0, 0).applyQuaternion(stage.camera.quaternion).setY(0).normalize();
    const w = it.bounds.getSize(new V3()).multiplyScalar(it.size);
    const point = it.goal.clone().addScaledVector(side, Math.max(0.25, Math.max(w.x, w.z) * 1.1));
    const normal = new V3(0, it.on === 'wall' ? 0 : 1, it.on === 'wall' ? 1 : 0).applyQuaternion(it.holder.quaternion);
    select(add(it.id, { point, normal, kind: it.kind }, it));
  }
});

// ---- fingers on the room -------------------------------------------------------------------------------------------------------------

const fingers = new Map();
let drag = null;
let pinch = null;

const view = $('view');
view.addEventListener('pointerdown', (e) => {
  if (state.view === 'model') return;
  view.setPointerCapture(e.pointerId);
  fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (fingers.size === 1) {
    const it = touching(e.clientX, e.clientY);
    drag = { it, x: e.clientX, y: e.clientY, moved: 0, at: performance.now(), was: selected };
    if (it) {
      select(it);
      // Keep the item under the finger where it was grabbed, not by its foot.
      const p = it.goal.clone().project(stage.camera);
      drag.dx = ((p.x + 1) / 2) * stage.width - e.clientX;
      drag.dy = ((1 - p.y) / 2) * stage.height - e.clientY;
    }
  } else if (fingers.size === 2) {
    const [a, b] = [...fingers.values()];
    const it = selected ?? touching((a.x + b.x) / 2, (a.y + b.y) / 2) ?? nearest((a.x + b.x) / 2, (a.y + b.y) / 2);
    drag = null;
    if (it) { select(it); pinch = { it, d: Math.hypot(a.x - b.x, a.y - b.y), q: Math.atan2(b.y - a.y, b.x - a.x), size: it.size, turn: it.turn }; }
  }
});
view.addEventListener('pointermove', (e) => {
  const f = fingers.get(e.pointerId);
  if (!f) return;
  state.touched = performance.now();
  f.x = e.clientX; f.y = e.clientY;
  if (pinch && fingers.size >= 2) {
    const [a, b] = [...fingers.values()];
    pinch.it.size = Math.min(12, Math.max(0.1, (pinch.size * Math.hypot(a.x - b.x, a.y - b.y)) / pinch.d));
    pinch.it.turn = pinch.turn - (Math.atan2(b.y - a.y, b.x - a.x) - pinch.q);
  } else if (drag) {
    drag.moved = Math.max(drag.moved, Math.hypot(e.clientX - drag.x, e.clientY - drag.y));
    if (drag.it && drag.moved > 7) slide(drag.it, e.clientX + drag.dx, e.clientY + drag.dy);
  }
});
const lift = (e) => {
  if (!fingers.delete(e.pointerId)) return;
  if (fingers.size < 2) pinch = null;
  if (drag && fingers.size === 0) {
    const tapped = drag.moved < 9 && performance.now() - drag.at < 450 && e.type === 'pointerup';
    if (tapped && !drag.it) {
      if (chosen === 'ball') throwBall(e.clientX, e.clientY);
      else if (drag.was) select(null);
      else if (chosen && ready()) put(chosen, [e.clientX, e.clientY]);
    }
    drag = null;
  }
};
view.addEventListener('pointerup', lift);
view.addEventListener('pointercancel', lift);
view.addEventListener('wheel', (e) => {
  if (state.view === 'model' || !selected) return;
  e.preventDefault();
  if (e.shiftKey) selected.turn += e.deltaY * 0.004;
  else selected.size = Math.min(12, Math.max(0.1, selected.size * Math.exp(-e.deltaY * 0.0015)));
}, { passive: false });
addEventListener('keydown', (e) => { if (selected && (e.key === 'Delete' || e.key === 'Backspace') && !$('menu').open) remove(selected); });

/** Move an item along whatever surface is under the finger. One question to the worker at a time. */
let asking = false;
let wanted = null;
async function slide(it, x, y) {
  wanted = { it, x, y };
  if (asking) return;
  asking = true;
  while (wanted) {
    const w = wanted;
    wanted = null;
    const hit = suit(w.it.on, await find(w.x, w.y));
    if (!hit || !placed.includes(w.it)) continue;
    w.it.goal.copy(hit.point);
    w.it.kind = hit.kind;
    w.it.quick = stage.time + 0.25;
    lean(w.it, hit);
    tracker.moveAnchor(w.it.anchor, hit.point.toArray());
  }
  asking = false;
}

async function dragNew(grab, e) {
  if (!ready()) return;
  if (grab.it) { slide(grab.it, e.clientX, e.clientY - 40); return; }
  if (grab.making) return;
  if (grab.id === 'picture' && !photo) { grab.ask = true; return; }     // the picker only opens when the finger lifts
  grab.making = true;
  grab.it = await put(grab.id, [e.clientX, e.clientY - 40], { quiet: true });
  grab.making = false;
}
function finishDrag() { wanted = null; }

const beam = new THREE.Raycaster();
/** The item under a finger: what the ray really hits, or failing that the item whose outline it is in. */
function touching(x, y) {
  const { from, dir } = ray(x, y);
  beam.set(from, dir);
  let best = null;
  let near = Infinity;
  let around = null;
  let tightest = Infinity;
  const m = new THREE.Matrix4();
  const r = new THREE.Ray();
  const p = new V3();
  for (const it of placed) {
    m.copy(it.group.matrixWorld).invert();
    r.origin.copy(from).applyMatrix4(m);
    r.direction.copy(dir).transformDirection(m);
    const b = it.bounds.clone().expandByScalar(0.05 / it.size);
    if (!r.intersectBox(b, p)) continue;
    const size = b.getSize(new V3()).length() * it.size;
    if (size < tightest) { tightest = size; around = it; }
    const hit = beam.intersectObject(it.group, true).find((h) => h.object.visible && !h.object.isPoints);
    if (hit && hit.distance < near) { near = hit.distance; best = it; }
  }
  return best ?? around;
}
function nearest(x, y) {
  let best = null;
  let near = 160;
  for (const it of placed) {
    const p = it.goal.clone().project(stage.camera);
    if (p.z > 1) continue;
    const d = Math.hypot(((p.x + 1) / 2) * stage.width - x, ((1 - p.y) / 2) * stage.height - y);
    if (d < near) { near = d; best = it; }
  }
  return best;
}

// ---- balls -----------------------------------------------------------------------------------------------------------------------------------

const balls = new Map();
let ballId = 1;
let ballsBusy = false;

function throwBall(x, y) {
  if (!ready()) return;
  const { from, dir } = ray(x, y);
  const { group } = makeItem('ball');
  stage.prepare(group);
  group.children[0].position.y = 0;
  const holder = new THREE.Group();
  holder.add(group);
  const start = from.clone().addScaledVector(dir, 0.35).add(new V3(0, -0.08, 0));
  holder.position.copy(start);
  stage.scene.add(holder);
  const id = ballId++;
  balls.set(id, holder);
  if (balls.size > 24) { const [old, mesh] = balls.entries().next().value; stage.scene.remove(mesh); balls.delete(old); }
  const v = dir.clone().multiplyScalar(3.4).add(new V3(0, 0.9, 0));
  room.throwBall({ id, p: start.toArray(), v: v.toArray(), r: 0.1, bounce: 0.66 });
  state.everPlaced = true;
}

async function moveBalls(dt) {
  state.ballTime = (state.ballTime ?? 0) + dt;
  if (ballsBusy || !balls.size) return;
  ballsBusy = true;
  const t = state.ballTime;
  state.ballTime = 0;
  const out = await room.balls(t);
  const alive = new Set();
  for (let i = 0; i < out.length; i += 8) {
    const b = balls.get(out[i]);
    alive.add(out[i]);
    if (!b) continue;
    b.position.set(out[i + 1], out[i + 2], out[i + 3]);
    b.quaternion.set(out[i + 4], out[i + 5], out[i + 6], out[i + 7]);
  }
  for (const [id, b] of balls) if (!alive.has(id)) { stage.scene.remove(b); balls.delete(id); }
  ballsBusy = false;
}

// ---- things that move between camera pictures -------------------------------------------------------------------------------------------------------

let aimBusy = false;
let aim = null;
let aimAt = 0;

function live(now, dt) {
  const ease = (rate) => 1 - Math.exp(-dt * rate);
  // the ring: where the next thing would land
  if (!aimBusy && now - aimAt > 90 && tracker.keyframes.length && state.view !== 'model') {
    aimBusy = true;
    aimAt = now;
    find(...centre()).then((h) => { aim = h; aimBusy = false; });
  }
  const ring = stage.reticle;
  const show = ring.material.uniforms.uShow;
  const want = aim && !drag?.it && !pinch && tracker.state === 'tracking' && !selected ? 1 : 0;
  show.value += (want - show.value) * ease(12);
  if (aim) {
    const k = show.value < 0.05 ? 1 : ease(14);
    ring.position.lerp(aim.point.clone().addScaledVector(aim.normal, 0.008), k);
    const q = new THREE.Quaternion().setFromUnitVectors(new V3(0, 0, 1), aim.normal);
    ring.quaternion.slerp(q, k);
    ring.scale.setScalar(Math.min(2.2, Math.max(0.6, ring.position.distanceTo(stage.camera.position) * 0.6)));
  }
  if (selected && !fingers.size && now - state.touched > 9000) select(null);
  // items follow their anchors, softly, so a better map never makes them jump
  stage.lights.length = 0;
  for (const it of placed) {
    it.goal.fromArray(it.anchor.p);
    it.holder.position.lerp(it.goal, it.quick > stage.time ? ease(22) : ease(5));
    const age = stage.time - it.born;
    const t = calm ? 1 : Math.min(1, age / 0.42);
    const pop = 1 - (1 - t) ** 3 * Math.cos(t * 5);
    it.sizeNow = (it.sizeNow ?? it.size) + (it.size - (it.sizeNow ?? it.size)) * ease(16);
    it.turnNow = (it.turnNow ?? it.turn) + (it.turn - (it.turnNow ?? it.turn)) * ease(14);
    it.spin.scale.setScalar(Math.max(0.001, it.sizeNow * (0.55 + 0.45 * pop)));
    if (it.on === 'wall') it.spin.rotation.z = it.turnNow; else it.spin.rotation.y = it.turnNow;
    it.group.position[it.on === 'wall' ? 'z' : 'y'] = (1 - t) ** 2 * 0.22;
    if (it.shadow) it.shadow.material.uniforms.uStrength.value = t * (it.kind === 'slope' ? 0.6 : 1) * (1 - 0.5 * stage.dim.now);
    if (!calm) it.update?.(stage.time, dt);
    if (it.light) {
      const at = it.light.offset.clone();
      it.group.localToWorld(at);
      stage.lights.push({ at, color: it.light.color, power: it.light.off ? 0 : it.light.power * t, scale: Math.min(6, it.sizeNow ** 2) });
      if (!it.lamp) { it.lamp = new THREE.PointLight(it.light.color, 1, 6, 2); it.group.add(it.lamp); it.lamp.position.copy(it.light.offset); }
      it.lamp.intensity = it.light.off ? 0 : it.light.power * t * (0.5 + 1.2 * stage.dim.now);
    }
  }
  moveBalls(dt);
  if (orbit.me) {
    orbit.me.visible = state.view === 'model';
    orbit.me.matrix.copy(stage.camera.matrixWorld);
    orbit.me.matrixWorldNeedsUpdate = true;
  }
  if (state.view === 'model') orbit.controls.update();
}

// ---- views ----------------------------------------------------------------------------------------------------------------------------------------------

state.view = 'mesh';
const orbit = {};
$('views').addEventListener('click', (e) => { const v = e.target.dataset?.view; if (v) setView(v); });
$('views').addEventListener('keydown', (e) => {
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
  if (!step) return;
  const all = [...$('views').children];
  const next = all[(all.indexOf(document.activeElement) + step + all.length) % all.length];
  next.focus();
  setView(next.dataset.view);
});

async function setView(v) {
  if (v === 'model') {
    if (!stage.chunks.size) { remark('Nothing scanned yet. Look around first.'); return; }
    await stepOutside();
  }
  state.view = v;
  document.body.classList.toggle('outside', v === 'model');
  stage.setView(v);
  if (orbit.controls) orbit.controls.enabled = v === 'model';
  if (v === 'model') { select(null); remark('Drag to turn it. Pinch to come closer.', 3.5); }
  for (const b of $('views').children) { const on = b.dataset.view === v; b.setAttribute('aria-checked', String(on)); b.tabIndex = on ? 0 : -1; }
}

/** Leave the room and look at the scan from outside. */
async function stepOutside() {
  if (!orbit.controls) {
    const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
    orbit.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 80);
    orbit.controls = new OrbitControls(orbit.camera, view);
    orbit.controls.enableDamping = true;
    orbit.controls.maxPolarAngle = Math.PI * 0.62;
    // you are here
    const g = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, -0.12, 0.16, -0.26, 0, 0, 0, 0.12, 0.16, -0.26, 0, 0, 0, 0.12, -0.16, -0.26, 0, 0, 0, -0.12, -0.16, -0.26, -0.12, 0.16, -0.26, 0.12, 0.16, -0.26, 0.12, 0.16, -0.26, 0.12, -0.16, -0.26, 0.12, -0.16, -0.26, -0.12, -0.16, -0.26, -0.12, -0.16, -0.26, -0.12, 0.16, -0.26], 3));
    orbit.me = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xe9304a }));
    orbit.me.matrixAutoUpdate = false;
    stage.scene.add(orbit.me);
  }
  const box = new THREE.Box3();
  for (const m of stage.chunks.values()) box.expandByPoint(m.geometry.boundingSphere.center);
  const c = box.getCenter(new V3());
  const size = box.getSize(new V3()).addScalar(0.8);
  const eye = stage.camera.position.clone().sub(c).setY(0);
  if (eye.length() < 0.1) eye.set(0, 0, 1);
  // Far enough back that the scan fills the free part of the screen, above the dock.
  const free = (stage.height - $('dock').offsetHeight) / stage.height;
  orbit.camera.aspect = stage.width / stage.height;
  orbit.camera.fov = 46;
  const half = Math.tan((orbit.camera.fov * Math.PI) / 360);
  const wide = Math.hypot(size.x, size.z) * 0.5;
  const back = Math.max(wide / (half * orbit.camera.aspect), (size.y * 0.5 + wide * 0.6) / (half * free)) * 0.74 + wide * 0.35;
  orbit.camera.setViewOffset(stage.width, stage.height, 0, (1 - free) * stage.height * 0.42, stage.width, stage.height);
  orbit.camera.position.copy(c).add(eye.normalize().multiplyScalar(back * 0.84).setY(back * 0.54));
  orbit.controls.target.copy(c);
  orbit.controls.update();
}

// ---- photo --------------------------------------------------------------------------------------------------------------------------------------------------

let shot = null;
$('snap').onclick = async () => {
  const f = document.createElement('div');
  f.className = 'flash';
  $('live').append(f);
  setTimeout(() => f.remove(), 400);
  shot = await stage.photo(state.view === 'model' ? orbit.camera : undefined);
  const img = $('shot').querySelector('img');
  URL.revokeObjectURL(img.src);
  img.src = URL.createObjectURL(shot);
  $('shot').showModal();
};
$('shot').addEventListener('click', (e) => {
  const what = e.target.dataset?.shot;
  if (what === 'save') give(shot, 'drape.jpg');
  if (what) $('shot').close();
});

/** Hand over a file: the share sheet on phones (Save Image, Files, AirDrop), a download elsewhere. */
async function give(blob, name) {
  if (globalThis.drapeGive && await globalThis.drapeGive(blob, name)) return;      // where the page isn't allowed to do it itself
  const file = new File([blob], name, { type: blob.type });
  if (navigator.canShare?.({ files: [file] }) && matchMedia('(pointer: coarse)').matches) {
    try { await navigator.share({ files: [file] }); return; } catch (e) { if (e.name === 'AbortError') return; }
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 20000);
}

// ---- menu ----------------------------------------------------------------------------------------------------------------------------------------------------------

const quickLook = document.createElement('a').relList?.supports?.('ar') ?? false;
if (!quickLook) document.querySelector('[data-menu=mini]').parentNode.remove();
$('more').onclick = () => $('menu').showModal();
for (const d of document.querySelectorAll('dialog')) d.addEventListener('click', (e) => { if (e.target === d && d.id !== 'trouble') d.close(); });

$('menu').addEventListener('click', async (e) => {
  const what = e.target.closest('[data-menu]')?.dataset.menu;
  if (!what) return;
  if (what === 'own') { $('pickModel').click(); $('menu').close(); return; }
  $('menu').close();
  if (what === 'reset') { startOver(); return; }
  if (what !== 'mesh' && what !== 'mini') return;
  if (!stage.chunks.size) { remark('Nothing scanned yet. Look around first.'); return; }
  say(what === 'mini' ? 'Making the miniature' : 'Packing up the mesh');
  saidUntil = performance.now() + 60000;
  await new Promise((ok) => { setTimeout(ok, 60); });
  try {
    const { assemble, toGLB, toUSDZ } = await import('./export.js');
    const { scene, size } = assemble(stage, placed);
    if (what === 'mesh') offer(await toGLB(scene), 'drape-room.glb', 'Your mesh is ready');
    else offer(await toUSDZ(scene, size), 'drape-room.usdz', 'Your miniature is ready', true);
  } catch (err) { console.warn(err); remark('That didn’t work. Try scanning a little more first.'); }
  saidUntil = 0;
  say(null);
});

/** Big files take a while to make, and phones only open a share sheet from a fresh tap. */
function offer(blob, name, title, ar = false) {
  const d = document.createElement('dialog');
  d.innerHTML = '<h2></h2><p></p><div></div>';
  d.className = 'ready';
  d.querySelector('h2').textContent = title;
  d.querySelector('p').textContent = `${name}, ${(blob.size / 1e6).toFixed(1)} MB`;
  let go;
  if (ar) {
    go = document.createElement('a');
    go.rel = 'ar';
    go.href = URL.createObjectURL(blob);
    go.append(new Image());                                      // Safari only opens the viewer if the link holds a picture
    go.lastChild.src = 'img/icon-192.png';
    go.lastChild.alt = 'Open it';
  } else {
    go = document.createElement('button');
    go.type = 'button';
    go.className = 'primary';
    go.textContent = 'Save file';
    go.onclick = () => { give(blob, name); d.close(); };
  }
  const no = document.createElement('button');
  no.type = 'button';
  no.className = 'quiet';
  no.textContent = 'Close';
  no.onclick = () => d.close();
  d.querySelector('div').append(go, no);
  d.addEventListener('close', () => d.remove());
  document.body.append(d);
  d.showModal();
}

$('dim').onchange = (e) => { stage.dim.want = e.target.checked ? 1 : 0; };
$('hide').onchange = (e) => { stage.hiding = e.target.checked; };
$('show').onchange = (e) => { $('details').hidden = !e.target.checked; report(); };

function startOver() {
  clean();
  arrange();
  if (state.view === 'model') setView('mesh');
}

function clean() {
  for (const it of [...placed]) remove(it);
  for (const b of balls.values()) stage.scene.remove(b);
  balls.clear();
  wipe();
  stage.clearDepth();
  tracker = null;
}

/** Forget the scan. */
function wipe() {
  room.reset();
  stage.clearRoom();
  state.floor = null;
  state.quads = 0;
  aim = null;
}

$('pickPhoto').onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file) return;
  try {
    const img = new Image();
    img.src = URL.createObjectURL(file);
    await img.decode();
    const k = Math.min(1, 1400 / Math.max(img.naturalWidth, img.naturalHeight));
    photo = document.createElement('canvas');
    photo.width = Math.round(img.naturalWidth * k);
    photo.height = Math.round(img.naturalHeight * k);
    photo.getContext('2d').drawImage(img, 0, 0, photo.width, photo.height);
    URL.revokeObjectURL(img.src);
  } catch { remark('That picture wouldn’t open. Try another.'); return; }
  if (selected?.id === 'picture') {
    const old = selected;
    const normal = new V3(0, 0, 1).applyQuaternion(old.holder.quaternion);
    const fresh = add('picture', { point: old.goal.clone(), normal, kind: 'wall' }, old);
    remove(old);
    select(fresh);
  } else if (ready()) put('picture', centre());
};

$('pickModel').onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file) return;
  say('Opening your file');
  try {
    const [{ GLTFLoader }, { clone }] = await Promise.all([import('three/addons/loaders/GLTFLoader.js'), import('three/addons/utils/SkeletonUtils.js')]);
    const { scene, animations } = await new GLTFLoader().parseAsync(await file.arrayBuffer(), '');
    ownModel = () => ({ scene: clone(scene), animations });
    chosen = 'model';
    for (const b of $('tray').children) b.setAttribute('aria-pressed', 'false');
    if (ready()) await put('model', centre());
  } catch (err) { console.warn(err); remark('That file wouldn’t open. It needs to be a .glb with its textures inside.', 4); }
};

// ---- numbers -----------------------------------------------------------------------------------------------------------------------------------------------------------

function report() {
  if ($('details').hidden || !tracker) return;
  $('details').textContent = [
    `depth   ${depth ? `${Math.round(state.depthMs)} ms, ${depth.kind}` : 'loading'}`,
    `track   ${state.trackMs.toFixed(1)} ms, ${tracker.stats.inliers ?? 0}/${tracker.stats.tried ?? 0}`,
    `picture ${state.fps} fps`,
    `views   ${tracker.keyframes.length}, ${tracker.points.length} points`,
    `mesh    ${state.quads} squares, ${(room.fuseMs ?? 0).toFixed(0)} ms`,
    `lens    ${(tracker.fx / guessFocal(layout, camera.millimetres)).toFixed(3)} of ${camera.millimetres} mm`,
    `sensors ${motion?.active ? 'on' : 'off'}`,
    `engine  ${depth?.note ?? ''}`,
    `camera  ${layout.w} x ${layout.h}, ${camera.label}`,
    `screen  ${stage.width} x ${stage.height}, x${(stage.renderer.getPixelRatio()).toFixed(2)}`,
    `system  ${/(iPhone OS|CPU OS|Android|Mac OS X|Windows NT|Linux)[ _]?[\d._]*/.exec(navigator.userAgent)?.[0] ?? ''} ${/(Version|Chrome|CriOS|Firefox|FxiOS)\/[\d.]+/.exec(navigator.userAgent)?.[0] ?? ''}`,
    ...(state.wrong ? [`trouble ${state.wrong}`] : []),
  ].join('\n');
}

// ---- odds and ends ------------------------------------------------------------------------------------------------------------------------------------------------------

function measureDock() {
  const set = () => $('live').style.setProperty('--dock', `${$('dock').offsetHeight}px`);
  new ResizeObserver(set).observe($('dock'));
  set();
}
new ResizeObserver(() => { if (stage) { stage.resize(); if (orbit.camera) { orbit.camera.aspect = stage.width / stage.height; orbit.camera.clearViewOffset(); orbit.camera.updateProjectionMatrix(); } } }).observe($('live'));

document.addEventListener('visibilitychange', async () => {
  if (document.hidden || !running) return;
  navigator.wakeLock?.request('screen').catch(() => {});
  // Phones often cut the camera while you're away.
  const track = camera.stream?.getVideoTracks()[0];
  if (!sampling && (!track || track.readyState === 'ended')) {
    try { await camera.open(); stage.setVideo(camera.video); } catch (e) { cameraTrouble(e); }
  } else camera.video.play().catch(() => {});
});
for (const kind of ['gesturestart', 'gesturechange', 'dblclick']) document.addEventListener(kind, (e) => { if (running) e.preventDefault(); });

addEventListener('error', (e) => { state.wrong = e.message; });
addEventListener('unhandledrejection', (e) => { state.wrong = e.reason?.message ?? String(e.reason); });

// For trying things from the console, and for the automated tests.
globalThis.drape = { state, placed, balls, get tracker() { return tracker; }, get stage() { return stage; }, get room() { return room; }, get depth() { return depth; }, get camera() { return camera; }, find, put, pick, select, setView, throwBall, startOver, poseCenter };
