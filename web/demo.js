import { createSim, mph } from './sim.js';

const TICK = 0.05;
const TAU = Math.PI * 2;
const TICKS_PER_MS = 1 / 50;

// Scenery and lighting, in metres. Everything here is decoration around the simulated road.
const ROAD_WIDTH = 10;
const LEAD_IN = 60; // road drawn behind the start line
const FOREST = 46;
const CELL = 4.4;
const NOSE = 2.05;
const BEAM_HALF = 32;
const BEAM_REACH = 58;
const SENSOR_RANGE = 20;
const MAP_RANGE = 140;
const DUST_LIFE = 1.6;
const LIGHT_SCALE = 0.5; // light map resolution relative to CSS pixels

const BITS_NOTE = {
  0: 'No messages. The driver has only its own sensors.',
  1: 'Scripted speed warning, one of 2 symbols.',
  2: 'Scripted direction warning, one of 4 symbols.',
  4: 'Scripted direction warning, one of 16 symbols.',
};
const PLAY_LABEL = { ready: 'Start', running: 'Pause', paused: 'Resume', ended: 'Run again' };
const DRIVE_KEYS = {
  ArrowLeft: 'left', KeyA: 'left',
  ArrowRight: 'right', KeyD: 'right',
  ArrowUp: 'gas', KeyW: 'gas',
  ArrowDown: 'brake', KeyS: 'brake',
};

const $ = (id) => document.getElementById(id);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const mix = (a, b, t) => a + (b - a) * t;
const wrap = (angle) => Math.atan2(Math.sin(angle), Math.cos(angle));
const setText = (el, text) => { if (el.textContent !== text) el.textContent = text; };

const app = $('app');
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

/* Generated artwork */

function random(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sheet(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return [canvas, canvas.getContext('2d')];
}

function texture([r, g, b], grain, layers) {
  const size = 512;
  const texelsPerMetre = 24;
  const roll = random(size + r);
  const [canvas, ctx] = sheet(size, size);
  const image = ctx.createImageData(size, size);
  for (let i = 0; i < image.data.length; i += 4) {
    const n = (roll() - 0.5) * grain;
    image.data[i] = r + n;
    image.data[i + 1] = g + n;
    image.data[i + 2] = b + n;
    image.data[i + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  for (const { count, min, max, colors } of layers) {
    for (let k = 0; k < count; k++) {
      const radius = mix(min, max, roll());
      const x = radius + roll() * size;
      const y = radius + roll() * size;
      const turn = roll() * TAU;
      ctx.fillStyle = colors[Math.floor(roll() * colors.length)];
      // Repeat across the seams so the tile wraps.
      for (const dx of [0, size]) {
        for (const dy of [0, size]) {
          ctx.beginPath();
          ctx.ellipse(x - dx, y - dy, radius, radius * 0.7, turn, 0, TAU);
          ctx.fill();
        }
      }
    }
  }
  const pattern = ctx.createPattern(canvas, 'repeat');
  pattern.setTransform(new DOMMatrix().scale(1 / texelsPerMetre));
  return pattern;
}

function glow(r, g, b) {
  const [canvas, ctx] = sheet(128, 128);
  const fade = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  fade.addColorStop(0, `rgba(${r}, ${g}, ${b}, 1)`);
  fade.addColorStop(0.25, `rgba(${r}, ${g}, ${b}, 0.45)`);
  fade.addColorStop(0.6, `rgba(${r}, ${g}, ${b}, 0.1)`);
  fade.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, 128, 128);
  return canvas;
}

// Headlight brightness at a point relative to the nose.
function beam(right, forward) {
  let level = 0;
  for (let lamp = -0.65; lamp < 1; lamp += 1.3) {
    const distance = Math.hypot(right - lamp, forward);
    if (distance >= BEAM_REACH) continue;
    const angle = Math.atan2(right - lamp, forward);
    const spread = 0.62 * Math.exp(-((angle / 0.24) ** 2)) + 0.3 * Math.exp(-((angle / 0.7) ** 4));
    const reach = Math.min(1, distance / 1.5) * (1 - distance / BEAM_REACH) / (1 + (distance / 19) ** 2);
    level += spread * reach;
  }
  return Math.min(1, level);
}

function beamSprite() {
  const density = 4;
  const width = 2 * BEAM_HALF * density;
  const height = BEAM_REACH * density;
  const [canvas, ctx] = sheet(width, height);
  const image = ctx.createImageData(width, height);
  for (let py = 0, i = 0; py < height; py++) {
    for (let px = 0; px < width; px++, i += 4) {
      const level = beam((px + 0.5) / density - BEAM_HALF, BEAM_REACH - (py + 0.5) / density);
      const dither = level > 0 ? Math.random() * 1.5 : 0;
      image.data[i] = 255 * level + dither;
      image.data[i + 1] = 236 * level ** 1.05 + dither;
      image.data[i + 2] = 200 * level ** 1.14 + dither;
      image.data[i + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  return canvas;
}

function treeSprite(seed) {
  const roll = random(seed);
  const [canvas, ctx] = sheet(160, 160);
  ctx.translate(80, 80);
  ctx.strokeStyle = 'rgba(8, 14, 12, 0.35)';
  ctx.lineWidth = 2;
  for (let tier = 0; tier < 5; tier++) {
    const radius = 78 * (1 - tier * 0.185);
    const spikes = 13 - tier;
    const turn = roll() * TAU;
    ctx.beginPath();
    for (let k = 0; k < spikes * 2; k++) {
      const angle = turn + (k * Math.PI) / spikes;
      const r = radius * (k % 2 ? 0.66 : 0.86 + roll() * 0.14);
      ctx.lineTo(Math.cos(angle) * r, Math.sin(angle) * r);
    }
    ctx.closePath();
    ctx.fillStyle = `rgb(${34 + tier * 15}, ${50 + tier * 17}, ${38 + tier * 9})`;
    ctx.fill();
    ctx.stroke();
  }
  return canvas;
}

function rockSprite(seed) {
  const roll = random(seed);
  const [canvas, ctx] = sheet(96, 96);
  ctx.translate(48, 48);
  const outline = Array.from({ length: 9 }, () => 34 + roll() * 12);
  for (const [scale, shift, color] of [[1, 0, '#6d6c66'], [0.72, -6, '#99968b']]) {
    ctx.beginPath();
    outline.forEach((r, k) => {
      const angle = (k * TAU) / outline.length;
      ctx.lineTo(Math.cos(angle) * r * scale + shift, Math.sin(angle) * r * scale + shift);
    });
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
  }
  return canvas;
}

function quad(ctx, color, ...points) {
  ctx.fillStyle = color;
  ctx.beginPath();
  for (let i = 0; i < points.length; i += 2) ctx.lineTo(points[i], points[i + 1]);
  ctx.closePath();
  ctx.fill();
}

// Drawn in metres with the nose toward -y; covers 2.6 by 5 m.
function carSprite() {
  const density = 48;
  const [canvas, ctx] = sheet(2.6 * density, 5 * density);
  ctx.scale(density, density);
  ctx.translate(1.3, 2.5);

  const paint = ctx.createLinearGradient(-0.95, 0, 0.95, 0);
  paint.addColorStop(0, '#a3a299');
  paint.addColorStop(0.3, '#eee9db');
  paint.addColorStop(0.7, '#eee9db');
  paint.addColorStop(1, '#a3a299');
  ctx.fillStyle = paint;
  ctx.beginPath();
  ctx.moveTo(0, -2.12);
  ctx.bezierCurveTo(0.55, -2.12, 0.86, -1.98, 0.92, -1.5);
  ctx.bezierCurveTo(0.95, -1, 0.84, -0.7, 0.85, -0.2);
  ctx.bezierCurveTo(0.85, 0.4, 0.96, 0.8, 0.95, 1.35);
  ctx.bezierCurveTo(0.93, 1.85, 0.8, 2.05, 0.6, 2.07);
  ctx.lineTo(-0.6, 2.07);
  ctx.bezierCurveTo(-0.8, 2.05, -0.93, 1.85, -0.95, 1.35);
  ctx.bezierCurveTo(-0.96, 0.8, -0.85, 0.4, -0.85, -0.2);
  ctx.bezierCurveTo(-0.84, -0.7, -0.95, -1, -0.92, -1.5);
  ctx.bezierCurveTo(-0.86, -1.98, -0.55, -2.12, 0, -2.12);
  ctx.fill();

  ctx.save();
  ctx.clip();
  quad(ctx, '#d8432a', -1, -1.02, 1, -1.86, 1, -1.32, -1, -0.48);
  quad(ctx, '#22303a', -1, -0.4, 1, -1.24, 1, -1.1, -1, -0.26);
  quad(ctx, '#d8432a', -1, 1.2, -0.7, 0.9, -0.7, 2.1, -1, 2.1);
  quad(ctx, '#d8432a', 1, 1.2, 0.7, 0.9, 0.7, 2.1, 1, 2.1);
  ctx.restore();

  quad(ctx, '#1b2225', -0.4, -1.5, -0.16, -1.5, -0.2, -1.28, -0.4, -1.28);
  quad(ctx, '#1b2225', 0.4, -1.5, 0.16, -1.5, 0.2, -1.28, 0.4, -1.28);
  quad(ctx, '#0d1519', -0.7, -0.68, 0, -0.84, 0.7, -0.68, 0.57, -0.16, -0.57, -0.16);
  quad(ctx, '#33454f', -0.56, -0.62, -0.16, -0.72, -0.3, -0.22, -0.5, -0.22);
  quad(ctx, '#0d1519', -0.75, -0.42, -0.62, -0.08, -0.62, 0.86, -0.76, 1.02);
  quad(ctx, '#0d1519', 0.75, -0.42, 0.62, -0.08, 0.62, 0.86, 0.76, 1.02);
  quad(ctx, '#f6f1e4', -0.56, -0.13, 0.56, -0.13, 0.55, 0.88, -0.55, 0.88);
  quad(ctx, '#1b2225', -0.17, -0.02, 0.17, -0.02, 0.13, 0.26, -0.13, 0.26);
  quad(ctx, '#0d1519', -0.54, 0.93, 0.54, 0.93, 0.66, 1.34, -0.66, 1.34);
  quad(ctx, '#0b0f11', -0.9, 1.72, 0.9, 1.72, 0.9, 1.98, -0.9, 1.98);
  quad(ctx, '#d8432a', -0.9, 1.72, 0.9, 1.72, 0.9, 1.78, -0.9, 1.78);
  quad(ctx, '#8d1c14', -0.84, 1.99, -0.5, 1.99, -0.5, 2.09, -0.84, 2.09);
  quad(ctx, '#8d1c14', 0.84, 1.99, 0.5, 1.99, 0.5, 2.09, 0.84, 2.09);

  // Night falls off from nose to tail.
  ctx.globalCompositeOperation = 'source-atop';
  const shade = ctx.createLinearGradient(0, -2.1, 0, 2.1);
  shade.addColorStop(0, 'rgba(12, 18, 28, 0.08)');
  shade.addColorStop(1, 'rgba(12, 18, 28, 0.5)');
  ctx.fillStyle = shade;
  ctx.fillRect(-1.3, -2.5, 2.6, 5);
  return canvas;
}

const art = {
  gravel: texture([172, 157, 134], 40, [
    { count: 26, min: 30, max: 90, colors: ['rgba(110, 96, 78, 0.10)', 'rgba(214, 200, 176, 0.08)'] },
    { count: 2200, min: 0.7, max: 2.6, colors: ['rgba(232, 222, 202, 0.6)', 'rgba(92, 82, 70, 0.55)', 'rgba(136, 122, 104, 0.6)'] },
  ]),
  ground: texture([66, 76, 54], 34, [
    { count: 40, min: 24, max: 80, colors: ['rgba(38, 46, 32, 0.22)', 'rgba(104, 104, 66, 0.14)'] },
    { count: 1500, min: 1, max: 4.5, colors: ['rgba(110, 122, 78, 0.4)', 'rgba(34, 40, 28, 0.5)', 'rgba(124, 102, 70, 0.35)'] },
  ]),
  beam: beamSprite(),
  trees: [11, 23, 37, 41, 59].map(treeSprite),
  rocks: [5, 17].map(rockSprite),
  car: carSprite(),
  white: glow(255, 240, 210),
  red: glow(255, 58, 38),
  dust: glow(196, 178, 150),
  shade: glow(0, 0, 0),
};

/* Stage scenery, rebuilt only when the road changes */

function heading(path, i) {
  const a = Math.max(0, i - 1) * 2;
  const b = Math.min(path.length / 2 - 1, i + 1) * 2;
  return Math.atan2(path[b + 1] - path[a + 1], path[b] - path[a]);
}

function clearance(path, x, y) {
  let best = Infinity;
  for (let i = 0; i < path.length; i += 4) {
    const dx = path[i] - x;
    const dy = path[i + 1] - y;
    best = Math.min(best, dx * dx + dy * dy);
  }
  return Math.sqrt(best);
}

function buildStage(road, length, { seed, mirror }) {
  const path = new Float32Array(road.length + LEAD_IN * 2);
  path.set(road, LEAD_IN * 2);
  const [x0, y0, x1, y1] = road;
  for (let i = 0; i < LEAD_IN; i++) {
    path[2 * i] = x0 - (x1 - x0) * (LEAD_IN - i);
    path[2 * i + 1] = y0 - (y1 - y0) * (LEAD_IN - i);
  }

  const posts = [];
  for (let i = 12; i < path.length / 2; i += 12) {
    const angle = heading(path, i);
    for (const side of [-1, 1]) {
      const offset = side * (ROAD_WIDTH / 2 + 0.8);
      posts.push({ x: path[2 * i] - Math.sin(angle) * offset, y: path[2 * i + 1] + Math.cos(angle) * offset, side });
    }
  }

  // Trees sit on a jittered grid, mirrored with the road so a mirrored stage looks mirrored.
  const flip = mirror ? -1 : 1;
  const reach = Math.ceil(FOREST / CELL);
  const cells = new Set();
  for (let i = 0; i < path.length; i += 8) {
    const u = Math.round((flip * (path[i] - x0)) / CELL) + 4096;
    const v = Math.round((path[i + 1] - y0) / CELL) + 4096;
    for (let du = -reach; du <= reach; du++) {
      for (let dv = -reach; dv <= reach; dv++) cells.add((u + du) * 8192 + v + dv);
    }
  }
  const trees = [];
  for (const cell of cells) {
    const roll = random(seed ^ Math.imul(cell, 0x9e3779b1));
    if (roll() < 0.2) continue;
    const x = x0 + flip * (Math.floor(cell / 8192) - 4096 + roll() - 0.5) * CELL;
    const y = y0 + ((cell % 8192) - 4096 + roll() - 0.5) * CELL;
    const rock = roll() < 0.08;
    const r = rock ? 0.5 + roll() * 0.6 : 1.3 + roll() * 1.5;
    const gap = clearance(path, x, y);
    if (gap < ROAD_WIDTH / 2 + 1.2 + r || gap > FOREST) continue;
    const sprites = rock ? art.rocks : art.trees;
    trees.push({ x, y, r, sprite: sprites[Math.floor(roll() * sprites.length)] });
  }
  trees.sort((a, b) => a.r - b.r);

  return { path, posts, trees, finish: LEAD_IN + Math.round(length), key: `${seed}/${mirror}` };
}

/* Run state */

const config = { seed: 42, bits: 2, delay: 400, mirror: false };
const held = { left: false, right: false, gas: false, brake: false };
const runs = new Map(); // results on the current stage, newest last
let driver = 'script';
let phase = 'loading';
let sim;
let state;
let stage;
let clock = 0; // seconds simulated time lags behind real time
let steer = 0;
let lamp = still ? 1 : 0; // headlights fade up once on load
const previous = { x: 0, y: 0, heading: 0, rays: new Float32Array(14) };
const anchor = { x: 0, y: 0, heading: 0 }; // car pose when the map snapshot was taken
let tracks = [];
let dust = [];

function setPhase(next) {
  phase = next;
  app.dataset.phase = next;
  $('play').textContent = PLAY_LABEL[next];
  $('restart').disabled = next === 'ready';
}

function copyPose(target) {
  target.x = state.x;
  target.y = state.y;
  target.heading = state.heading;
}

function rememberTick() {
  copyPose(previous);
  previous.rays.set(state.rays);
}

function reset() {
  state = sim.reset(config);
  if (stage?.key !== `${config.seed}/${config.mirror}`) stage = buildStage(state.road, state.length, config);
  clock = 0;
  steer = 0;
  tracks = [];
  dust = [];
  rememberTick();
  copyPose(anchor);
  camera.snap = true;
}

function restart() {
  reset();
  setPhase('running');
  schedule();
}

function toggle() {
  if (phase === 'ended') reset();
  setPhase(phase === 'running' ? 'paused' : 'running');
  schedule();
}

// Any change to the experiment starts the run over.
function configure(change) {
  if ('seed' in change || 'mirror' in change) runs.clear();
  Object.assign(config, change);
  const keepRunning = phase === 'running' || phase === 'ended';
  reset();
  setPhase(keepRunning ? 'running' : 'ready');
  syncControls();
  schedule();
}

function setDriver(next) {
  driver = next;
  app.dataset.driver = next;
  configure({});
}

function newStage() {
  configure({ seed: 1 + Math.floor(Math.random() * 9999) });
}

function step() {
  rememberTick();
  const { age } = state;
  if (driver === 'manual') {
    steer += clamp(held.right - held.left - steer, -0.2, 0.2);
    state = sim.step(steer, held.brake ? -1 : Number(held.gas));
  } else {
    state = sim.step();
  }
  if (state.tick === state.mapTick) copyPose(anchor);
  if (!still && state.age >= 0 && (age < 0 || state.age < age)) {
    $('got').animate([{ opacity: 0.45 }, { opacity: 1 }], { duration: 220, easing: 'ease-out' });
  }
  leaveMarks();
  if (state.status !== 'running') finish();
}

function leaveMarks() {
  const { x, y, heading: angle, speed, lateral, tick } = state;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const ax = x - 1.3 * c;
  const ay = y - 1.3 * s;
  const slip = Math.abs(lateral);
  tracks.push({ lx: ax + 0.8 * s, ly: ay - 0.8 * c, rx: ax - 0.8 * s, ry: ay + 0.8 * c, slip });
  if (tracks.length > 140) tracks.shift();
  while (dust.length && (tick - dust[0].born) * TICK > DUST_LIFE) dust.shift();
  if (speed < 3) return;
  const amount = Math.min(1, 0.3 + speed / 60 + slip / 4);
  for (const side of [-0.8, 0.8]) {
    dust.push({
      x: ax - side * s,
      y: ay + side * c,
      vx: c * speed * 0.15 + (Math.random() - 0.5) * 2.4,
      vy: s * speed * 0.15 + (Math.random() - 0.5) * 2.4,
      born: tick,
      amount,
    });
  }
}

function finish() {
  const time = `${(state.tick * TICK).toFixed(1)} s`;
  const reached = `${Math.round(state.progress)} m`;
  const finished = state.status === 'finished';
  const radio = config.bits ? `${config.bits} bit${config.bits > 1 ? 's' : ''}, ${config.delay} ms` : 'Radio off';
  const label = driver === 'manual' ? `You: ${radio}` : radio;
  runs.delete(label);
  runs.set(label, { share: clamp(state.progress / state.length, 0, 1), value: finished ? time : reached });

  $('outcome').textContent = {
    finished: `Finished in ${time}`,
    offroad: `Off the road at ${reached}`,
    timeout: `Out of time at ${reached}`,
    stalled: `Stalled at ${reached}`,
  }[state.status];
  $('stage-name').textContent = `Stage ${config.seed}${config.mirror ? ', mirrored' : ''}`;
  $('runs').replaceChildren(...[...runs].slice(-4).reverse().map(([name, run]) => {
    const row = document.createElement('li');
    const title = document.createElement('span');
    const track = document.createElement('i');
    const bar = document.createElement('b');
    const value = document.createElement('span');
    title.textContent = name;
    value.textContent = run.value;
    bar.style.width = `${run.share * 100}%`;
    track.append(bar);
    row.append(title, track, value);
    return row;
  }));
  setPhase('ended');
}

/* View */

const view = { canvas: $('road'), ctx: $('road').getContext('2d', { alpha: false }) };
const chart = { canvas: $('map'), ctx: $('map').getContext('2d') };
const [lightCanvas, light] = sheet(1, 1);
const camera = { heading: 0, zoom: 1, snap: true, a: 1, b: 0, e: 0, f: 0 };
const pose = { x: 0, y: 0, heading: 0 };
const chartFont = `12px ${getComputedStyle(document.body).fontFamily}`;

function measure() {
  const dpr = Math.min(devicePixelRatio, 2);
  for (const target of [view, chart]) {
    target.width = target.canvas.clientWidth;
    target.height = target.canvas.clientHeight;
    target.dpr = dpr;
    target.canvas.width = Math.round(target.width * dpr);
    target.canvas.height = Math.round(target.height * dpr);
  }
  lightCanvas.width = Math.ceil(view.width * LIGHT_SCALE);
  lightCanvas.height = Math.ceil(view.height * LIGHT_SCALE);

  // Reduced motion keeps the camera level with the car centred, since the car may head any way.
  // Narrow screens put the car lower to clear the text above it.
  view.scale = clamp(view.height / (still ? 78 : 62), 10.5, 26);
  view.x = view.width / 2;
  view.y = view.height * (still ? 0.5 : view.width < 600 ? 0.8 : 0.74);
  view.radius = Math.hypot(view.width / 2, view.y);

  const x = view.x * LIGHT_SCALE;
  const y = view.y * LIGHT_SCALE;
  view.moonlight = light.createRadialGradient(x, y, 0, x, y, view.radius * LIGHT_SCALE);
  view.moonlight.addColorStop(0, 'rgb(44, 58, 76)');
  view.moonlight.addColorStop(1, 'rgb(17, 24, 33)');
}

function aim(dt) {
  const t = phase === 'ended' ? 1 : clock / TICK;
  pose.x = mix(previous.x, state.x, t);
  pose.y = mix(previous.y, state.y, t);
  pose.heading = previous.heading + wrap(state.heading - previous.heading) * t;

  const zoom = 1 - 0.2 * clamp(state.speed / 40, 0, 1);
  camera.heading += wrap(pose.heading - camera.heading) * (camera.snap ? 1 : 1 - Math.exp(-4.5 * dt));
  camera.zoom += (zoom - camera.zoom) * (camera.snap ? 1 : 1 - Math.exp(-1.5 * dt));
  camera.snap = false;

  const turn = still ? 0 : -camera.heading - Math.PI / 2;
  const scale = view.scale * camera.zoom;
  camera.a = scale * Math.cos(turn);
  camera.b = scale * Math.sin(turn);
  camera.e = view.x - camera.a * pose.x + camera.b * pose.y;
  camera.f = view.y - camera.b * pose.x - camera.a * pose.y;
  camera.range = view.radius / scale + 4;
  return t;
}

function useWorld(ctx, k) {
  ctx.setTransform(camera.a * k, camera.b * k, -camera.b * k, camera.a * k, camera.e * k, camera.f * k);
}

// Car frame: metres, x to the right, nose toward -y.
function useCar(ctx, k) {
  useWorld(ctx, k);
  ctx.translate(pose.x, pose.y);
  ctx.rotate(pose.heading + Math.PI / 2);
}

function stamp(ctx, sprite, x, y, size) {
  ctx.drawImage(sprite, x - size / 2, y - size / 2, size, size);
}

function inRange(item, range) {
  const dx = item.x - pose.x;
  const dy = item.y - pose.y;
  return dx * dx + dy * dy < range * range;
}

function drawRoad(ctx) {
  const { path } = stage;
  const here = LEAD_IN + Math.floor(state.progress);
  const from = clamp(here - 60, 0, path.length / 2 - 1);
  const to = Math.min(path.length / 2 - 1, here + 130);
  ctx.lineJoin = 'round';
  ctx.lineCap = 'butt';
  ctx.beginPath();
  for (let i = from; i <= to; i++) ctx.lineTo(path[2 * i], path[2 * i + 1]);
  for (const [width, style] of [
    [ROAD_WIDTH + 2.6, 'rgba(82, 72, 54, 0.75)'],
    [ROAD_WIDTH, '#cbbda1'], // loose stones thrown to the edge
    [ROAD_WIDTH - 0.7, art.gravel],
    [4.4, 'rgba(66, 54, 42, 0.24)'], // wheel ruts either side of a ridge
    [2.1, art.gravel],
  ]) {
    ctx.lineWidth = width;
    ctx.strokeStyle = style;
    ctx.stroke();
  }

  acrossRoad(ctx, LEAD_IN, () => {
    ctx.fillStyle = '#f4efe2';
    ctx.fillRect(-ROAD_WIDTH / 2, -0.2, ROAD_WIDTH, 0.4);
  });
  acrossRoad(ctx, stage.finish, () => {
    for (let k = 0; k < 20; k++) {
      const row = k < 10 ? 0 : 1;
      ctx.fillStyle = (k + row) % 2 ? '#f4efe2' : '#1c1b1a';
      ctx.fillRect((k % 10) - 5, row * 0.9 - 0.9, 1, 0.9);
    }
  });
}

function acrossRoad(ctx, i, paint) {
  ctx.save();
  ctx.translate(stage.path[2 * i], stage.path[2 * i + 1]);
  ctx.rotate(heading(stage.path, i) + Math.PI / 2);
  paint();
  ctx.restore();
}

function drawTracks(ctx) {
  ctx.lineWidth = 0.22;
  for (const [minimum, style] of [[0, 'rgba(52, 42, 34, 0.32)'], [1.2, 'rgba(38, 30, 24, 0.5)']]) {
    ctx.beginPath();
    for (let i = 1; i < tracks.length; i++) {
      const a = tracks[i - 1];
      const b = tracks[i];
      if (b.slip < minimum) continue;
      ctx.moveTo(a.lx, a.ly);
      ctx.lineTo(b.lx, b.ly);
      ctx.moveTo(a.rx, a.ry);
      ctx.lineTo(b.rx, b.ry);
    }
    ctx.strokeStyle = style;
    ctx.stroke();
  }
}

function drawDust(ctx, t) {
  for (const puff of dust) {
    const age = (state.tick - 1 + t - puff.born) * TICK;
    if (age < 0 || age > DUST_LIFE) continue;
    const drift = (1 - Math.exp(-2 * age)) / 2;
    ctx.globalAlpha = 0.5 * puff.amount * (1 - age / DUST_LIFE) * Math.min(1, age * 8);
    stamp(ctx, art.dust, puff.x + puff.vx * drift, puff.y + puff.vy * drift, 1.4 + age * 3.4);
  }
  ctx.globalAlpha = 1;
}

function drawLight(nx, ny, visible) {
  light.setTransform(1, 0, 0, 1, 0, 0);
  light.globalCompositeOperation = 'source-over';
  light.fillStyle = '#000';
  light.fillRect(0, 0, lightCanvas.width, lightCanvas.height);

  useCar(light, LIGHT_SCALE);
  light.globalAlpha = lamp;
  light.drawImage(art.beam, -BEAM_HALF, -NOSE - BEAM_REACH, 2 * BEAM_HALF, BEAM_REACH);
  light.globalAlpha = 1;

  // Trunks throw shadows away from the headlights. Every quad winds the same way, so one fill merges them.
  useWorld(light, LIGHT_SCALE);
  const c = Math.cos(pose.heading);
  const s = Math.sin(pose.heading);
  light.beginPath();
  for (const tree of visible) {
    const dx = tree.x - nx;
    const dy = tree.y - ny;
    const distance = Math.hypot(dx, dy);
    if (distance > BEAM_REACH || dx * c + dy * s < 0) continue;
    const ux = dx / distance;
    const uy = dy / distance;
    const near = tree.r * 0.42;
    const far = near * (1 + BEAM_REACH / distance);
    const fx = tree.x + ux * BEAM_REACH;
    const fy = tree.y + uy * BEAM_REACH;
    light.moveTo(tree.x - uy * near, tree.y + ux * near);
    light.lineTo(tree.x + uy * near, tree.y - ux * near);
    light.lineTo(fx + uy * far, fy - ux * far);
    light.lineTo(fx - uy * far, fy + ux * far);
    light.closePath();
  }
  light.fillStyle = 'rgba(0, 0, 0, 0.82)';
  light.fill();

  light.globalCompositeOperation = 'lighter';
  useCar(light, LIGHT_SCALE);
  light.globalAlpha = state.pedal < -0.05 ? 1 : 0.5;
  stamp(light, art.red, 0, 3.4, 13);
  light.globalAlpha = 0.35 * lamp;
  stamp(light, art.white, 0, -2.4, 9);
  light.globalAlpha = 1;
  light.setTransform(1, 0, 0, 1, 0, 0);
  light.fillStyle = view.moonlight;
  light.fillRect(0, 0, lightCanvas.width, lightCanvas.height);
}

function drawReflectors(ctx, nx, ny) {
  const c = Math.cos(pose.heading);
  const s = Math.sin(pose.heading);
  for (const post of stage.posts) {
    if (!inRange(post, BEAM_REACH)) continue;
    const dx = post.x - nx;
    const dy = post.y - ny;
    const level = Math.min(1, 5 * beam(dy * c - dx * s, dx * c + dy * s)) * lamp;
    if (level < 0.03) continue;
    ctx.globalAlpha = level;
    stamp(ctx, post.side < 0 ? art.white : art.red, post.x, post.y, 2.2);
  }
  ctx.globalAlpha = 1;
  acrossRoad(ctx, stage.finish, () => {
    for (const x of [-6.2, 6.2]) {
      stamp(ctx, art.white, x, 0, 5);
      stamp(ctx, art.white, x, 0, 1.4);
    }
  });
}

function drawSensors(ctx, t) {
  const { rays } = state;
  const ends = previous.rays;
  ctx.lineWidth = 0.08;
  ctx.strokeStyle = 'rgba(255, 238, 206, 0.36)';
  ctx.beginPath();
  for (let i = 0; i < rays.length; i += 2) {
    ctx.moveTo(pose.x, pose.y);
    ctx.lineTo(mix(ends[i], rays[i], t), mix(ends[i + 1], rays[i + 1], t));
  }
  ctx.stroke();
  // Large dots mark a detected road edge; small ones ran out of range.
  for (let i = 0; i < rays.length; i += 2) {
    const x = mix(ends[i], rays[i], t);
    const y = mix(ends[i + 1], rays[i + 1], t);
    const hit = Math.hypot(x - pose.x, y - pose.y) < SENSOR_RANGE - 0.1;
    ctx.beginPath();
    ctx.arc(x, y, hit ? 0.3 : 0.14, 0, TAU);
    ctx.fillStyle = hit ? '#fff0cf' : 'rgba(255, 238, 206, 0.6)';
    ctx.fill();
    if (hit) {
      ctx.strokeStyle = 'rgba(20, 16, 10, 0.8)';
      ctx.stroke();
    }
  }
}

function drawCar(ctx) {
  useCar(ctx, view.dpr);
  ctx.drawImage(art.shade, -2.2, -3.4, 4.4, 6.8);
  ctx.fillStyle = '#0a0c0d';
  for (const [x, y, turn] of [[-0.88, -1.3, state.wheel], [0.88, -1.3, state.wheel], [-0.88, 1.28, 0], [0.88, 1.28, 0]]) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(turn);
    ctx.fillRect(-0.14, -0.35, 0.28, 0.7);
    ctx.restore();
  }
  ctx.drawImage(art.car, -1.3, -2.5, 2.6, 5);

  ctx.globalCompositeOperation = 'lighter';
  const braking = state.pedal < -0.05;
  for (const side of [-1, 1]) {
    ctx.globalAlpha = lamp;
    stamp(ctx, art.white, side * 0.64, -2.02, 1.7);
    stamp(ctx, art.white, side * 0.24, -2.1, 0.9);
    ctx.globalAlpha = braking ? 1 : 0.6;
    stamp(ctx, art.red, side * 0.67, 2.04, braking ? 2.4 : 1.2);
  }
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = 'source-over';
}

function drawStage(t) {
  const { ctx, canvas, dpr } = view;
  const nx = pose.x + NOSE * Math.cos(pose.heading);
  const ny = pose.y + NOSE * Math.sin(pose.heading);
  const { range } = camera;
  const visible = stage.trees.filter((tree) => inRange(tree, range));

  // The scene as if by daylight...
  useWorld(ctx, dpr);
  ctx.fillStyle = art.ground;
  ctx.fillRect(pose.x - range, pose.y - range, 2 * range, 2 * range);
  drawRoad(ctx);
  drawTracks(ctx);
  ctx.fillStyle = '#e9e4d8';
  for (const post of stage.posts) {
    if (inRange(post, range)) ctx.fillRect(post.x - 0.11, post.y - 0.11, 0.22, 0.22);
  }
  drawDust(ctx, t);
  for (const tree of visible) stamp(ctx, tree.sprite, tree.x, tree.y, tree.r * 2);

  // ...multiplied by the light that actually reaches it.
  drawLight(nx, ny, visible);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = 'multiply';
  ctx.drawImage(lightCanvas, 0, 0, canvas.width, canvas.height);

  ctx.globalCompositeOperation = 'lighter';
  useCar(ctx, dpr);
  ctx.globalAlpha = 0.1 * lamp;
  ctx.drawImage(art.beam, -BEAM_HALF, -NOSE - BEAM_REACH, 2 * BEAM_HALF, BEAM_REACH);
  ctx.globalAlpha = 1;
  useWorld(ctx, dpr);
  drawReflectors(ctx, nx, ny);
  ctx.globalCompositeOperation = 'source-over';

  drawSensors(ctx, t);
  drawCar(ctx);
}

// The map stays exactly as captured while the car marker drives away from the capture point.
function drawMap() {
  const { ctx, width, height, dpr } = chart;
  const { map } = state;
  const x0 = width / 2;
  const y0 = height - 20;
  let scale = (y0 - 10) / MAP_RANGE;
  for (let i = 0; i < map.length; i += 2) scale = Math.min(scale, (width / 2 - 10) / Math.max(1, Math.abs(map[i])));

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = chartFont;
  ctx.textAlign = 'right';
  ctx.lineWidth = 1;
  for (const distance of [50, 100]) {
    const r = distance * scale;
    ctx.strokeStyle = 'rgba(166, 200, 238, 0.16)';
    ctx.beginPath();
    ctx.arc(x0, y0, r, -Math.PI, 0);
    ctx.stroke();
    ctx.fillStyle = '#9aa6a8';
    ctx.fillText(`${distance} m`, x0 - r * 0.46, y0 - r * 0.89 - 5);
  }

  ctx.beginPath();
  for (let i = 0; i < map.length; i += 2) ctx.lineTo(x0 + map[i] * scale, y0 - map[i + 1] * scale);
  ctx.lineWidth = ROAD_WIDTH * scale;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = 'rgba(166, 200, 238, 0.14)';
  ctx.stroke();
  ctx.fillStyle = '#a6c8ee';
  for (let i = 0; i < map.length; i += 2) {
    ctx.beginPath();
    ctx.arc(x0 + map[i] * scale, y0 - map[i + 1] * scale, clamp(scale * 1.1, 1.3, 2.6), 0, TAU);
    ctx.fill();
  }

  const c = Math.cos(anchor.heading);
  const s = Math.sin(anchor.heading);
  const dx = pose.x - anchor.x;
  const dy = pose.y - anchor.y;
  ctx.save();
  ctx.translate(x0 + (dy * c - dx * s) * scale, y0 - (dx * c + dy * s) * scale);
  ctx.rotate(pose.heading - anchor.heading);
  const sight = SENSOR_RANGE * scale;
  const fan = (75 * Math.PI) / 180;
  const shine = ctx.createRadialGradient(0, 0, 0, 0, 0, sight);
  shine.addColorStop(0, 'rgba(255, 214, 138, 0.75)');
  shine.addColorStop(1, 'rgba(255, 214, 138, 0.18)');
  ctx.fillStyle = shine;
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.arc(0, 0, sight, -Math.PI / 2 - fan, -Math.PI / 2 + fan);
  ctx.closePath();
  ctx.fill();
  quad(ctx, '#ffd68a', 0, -7, 5, 6, 0, 3.5, -5, 6);
  ctx.restore();
}

function showBits(el, symbol) {
  const { bits } = config;
  const text = !bits ? 'Off' : symbol < 0 ? '-'.repeat(bits) : symbol.toString(2).padStart(bits, '0');
  if (el.textContent === text) return;
  const cells = bits ? [...text] : [text];
  el.replaceChildren(...cells.map((cell) => {
    const span = document.createElement('span');
    span.textContent = cell;
    span.className = { 0: 'zero', '-': 'none', Off: 'off' }[cell] ?? '';
    return span;
  }));
}

function drawReadouts() {
  setText($('speed'), String(mph(Math.abs(state.speed))));
  setText($('time'), `${(state.tick * TICK).toFixed(1)} s`);
  setText($('distance'), `${Math.round(state.progress)} of ${Math.round(state.length)} m`);
  $('steer').style.transform = `scaleX(${state.steer})`;
  $('pedal').style.transform = `scaleX(${state.pedal})`;
  $('pedal').classList.toggle('braking', state.pedal < 0);
  $('progress').style.transform = `scaleX(${clamp(state.progress / state.length, 0, 1)})`;

  setText($('snapshot'), `Frozen at ${(state.mapTick * TICK).toFixed(1)} s, ${mph(state.mapSpeed)} MPH`);
  showBits($('sent'), state.sent);
  showBits($('got'), state.symbol);
  setText($('age'), !config.bits ? 'Radio is off'
    : state.age < 0 ? 'Nothing received yet'
    : `Based on the road ${state.age.toFixed(1)} s ago`);

  // At most one packet is in flight: delay never exceeds the 400 ms between snapshots.
  const flight = (state.tick + (phase === 'ended' ? 0 : clock / TICK) - state.mapTick) / (config.delay * TICKS_PER_MS);
  const flying = state.sent >= 0 && config.delay > 0 && flight < 1;
  $('packet').style.opacity = flying ? 1 : 0;
  if (flying) $('packet').style.transform = `translateX(${flight * 100}%)`;
}

function draw(dt) {
  const t = aim(dt);
  drawStage(t);
  drawMap();
  drawReadouts();
}

/* Frame loop: runs only while something moves */

let pending = 0;
let last = 0;

function schedule() {
  pending ||= requestAnimationFrame(frame);
}

function frame(now) {
  pending = 0;
  const dt = last ? Math.min((now - last) / 1000, 0.1) : 0;
  if (phase === 'running') clock += dt;
  while (phase === 'running' && clock >= TICK) {
    clock -= TICK;
    step();
  }
  lamp = Math.min(1, lamp + dt / 0.7);
  draw(dt);
  const moving = phase === 'running' || lamp < 1;
  last = moving ? now : 0;
  if (moving) schedule();
}

/* Controls */

function syncControls() {
  for (const [name, value] of Object.entries({ bits: config.bits, delay: config.delay, driver })) {
    app.querySelector(`input[name="${name}"][value="${value}"]`).checked = true;
  }
  $('seed').value = config.seed;
  $('mirror').setAttribute('aria-pressed', config.mirror);
  $('delay-set').disabled = config.bits === 0;
  $('bits-note').textContent = BITS_NOTE[config.bits];
  $('wire').style.setProperty('--reach', config.bits ? config.delay / 400 : 0);
}

function bindControls() {
  const click = (id, action) => $(id).addEventListener('click', action);
  // Buttons on the cards vanish once used, so hand focus to the matching permanent one.
  const fromCard = (id, action) => click(id, () => {
    action();
    $('play').focus({ preventScroll: true });
  });

  click('play', toggle);
  click('restart', restart);
  click('fresh', newStage);
  click('mirror', () => configure({ mirror: !config.mirror }));
  fromCard('start', restart);
  fromCard('again', restart);
  fromCard('next', newStage);
  fromCard('takeover', () => {
    setDriver('manual');
    restart();
  });

  app.addEventListener('change', ({ target }) => {
    if (target.name === 'bits' || target.name === 'delay') configure({ [target.name]: Number(target.value) });
    if (target.name === 'driver') setDriver(target.value);
  });

  const seed = $('seed');
  seed.addEventListener('change', () => {
    const text = seed.value.trim();
    if (/^\d+$/.test(text)) configure({ seed: Math.min(Number(text), 0xffffffff) });
    else seed.value = config.seed;
  });
  seed.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') seed.blur();
  });

  addEventListener('keydown', (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey || event.target === seed) return;
    const action = DRIVE_KEYS[event.code];
    if (action && driver === 'manual' && phase === 'running') {
      event.preventDefault(); // arrows would otherwise scroll or change a focused option
      held[action] = true;
      return;
    }
    if (event.repeat) return;
    const key = event.key.toLowerCase();
    if (key === ' ' && !event.target.closest('button')) {
      event.preventDefault();
      toggle();
    } else if (key === 'r') restart();
    else if (key === 'n') newStage();
    else if (key === 'm') configure({ mirror: !config.mirror });
  });
  addEventListener('keyup', (event) => {
    const action = DRIVE_KEYS[event.code];
    if (action) held[action] = false;
  });
  addEventListener('blur', () => {
    for (const action of Object.keys(held)) held[action] = false;
  });

  for (const pad of app.querySelectorAll('[data-hold]')) {
    const action = pad.dataset.hold;
    pad.addEventListener('pointerdown', (event) => {
      pad.setPointerCapture(event.pointerId);
      held[action] = true;
    });
    pad.addEventListener('lostpointercapture', () => { held[action] = false; });
    pad.addEventListener('contextmenu', (event) => event.preventDefault());
  }
}

const controls = app.querySelectorAll('button, input');
for (const control of controls) control.disabled = true;
try {
  sim = await createSim();
} catch (error) {
  app.dataset.phase = 'failed';
  $('note').textContent = `The simulator did not load: ${error.message}`;
  throw error;
}
for (const control of controls) control.disabled = false;

measure();
reset();
setPhase('ready');
syncControls();
bindControls();
const resized = new ResizeObserver(() => {
  measure();
  draw(0);
});
resized.observe(view.canvas);
resized.observe(chart.canvas);
schedule();
