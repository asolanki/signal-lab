import { createSim, mph } from './sim.js';
import { driveStage } from './policy.js';

const $ = id => document.getElementById(id);
const pad = value => String(value).padStart(2, '0');
const clamp = (x, min, max) => Math.max(min, Math.min(max, x));
const seconds = ticks => `${Math.floor(ticks / 1200)}:${(ticks / 20 % 60).toFixed(2).padStart(5, '0')}`;
const cameras = ['Chase', 'Hood', 'Drone', 'Front'];
const rates = [1, 2, .25, .5];
const view = { camera: cameras[0], sensors: false, orbit: 0, tilt: 0, distance: 1 };
const canvas = $('view');
const timeline = $('seek');
const hud = document.body;
const sensors = ['L 75°', 'L 35°', 'L 15°', 'Ahead', 'R 15°', 'R 35°', 'R 75°', 'Speed', 'Slip', 'Yaw', 'Wheel'];
const signed = n => (n >= 0 ? '+' : '−') + Math.abs(n).toFixed(3);
let showControls;
let scene, model, sim, frames, stage, position = 0, speed = 1, playing = false;
let lastTime = 0, dirty = true, drag, moved;

function telemetry(layers) {
  const head = layers.at(-1);
  const direct = layers.length === 1;
  const names = direct ? sensors : head.w[0].map((_, i) => `Unit ${i + 1}`);
  const widths = [sensors.length, ...layers.map(l => l.b.length)];
  $('architecture').textContent = widths.join(' → ');
  const count = layers.reduce((n, l, i) => n + (widths[i] + 1) * l.b.length, 0);
  $('parameters').textContent = model.cutoff !== undefined ? '11 learned numbers' : `${count} parameters`;
  $('source').textContent = direct ? 'Sensor' : 'Hidden';

  const bars = [...names, 'Bias'].map(name => {
    const label = document.createElement('span');
    label.textContent = name;
    $('contributions').append(label);
    return head.b.map(() => {
      const track = document.createElement('i');
      const bar = document.createElement('b');
      track.append(bar);
      $('contributions').append(track);
      return bar;
    });
  });
  const scale = Math.max(...head.w.flat().map(Math.abs), ...head.b.map(Math.abs)) || 1;
  let previous;
  return frame => {
    if (frame === previous) return;
    previous = frame;
    bars.forEach((pair, i) => pair.forEach((bar, j) => {
      const bias = i === frame.features.length;
      const value = bias ? head.b[j] : frame.features[i] * head.w[j][i];
      bar.style.transform = `scaleX(${clamp(value / scale, -1, 1)})`;
      bar.style.background = value >= 0 ? '#92efcb' : '#ff6740';
      bar.parentElement.title = bias ? signed(value) :
        `${signed(frame.features[i])} × ${signed(head.w[j][i])} = ${signed(value)}`;
    }));
    $('steering').textContent = signed(frame.steer);
    $('pedal').textContent = signed(frame.pedal);
  };
}

function route(road) {
  const ctx = $('map').getContext('2d');
  const path = new Path2D();
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i <= 1200; i += 2) {
    x0 = Math.min(x0, road[i]); x1 = Math.max(x1, road[i]);
    z0 = Math.min(z0, road[i+1]); z1 = Math.max(z1, road[i+1]);
  }
  const scale = Math.min(368 / Math.max(1, x1-x0), 228 / (z1-z0));
  const x = v => (v-x0) * scale + 36, y = v => 264 - (z1-v) * scale;
  for (let i = 0; i <= 1200; i += 2) path.lineTo(x(road[i]),y(road[i+1]));
  ctx.lineWidth = 8;
  ctx.lineCap = ctx.lineJoin = 'round';
  return s => {
    ctx.clearRect(0,0,440,300);
    ctx.strokeStyle = '#ffffffdc';
    ctx.stroke(path);
    if (model.cutoff !== undefined) {
      // Show the packet as captured, not a moving prediction from the current pose.
      const a = frames[s.mapTick];
      const c = Math.cos(a.heading), d = Math.sin(a.heading);
      const fx = a.x + a.forward*c, fy = a.y + a.forward*d;
      const wx = fx - a.right*d, wy = fy + a.right*c;
      ctx.save();
      ctx.strokeStyle = ctx.fillStyle = '#93efd2';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(x(a.x), y(a.y));
      ctx.lineTo(x(fx), y(fy));
      ctx.stroke();
      ctx.setLineDash([5, 7]);
      ctx.beginPath();
      ctx.moveTo(x(fx), y(fy));
      ctx.lineTo(x(wx), y(wy));
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x(wx), y(wy), 10, 0, Math.PI*2);
      ctx.fill();
      ctx.restore();
    }
    ctx.fillStyle = '#fff';
    ctx.fillRect(x(road[1200])-9,y(road[1201])-9,18,18);
    ctx.save();
    ctx.translate(x(s.x), y(s.y));
    ctx.rotate(s.heading);
    ctx.beginPath();
    ctx.moveTo(20,0); ctx.lineTo(-13,13); ctx.lineTo(-6,0); ctx.lineTo(-13,-13); ctx.closePath();
    ctx.strokeStyle = '#211916'; ctx.lineWidth = 5; ctx.stroke();
    ctx.fillStyle = '#ff5833'; ctx.fill();
    ctx.restore();
  };
}
let drawMap;
function render() {
  const s = frames[Math.floor(position)];
  scene.draw(frames, position, view, playing);
  drawMap(s);
  if (model.cutoff !== undefined) {
    $('projection').textContent = `Y ${s.forward.toFixed(2)} m ${s.sent ? '≥' : '<'} ${(140*model.cutoff).toFixed(2)} m`;
    $('sent').textContent = s.sent;
    $('received').textContent = s.symbol < 0 ? '—' : s.symbol;
  }
  timeline.value = position;
  timeline.style.setProperty('--pct', `${position / timeline.max * 100}%`);
  timeline.setAttribute('aria-valuetext', seconds(position));
  $('clock').textContent = seconds(position);
  $('meters').textContent = `${Math.min(600, Math.round(s.progress))} m`;
  $('velocity').textContent = mph(Math.hypot(s.speed, s.lateral));
  $('gas').style.transform = `scaleX(${Math.max(0,s.pedal)})`;
  $('brake').style.transform = `scaleX(${Math.max(0,-s.pedal)})`;
  if (!$('instruments').hidden) showControls(s);
  dirty = false;
}
function animate(now) {
  if (playing) {
    // The first frame timestamp can precede the play click in the same refresh.
    const dt = clamp(now - lastTime, 0, 250);
    lastTime = Math.max(now, lastTime);
    position = Math.min(frames.length - 1, position + dt * speed / 50);
    if (position === frames.length - 1) play(false);
    dirty = true;
  }
  if (dirty) render();
  requestAnimationFrame(animate);
}
function play(run) {
  const end = frames.at(-1);
  if (run && position >= end.tick) position = 0;
  lastTime = performance.now();
  playing = run;
  dirty = true;
  const ended = position >= end.tick;
  hud.dataset.phase = run ? 'playing' : ended ? 'ended' : 'paused';
  $('play').setAttribute('aria-label', run ? 'Pause' : ended ? 'Replay' : 'Play');
  $('outcome').hidden = !ended;
  if (ended) {
    $('result-meta').textContent = `Stage ${pad(stage+1)}  /  ${seconds(end.tick)}  /  ${Math.min(600,Math.round(end.progress))} m`;
    $('result-title').textContent = { finished: 'Stage complete', offroad: 'Off road', timeout: 'Time limit', stalled: 'Stalled' }[end.status];
  }
}
function resetView() {
  view.distance = 1;
  view.tilt = view.orbit = 0;
  dirty = true;
}
function loadStage(index) {
  const seed = model.stages[index].seed;
  frames = driveStage(sim, model, seed, $('brakes').checked);
  if (stage !== index) {
    scene.load(frames[0].road, seed);
    drawMap = route(frames[0].road);
    stage = index;
    resetView();
  }
  $('stage-name').textContent = `Stage ${pad(index + 1)}`;
  $('cut').hidden = $('brakes').checked;
  timeline.max = frames.length - 1;
  $('duration').textContent = seconds(frames.length - 1);
  position = 0;
  play(false);
}
function bind() {
  const toggle = () => play(!playing);
  const seek = tick => { position = clamp(tick, 0, frames.length - 1); play(false); };
  $('play').onclick = toggle;
  $('restart').onclick = () => { resetView(); seek(0); };
  $('next').onclick = () => { loadStage((stage+1) % model.stages.length); play(true); };
  timeline.oninput = () => seek(Number(timeline.value));
  $('rate').onclick = () => {
    speed = rates[(rates.indexOf(speed) + 1) % rates.length];
    $('rate').textContent = `${speed}×`;
  };
  $('camera').onclick = () => {
    view.camera = cameras[(cameras.indexOf(view.camera)+1) % cameras.length];
    $('camera').querySelector('span').textContent = view.camera;
    resetView();
  };
  const instruments = () => {
    view.sensors = !$('instruments').hidden && $('rays').checked && !hud.classList.contains('clean');
    dirty = true;
  };
  $('telemetry').onclick = () => {
    $('instruments').hidden = !$('instruments').hidden;
    $('telemetry').setAttribute('aria-pressed', !$('instruments').hidden);
    instruments();
  };
  $('rays').onchange = instruments;
  $('brakes').onchange = () => loadStage(stage);
  $('clean').onclick = () => { hud.classList.toggle('clean'); instruments(); };
  if (!document.fullscreenEnabled) $('full').hidden = true;
  $('full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();

  const dialog = $('stages');
  for (const [index, result] of model.stages.entries()) {
    const button = document.createElement('button');
    button.dataset.status = result.status;
    const label = result.status === 'finished' ? '<i>Finish</i>' : '<i class="out">Off road</i>';
    button.innerHTML = `<b>${pad(index+1)}</b>${label}<span>${seconds(result.ticks)}</span>`;
    button.onclick = () => { dialog.close(); loadStage(index); };
    $('choices').append(button);
  }
  $('choose').onclick = () => {
    play(false);
    Array.from($('choices').children).forEach((button,i) => button.setAttribute('aria-current', i===stage));
    dialog.showModal();
  };
  $('close').onclick = () => dialog.close();
  dialog.onclick = event => {
    if (event.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) dialog.close();
  };
  const filters = document.querySelectorAll('[data-filter]');
  filters.forEach(filter => {
    if (filter.dataset.filter !== 'all' && !model.stages.some(s => s.status === filter.dataset.filter)) {
      filter.disabled = true;
    }
    filter.onclick = () => {
      const value = filter.dataset.filter;
      filters.forEach(b => b.setAttribute('aria-pressed', b === filter));
      for (const b of $('choices').children) b.hidden = value !== 'all' && b.dataset.status !== value;
      $('choices').scrollTop = 0;
    };
  });
  canvas.onpointerdown = e => {
    canvas.setPointerCapture(e.pointerId);
    drag = [e.clientX, e.clientY, view.orbit, view.tilt];
    moved = false;
  };
  canvas.onpointermove = e => {
    if (!drag || view.camera === 'Hood') return;
    const dx = e.clientX - drag[0], dy = e.clientY - drag[1];
    moved ||= Math.abs(dx) + Math.abs(dy) > 3;
    if (moved) {
      view.orbit = drag[2] - dx * .008;
      view.tilt = clamp(drag[3] + dy * .005, -1.4, 1.4);
      dirty = true;
    }
  };
  canvas.onpointercancel = () => { drag = null; };
  canvas.onpointerup = () => {
    if (!moved && drag) {
      if (hud.classList.contains('clean')) $('clean').click();
      else toggle();
    }
    drag = null;
  };
  canvas.onwheel = e => {
    view.distance = clamp(view.distance * Math.exp(e.deltaY * .001), .67, 1.65);
    dirty = true;
  };
  window.addEventListener('keydown', e => {
    if (dialog.open || e.altKey || e.ctrlKey || e.metaKey) return;
    const controls = { Space:'play', KeyC:'camera', KeyH:'clean', KeyF:'full', KeyT:'telemetry', KeyR:'restart', KeyN:'next' };
    if (controls[e.code]) {
      e.preventDefault();
      if (!e.repeat) $(controls[e.code]).click();
    } else if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') {
      e.preventDefault();
      seek(Math.round(position) + (e.code === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 20 : 1));
    }
  });
  window.addEventListener('resize', () => { scene.resize(); dirty = true; });
  document.addEventListener('visibilitychange', () => { if (document.hidden && playing) play(false); });
}

async function boot() {
  const { createStage } = await import('./stage.js');
  const params = new URL(location.href).searchParams;
  const asset = params.get('driver') === 'y' ? 'forward' : 'driver';
  [scene, sim, model] = await Promise.all([
    createStage(canvas, () => { dirty = true; }), createSim(), fetch(`./alpine/${asset}.json`).then(r => r.json()),
  ]);
  if (model.cutoff !== undefined) {
    sensors.push('Radio 0', 'Radio 1');
    $('navigator').hidden = false;
    $('badge').textContent = '1 bit/s';
  } else $('badge').textContent = `PPO ${model.update}`;
  showControls = telemetry(model.layers);
  const initial = Number(params.get('stage')) - 1;
  loadStage(model.stages[initial] ? initial : 0);
  bind();
  render();
  $('load').hidden = true;
  requestAnimationFrame(animate);
}
boot().catch(error => {
  $('message').textContent = `Stage unavailable: ${error.message}. Use a WebGL 2 browser and serve with make rally.`;
  console.error(error);
});
