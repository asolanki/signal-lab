// Plays back trajectories recorded by hairpin_trace.py. No driving happens here.
const colors = { solo: '#c3cfd0', radio: '#97f5cf', edited: '#ff815a' };
// World metres shown: forward along the opening straight, then to the right.
const view = { left: -6, right: 250, top: -9, bottom: 64 };
const lerp = (a, b, t) => a + (b - a) * t;
const STRIP = 74;  // px for the optional steering trace

function setup(figure, { hz, halfWidth, road }, { ticks, cars }) {
  figure.insertAdjacentHTML('afterbegin', `
    <canvas role="img" aria-label="Top-down replay of ${cars.map(car => car.label).join(', ')} approaching the same hairpin."></canvas>
    <div class="rp-controls">
      <button type="button">Play</button>
      <input type="range" min="0" max="${ticks - 1}" step="any" aria-label="Replay time">
      <output></output>
    </div>
    <table>
      <thead><tr><th scope="col">Car</th><th scope="col">Speed</th><th scope="col">Pedal</th><th scope="col">Bit</th><th scope="col">Result</th></tr></thead>
      <tbody>${cars.map(car => `<tr><th scope="row"><i style="background:${colors[car.id]}"></i>${car.label}</th><td></td><td></td><td></td><td>${car.outcome === 'finished' ? `${car.seconds.toFixed(2)} s` : 'Off road'}</td></tr>`).join('')}</tbody>
    </table>`);
  const canvas = figure.querySelector('canvas'), ctx = canvas.getContext('2d');
  const button = figure.querySelector('button'), slider = figure.querySelector('input');
  const clock = figure.querySelector('output'), rows = figure.querySelectorAll('tbody tr');
  // First delivered zero after a one: the warning reaching the car.
  const warnings = cars.map(({ path }) => path.findIndex((row, i) => i && row[5] === 0 && path[i - 1][5] === 1));
  const strip = 'steering' in figure.dataset ? STRIP : 0;
  let position = ticks - 1, playing = false, last = 0, scale = 1;

  const point = ([x, y]) => [(-y - view.left) * scale, (x - view.top) * scale];
  function trace(points) {
    ctx.beginPath();
    for (const p of points) ctx.lineTo(...point(p));
    ctx.stroke();
  }

  function drawCar({ id, path, outcome }, warning) {
    const i = Math.min(Math.floor(position), path.length - 1);
    const a = path[i], b = path[Math.min(i + 1, path.length - 1)], t = Math.min(position - i, 1);
    const now = a.map((value, k) => lerp(value, b[k], t));
    ctx.strokeStyle = ctx.fillStyle = colors[id];
    ctx.lineWidth = 2;
    trace([...path.slice(0, i + 1), now]);
    if (warning > 0 && position >= warning) {
      ctx.beginPath();
      ctx.arc(...point(path[warning]), 5, 0, 7);
      ctx.stroke();
    }
    const [x, y] = point(now);
    ctx.save();
    ctx.translate(x, y);
    if (outcome === 'offroad' && position >= path.length - 1) {
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(-6, -6); ctx.lineTo(6, 6); ctx.moveTo(6, -6); ctx.lineTo(-6, 6);
      ctx.stroke();
    } else {
      const size = Math.max(6, 2.6 * scale);
      ctx.rotate(now[2]);
      ctx.beginPath();
      ctx.moveTo(size, 0); ctx.lineTo(-size, -size * .62); ctx.lineTo(-size, size * .62);
      ctx.closePath();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#111617';
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawSteering() {
    const top = (view.bottom - view.top) * scale, width = canvas.clientWidth;
    const middle = top + 20 + (strip - 20) / 2, reach = (strip - 24) / 2;
    ctx.fillStyle = '#afc0c1';
    ctx.font = '12px ui-monospace, Consolas, monospace';
    ctx.fillText('Steering angle over time', 8, top + 12);
    ctx.strokeStyle = '#354245';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, middle); ctx.lineTo(width, middle);
    ctx.stroke();
    ctx.lineWidth = 1.5;
    for (const { id, path } of cars) {
      ctx.strokeStyle = colors[id];
      ctx.beginPath();
      for (let i = 0; i < path.length && i <= position; i++) {
        ctx.lineTo(i / (ticks - 1) * width, middle + path[i][6] * reach);
      }
      ctx.stroke();
    }
  }

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, canvas.clientWidth, (view.bottom - view.top) * scale);
    ctx.clip();
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#3d4a4c';
    ctx.lineWidth = 2 * halfWidth * scale;
    trace(road);
    ctx.strokeStyle = '#ffffff55';
    ctx.lineWidth = 1;
    ctx.setLineDash([6, 7]);
    trace(road);
    ctx.setLineDash([]);
    cars.forEach((car, i) => drawCar(car, warnings[i]));
    ctx.restore();
    if (strip) drawSteering();
    cars.forEach(({ path, outcome }, i) => {
      const [, speed, pedal, bit] = rows[i].children;
      const crashed = outcome === 'offroad' && position >= path.length - 1;
      const row = path[Math.min(Math.floor(position), path.length - 1)];
      speed.textContent = crashed ? '—' : `${Math.round(row[3])} mph`;
      pedal.textContent = crashed ? '—' : `${row[4] < 0 ? 'Brake' : 'Gas'} ${Math.round(Math.abs(row[4]) * 100)}%`;
      bit.textContent = crashed || row[5] < 0 ? '—' : row[5];
    });
    slider.value = position;
    clock.textContent = `${(position / hz).toFixed(1)} s`;
    slider.setAttribute('aria-valuetext', clock.textContent);
  }

  function play(on) {
    playing = on;
    button.textContent = on ? 'Pause' : 'Play';
    if (!on) return;
    if (position >= ticks - 1) position = 0;
    last = performance.now();
    requestAnimationFrame(frame);
  }
  function frame(now) {
    if (!playing) return;
    position = Math.min(position + Math.max(0, now - last) * hz / 1000, ticks - 1);
    last = now;
    draw();
    if (position >= ticks - 1) play(false);
    else requestAnimationFrame(frame);
  }

  button.onclick = () => play(!playing);
  slider.oninput = () => {
    play(false);
    position = slider.valueAsNumber;
    draw();
  };
  let drawn = 0;
  // Resizing the canvas changes the figure's height, so wait a frame.
  new ResizeObserver(() => requestAnimationFrame(() => {
    const width = canvas.clientWidth, ratio = devicePixelRatio;
    if (width === drawn) return;
    drawn = width;
    scale = width / (view.right - view.left);
    canvas.width = Math.round(width * ratio);
    const height = (view.bottom - view.top) * scale + strip;
    canvas.style.height = `${height}px`;
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    draw();
  })).observe(figure);
}

const response = await fetch('./hairpin.json');
if (!response.ok) throw new Error(`Hairpin replay: HTTP ${response.status}`);
const data = await response.json();
for (const figure of document.querySelectorAll('.replay')) setup(figure, data, data.scenes[figure.dataset.scene]);
