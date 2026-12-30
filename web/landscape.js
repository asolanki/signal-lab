const figure = document.getElementById('landscape');
const number = value => String(+value.toPrecision(10)).replace('-', '−');
const time = value => value == null ? 'No finishes' : `${value.toFixed(2)} s`;
const position = (index, count) => `${100 * (index + .5) / count}%`;

// The two ramps have independent domains: a DNF penalty must not wash out
// the time differences between settings that finished every road.
function ramp(container, label, min, max, start, end, format) {
  if (min > max) return;
  const constant = min === max;
  const color = t => `rgb(${start.map((v, i) => Math.round(v + t * (end[i] - v))).join(',')})`;
  const key = document.createElement('div');
  key.innerHTML = `<span>${label}</span><i></i><span>${format(min)}</span><span>${constant ? '' : format(max)}</span>`;
  key.querySelector('i').style.background = constant ? color(0) : `linear-gradient(to right, ${color(0)}, ${color(1)})`;
  container.append(key);
  return value => color(constant ? 0 : (value - min) / (max - min));
}

function paint(canvas, legend, cells) {
  let fastest = Infinity, slowest = -Infinity, fewest = Infinity, most = 0;
  let best = { score: Infinity };
  cells.forEach((row, y) => row.forEach(({ score, misses, seconds }, x) => {
    if (score < best.score) best = { x, y, score };
    if (misses) {
      fewest = Math.min(fewest, misses);
      most = Math.max(most, misses);
    } else {
      fastest = Math.min(fastest, seconds);
      slowest = Math.max(slowest, seconds);
    }
  }));
  const pace = ramp(legend, 'No DNFs · mean time', fastest, slowest, [154, 255, 206], [33, 78, 110], time);
  const risk = ramp(legend, 'DNF count', fewest, most, [255, 175, 90], [161, 38, 48], number);
  canvas.width = cells[0].length;
  canvas.height = cells.length;
  const ctx = canvas.getContext('2d');
  cells.forEach((row, y) => row.forEach(({ seconds, misses }, x) => {
    ctx.fillStyle = misses ? risk(misses) : pace(seconds);
    ctx.fillRect(x, cells.length - 1 - y, 1, 1);
  }));
  return best;
}

function ticks(axis, values, side) {
  for (let i = 0; i <= 4; i++) {
    const index = Math.round(i * (values.length - 1) / 4);
    const tick = document.createElement('span');
    tick.style[side] = position(index, values.length);
    tick.textContent = number(values[index]);
    axis.append(tick);
  }
}

function render({ thresholds, gains, roads, dnf, base, selected, cells }) {
  const nx = thresholds.length, ny = gains.length;
  const metrics = ({ score, seconds, misses }) =>
    `<td>${time(score)}</td><td>${time(seconds)}</td><td>${misses}</td>`;
  const coord = (threshold, gain) => `${number(threshold)} m / ${number(gain)}`;
  figure.innerHTML = `
    <figcaption>Reward landscape <span>${nx} × ${ny} settings · ${roads} roads</span></figcaption>
    <div class="ls-legend"></div>
    <div class="ls-axes" aria-hidden="true">
      <div>Pedal gain ↑</div>
      <div class="ls-map">
        <canvas></canvas>
        <div class="ls-x"></div><div class="ls-y"></div>
        <i class="ls-best"></i><i class="ls-trained"></i><div class="ls-cursor"></div>
      </div>
      <div>Chord cutoff (m) →</div>
    </div>
    <div class="ls-controls">
      <label>Chord cutoff <b></b><input type="range" min="0" max="${nx - 1}" aria-label="Chord cutoff in metres"></label>
      <label>Pedal gain <b></b><input type="range" min="0" max="${ny - 1}" aria-label="Pedal gain"></label>
    </div>
    <table aria-label="Sampled setting compared with the frozen actor">
      <thead><tr><th>Driver</th><th>Score ↓</th><th>Mean finish</th><th>DNFs</th></tr></thead>
      <tbody><tr aria-live="polite" aria-atomic="true"></tr><tr><th scope="row">Base</th>${metrics(base)}</tr></tbody>
    </table>
    <div class="ls-jumps">
      <button type="button"><i class="ls-trained"></i>Validation pick<span>${selected.gain === 0 ? 'radio off' : coord(selected.threshold, selected.gain)}</span></button>
      <button type="button"><i class="ls-best"></i>Grid best<span></span></button>
    </div>
    <p>Point, tap or use the sliders’ arrow keys to inspect a sample. Settings are cutoff / gain. <span class="ls-note"></span> The circle marks a lowest-score sample.</p>
    <p>Lower scores are better. Each DNF counts as ${dnf.toLocaleString('en-US')} s in the average score. Mean finish excludes DNFs.</p>`;

  const get = selector => figure.querySelector(selector);
  const map = get('.ls-map');
  const best = paint(get('canvas'), get('.ls-legend'), cells);
  ticks(get('.ls-x'), thresholds, 'left');
  ticks(get('.ls-y'), gains, 'bottom');
  const index = (values, value) => (value - values[0]) * (values.length - 1) / (values.at(-1) - values[0]);
  const tx = index(thresholds, selected.threshold), ty = index(gains, selected.gain);
  function place(element, x, y) {
    element.style.left = position(x, nx);
    element.style.bottom = position(y, ny);
  }
  const inside = tx >= 0 && tx <= nx - 1 && ty >= 0 && ty <= ny - 1;
  if (inside) place(get('.ls-trained'), tx, ty);
  else get('.ls-trained').remove();
  get('.ls-note').textContent = (inside ? 'The diamond marks the validation pick.' : 'The validation pick is outside the grid.')
    + (selected.gain === 0 ? ' A gain of 0 turns the radio off, so its cutoff has no effect.' : '')
    + ' Its button selects the nearest sample.';
  place(get('.ls-best'), best.x, best.y);
  const [trainedButton, bestButton] = figure.querySelectorAll('button');
  bestButton.querySelector('span').textContent = coord(thresholds[best.x], gains[best.y]);

  const [cutoff, gain] = figure.querySelectorAll('input');
  const cursor = get('.ls-cursor'), row = get('tbody tr');
  function update(input, i, value) {
    input.value = i;
    input.setAttribute('aria-valuetext', value);
    input.previousElementSibling.textContent = value;
  }
  let column, line;
  function inspect(x, y) {
    x = Math.max(0, Math.min(nx - 1, Math.round(x)));
    y = Math.max(0, Math.min(ny - 1, Math.round(y)));
    if (column === x && line === y) return;
    column = x;
    line = y;
    cursor.style.setProperty('--x', position(x, nx));
    cursor.style.setProperty('--y', position(y, ny));
    update(cutoff, x, `${number(thresholds[x])} m`);
    update(gain, y, number(gains[y]));
    row.innerHTML = `<th scope="row">Sample</th>${metrics(cells[y][x])}`;
  }
  function point(event) {
    const rect = map.getBoundingClientRect();
    inspect(nx * (event.clientX - rect.left) / rect.width - .5,
      ny * (rect.bottom - event.clientY) / rect.height - .5);
  }
  map.addEventListener('pointermove', event => {
    if (event.pointerType === 'mouse') point(event);
  });
  map.addEventListener('click', point);
  cutoff.oninput = gain.oninput = () => inspect(cutoff.valueAsNumber, gain.valueAsNumber);
  trainedButton.onclick = () => inspect(tx, ty);
  bestButton.onclick = () => inspect(best.x, best.y);
  inspect(tx, ty);
}

async function load() {
  figure.setAttribute('aria-busy', 'true');
  figure.textContent = 'Loading reward landscape…';
  try {
    const response = await fetch('./landscape.json');
    if (!response.ok) throw new Error(`Landscape: HTTP ${response.status}`);
    render(await response.json());
  } catch (error) {
    figure.textContent = 'The reward landscape could not be loaded.';
    console.error(error);
  } finally {
    figure.removeAttribute('aria-busy');
  }
}
load();
