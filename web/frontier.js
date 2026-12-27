const $ = id => document.getElementById(id);
const warm = new URLSearchParams(location.search).get('study') === 'handoff';
const networks = new Map([
  ['8', { id: 'solo', label: '8', role: 'Solo driver' }],
  ['8+8', { id: 'pair', label: '8+8', role: 'Driver + sender' }],
  warm ? ['coin', { id: 'wide', label: '8+R', role: 'Random bit' }]
       : ['16', { id: 'wide', label: '16', role: 'Solo driver' }],
]);
let baseline;
const rewards = { base: '+10 / −5', strong: '+25 / −15' };
const TARGET = 99.9;
const inset = { left: 46, right: 46, top: 32, bottom: 24, floor: 10 };
const svg = $('plot');
const shown = new Set(networks.keys());
let roads, total, points;           // points with a finish, fastest first
let floor = 0, visible = [], bottom; // current view
let selected, hover, stack = [];     // stack: points drawn on the selected spot

const whole = value => value.toLocaleString('en-US');
const pace = point => `${point.seconds.toFixed(2)} s`;
const signed = value => `${value > 0 ? '+' : ''}${value}`.replace('-', '−');
// Round down: a driver just under 99.9% must not read as 99.90%.
const percent = ({ finished }) => finished === roads ? '100%' : `${(Math.floor(1e4 * finished / roads) / 100).toFixed(2)}%`;

function nice(raw) {
  const unit = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].find(m => m * unit >= raw * .999) * unit;
}
function ticks(lo, hi, step) {
  const first = Math.ceil(lo / step - 1e-6), last = Math.floor(hi / step + 1e-6);
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-6));
  return Array.from({ length: last - first + 1 }, (_, i) => [(first + i) * step, ((first + i) * step).toFixed(digits)]);
}

function draw() {
  const { width, height } = svg.getBoundingClientRect();
  const lowest = floor || Math.min(99, ...points.map(p => p.rate));
  const step = nice((100 - lowest) / 5);
  const base = floor || Math.floor(lowest / step) * step;
  // Fit pace to every network so toggling one never moves the axes.
  const inRange = points.filter(p => p.rate >= base);
  visible = inRange.filter(p => shown.has(p.arch));

  $('empty').hidden = visible.length > 0;
  $('empty').textContent = !shown.size ? 'Turn on a network to see its points.'
    : floor ? `None of the networks shown reached ${floor}%.`
    : 'No finishes measured for the networks shown.';
  const unfinished = total - points.length;
  $('count').textContent = [
    `${whole(roads)} roads per point`, `one miss = ${(100 / roads).toPrecision(2)}%`,
    `${visible.length} of ${total} points in view`, unfinished && `${unfinished} without a finish`,
  ].filter(Boolean).join(' · ');

  $('chart').innerHTML = inRange.length ? plot(inRange, base, step, width, height) : '';
  hover = undefined;
  if (!visible.includes(selected)) selected = undefined;
  stack = around(selected);
  mark();
}

function plot(inRange, base, step, width, height) {
  const slowest = Math.max(inRange.at(-1).seconds, baseline?.seconds ?? -Infinity);
  const fastest = Math.min(inRange[0].seconds, baseline?.seconds ?? Infinity);
  const pad = Math.max((slowest - fastest) * .04, .25);
  const lo = fastest - pad, hi = slowest + pad;
  const { left, top } = inset, right = width - inset.right;
  bottom = height - inset.bottom;
  const x = seconds => +(left + (seconds - lo) / (hi - lo) * (right - left)).toFixed(1);
  const y = rate => +(bottom - inset.floor - (rate - base) / (100 - base) * (bottom - inset.floor - top)).toFixed(1);
  for (const p of visible) { p.x = x(p.seconds); p.y = y(p.rate); }

  const out = [`<clipPath id="clip"><path d="M${left} 0H${right}V${bottom}H${left}Z"/></clipPath>`];
  for (const [rate, label] of ticks(base, 100, step)) {
    out.push(`<path class="grid" d="M${left} ${y(rate)}H${right}"/><text class="tick" x="${left - 8}" y="${y(rate)}" dy=".35em" text-anchor="end">${label}%</text>`);
  }
  for (const [seconds, label] of ticks(lo, hi, nice((hi - lo) / Math.max(3, Math.floor(width / 110))))) {
    out.push(`<path class="grid" d="M${x(seconds)} ${top}V${bottom}"/><text class="tick" x="${x(seconds)}" y="${bottom + 17}" text-anchor="middle">${label} s</text>`);
  }
  out.push(`<path class="target" d="M${left} ${y(TARGET)}H${right}"/><text class="target-label" x="${right + 6}" y="${y(TARGET)}" dy=".35em">${TARGET}%</text>`);

  if (baseline) {
    const bx = x(baseline.seconds);
    out.push(`<path class="parent-guide" d="M${bx} ${top}V${bottom}"/>`);
    if (baseline.rate >= base) out.push(`<circle cx="${bx}" cy="${y(baseline.rate)}" r="10" stroke="white" fill="none"/>`);
  }

  const symbol = (p, type, size) => {
    const { id } = networks.get(p.arch);
    return `<use href="#${id}" class="${id} ${type}" transform="translate(${p.x} ${p.y}) scale(${size})"/>`;
  };
  for (const p of visible) if (!p.frontier) out.push(symbol(p, 'behind', .75));
  const names = [];
  for (const [arch, { id }] of networks) {
    if (!shown.has(arch)) continue;
    // Keep points outside the range in the path; clipping shows where it continues.
    const edge = points.filter(p => p.frontier && p.arch === arch);
    const path = edge.map((p, i) => i ? `H${x(p.seconds)}V${y(p.rate)}` : `M${x(p.seconds)} ${y(p.rate)}`);
    if (edge.length) out.push(`<path class="${id} edge" clip-path="url(#clip)" d="${path.join('')}"/>`);
    const end = edge.at(-1);
    if (end?.rate >= base) names.push({ arch, id, x: end.x, y: end.y - 14 });
  }
  for (const p of visible) if (p.frontier) out.push(symbol(p, 'point', 1));
  // Label the reliable end of each line, side by side where the ends meet.
  names.sort((a, b) => a.x - b.x).forEach((name, i) => {
    for (const other of names.slice(0, i)) {
      if (Math.abs(name.y - other.y) < 18) name.x = Math.max(name.x, other.x + 34);
    }
    out.push(`<text class="${name.id} name" x="${name.x}" y="${name.y}">${networks.get(name.arch).label}</text>`);
  });
  return out.join('');
}

function around(point) {
  return point ? visible.filter(p => Math.hypot(p.x - point.x, p.y - point.y) <= 4) : [];
}
function nearest(x, y, reach) {
  let best, limit = reach;
  for (const p of visible) {
    // Frontier symbols are larger and drawn on top, so they win close calls.
    const distance = Math.hypot(p.x - x, p.y - y) - (p.frontier ? 4 : 0);
    if (distance < limit) { best = p; limit = distance; }
  }
  return best;
}

function mark() {
  const point = hover ?? selected;
  svg.classList.toggle('hit', Boolean(hover));
  $('hint').hidden = Boolean(point);
  $('pick').hidden = !point;
  if (!point) { $('focus').innerHTML = ''; return; }
  const rings = [...new Set([selected, hover])].filter(Boolean).map(p => `<circle class="ring" cx="${p.x}" cy="${p.y}" r="11"/>`);
  $('focus').innerHTML = `<path class="guide" d="M${inset.left} ${point.y}H${point.x}V${bottom}"/>${rings.join('')}`;

  const { id, role } = networks.get(point.arch);
  $('pick').className = id;
  $('pick-mark').setAttribute('href', `#${id}`);
  $('pick-arch').textContent = networks.get(point.arch).label;
  $('pick-role').textContent = role;
  $('pick-tag').textContent = point.frontier ? 'Frontier' : 'Behind';
  $('pick-tag').className = point.frontier ? 'on' : '';
  $('pick-rate').textContent = percent(point);
  $('pick-roads').textContent = `${whole(point.finished)} of ${whole(roads)} roads`;
  $('pick-pace').textContent = pace(point);
  $('pick-reward').textContent = rewards[point.reward];
  $('pick-seed').textContent = point.seed;
  $('pick-update').textContent = whole(point.update);
  $('pick-gain').textContent = `${point.gain}×`;
  $('pick-trim').textContent = signed(point.trim);
  const ones = $('pick-ones');
  const shuffled = $('pick-shuffle');
  ones.previousElementSibling.hidden = ones.hidden = !point.symbols;
  shuffled.previousElementSibling.hidden = shuffled.hidden = !point.shuffled;
  if (point.symbols) {
    const [zeros, bits] = point.symbols;
    ones.textContent = `${(100 * bits / (zeros + bits)).toFixed(1)}%`;
  }
  if (point.shuffled) shuffled.textContent = percent(point.shuffled);
  const choice = $('pick-choice');
  choice.previousElementSibling.hidden = choice.hidden = !warm || !point.targets.includes(.999);
  if (!choice.hidden) choice.textContent = point.fallback.includes(.999) ? 'Keep parent' : 'Use fine-tune';
  $('pager').hidden = point !== selected || stack.length < 2;
  $('place').textContent = `${stack.indexOf(selected) + 1} of ${stack.length} at this spot`;
}
function pick(point, spot = around(point)) {
  selected = point;
  stack = spot;
  mark();
  $('live').textContent = point ? [
    networks.get(point.arch).role, `${percent(point)} completion`, `${pace(point)} mean finish`,
    point.frontier ? 'on the frontier' : 'behind the frontier',
    stack.length > 1 && $('place').textContent,
  ].filter(Boolean).join(', ') : '';
}
function page(turn) {
  pick(stack[(stack.indexOf(selected) + turn + stack.length) % stack.length], stack);
}
function along(turn, every) {
  const line = visible.filter(p => p.arch === selected.arch && (every || p.frontier || p === selected));
  pick(line[line.indexOf(selected) + turn] ?? selected);
}
function across(turn) {
  const lines = [...networks.keys()].map(arch => visible.filter(p => p.frontier && p.arch === arch));
  let i = [...networks.keys()].indexOf(selected.arch);
  do i = (i + turn + lines.length) % lines.length; while (!lines[i].length);
  const gap = p => Math.abs(p.seconds - selected.seconds);
  pick(lines[i].reduce((best, p) => gap(p) < gap(best) ? p : best));
}

function list() {
  const rows = [...networks].filter(([arch]) => shown.has(arch)).flatMap(([arch, { id }]) =>
    points.filter(p => p.frontier && p.arch === arch).map(p =>
      `<tr><th scope="row" class="${id}">${networks.get(arch).label}</th>${[
        percent(p), `${whole(p.finished)} / ${whole(roads)}`, pace(p), rewards[p.reward],
        p.seed, whole(p.update), `${p.gain}×`, signed(p.trim),
      ].map(value => `<td>${value}</td>`).join('')}</tr>`));
  $('rows').innerHTML = rows.join('');
  $('data').hidden = !rows.length;
}

function bind() {
  for (const button of $('networks').querySelectorAll('button')) {
    const { arch } = button.dataset;
    const own = points.filter(p => p.arch === arch);
    const best = own.find(p => p.rate >= TARGET);
    button.querySelector('strong').textContent = best ? pace(best) : own.length ? 'Not reached' : 'No finishes';
    button.onclick = () => {
      const on = !shown.delete(arch);
      if (on) shown.add(arch);
      button.setAttribute('aria-pressed', on);
      draw();
      list();
    };
  }
  const ranges = [...$('zoom').querySelectorAll('button')];
  const zoom = value => {
    floor = value;
    for (const b of ranges) b.setAttribute('aria-pressed', Number(b.dataset.floor) === floor);
  };
  for (const b of ranges) b.onclick = () => { zoom(Number(b.dataset.floor)); draw(); };
  // Open on the useful range, unless that would leave a network out.
  zoom([...networks.keys()].every(arch => points.some(p => p.arch === arch && p.rate >= 90)) ? 90 : 0);

  svg.onpointermove = event => {
    if (event.pointerType === 'touch') return;
    const next = nearest(event.offsetX, event.offsetY, 18);
    if (next !== hover) { hover = next; mark(); }
  };
  svg.onpointerleave = () => { hover = undefined; mark(); };
  svg.onclick = event => pick(nearest(event.offsetX, event.offsetY, 26));
  svg.onkeydown = event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === 'Escape') { hover = undefined; pick(); return; }
    const turn = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -1, ArrowDown: 1 }[event.key];
    if (!turn || !visible.length) return;
    event.preventDefault();
    hover = undefined;
    if (!selected) pick(visible.find(p => p.frontier));
    else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') along(turn, event.shiftKey);
    else across(turn);
  };
  $('previous').onclick = () => page(-1);
  $('next').onclick = () => page(1);
  $('networks').disabled = $('zoom').disabled = false;
}

async function boot() {
  $(warm ? 'handoff' : 'scratch').setAttribute('aria-current', 'page');
  const response = await fetch(warm ? './handoff.json' : './frontier.json');
  if (!response.ok) throw new Error(`Results returned ${response.status}`);
  const data = await response.json();
  roads = data.roads;
  if (warm) {
    baseline = data.parent;
    baseline.rate = 100 * baseline.finished / roads;
    $('parent').hidden = false;
    $('parent').textContent = `White circle: starting driver · ${pace(baseline)} · ${percent(baseline)} completion`;
    $('wide-note').hidden = true;
    for (const note of document.querySelectorAll('.warm-only')) note.hidden = false;
    const button = document.querySelector('button.wide');
    const coin = networks.get('coin');
    button.dataset.arch = 'coin';
    button.querySelector('b').textContent = coin.label;
    button.querySelector('span').textContent = coin.role;
    document.querySelector('#networks legend span').textContent = 'Branch';
    document.querySelector('#data th').textContent = 'Branch';
    const costs = [coin.label, '8', '130', '2,400'];
    document.querySelectorAll('.cost tr').forEach((row, i) => row.lastElementChild.textContent = costs[i]);
  }
  total = data.points.length;
  points = data.points.filter(p => p.finished);
  for (const p of points) p.rate = 100 * p.finished / roads;
  points.sort((a, b) => a.seconds - b.seconds || a.finished - b.finished);
  bind();
  list();
  new ResizeObserver(draw).observe(svg);
}
boot().catch(error => {
  $('empty').hidden = false;
  $('empty').textContent = `Measurements unavailable: ${error.message}.`;
  console.error(error);
});
