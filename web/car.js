import * as THREE from 'three';

// An original rally hatch, sculpted from splines at load. +X right, +Y up, -Z
// forward, metres. Body panels are smooth surfaces with real openings cut in
// them; static parts end up merged into one mesh per material.
const { lerp, clamp, smoothstep } = THREE.MathUtils;
const { PI, abs, sin, cos, hypot, sign } = Math;
const TAU = 2 * PI;
const AXLE = 1.3, RADIUS = .33, HUB = .806;

function random(seed) {
  return () => {
    seed = seed + 0x6d2b79f5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t ^= t + Math.imul(t ^ t >>> 7, 61 | t);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

// Natural cubic through [position, value] knots. Curvature stays continuous,
// which is what keeps long reflections clean.
function spline(knots) {
  const n = knots.length, m = new Float64Array(n), u = new Float64Array(n);
  for (let i = 1; i < n - 1; i++) {
    const [x0, y0] = knots[i-1], [x1, y1] = knots[i], [x2, y2] = knots[i+1];
    const s = (x1 - x0) / (x2 - x0), p = s * m[i-1] + 2;
    m[i] = (s - 1) / p;
    u[i] = (6 * ((y2 - y1) / (x2 - x1) - (y1 - y0) / (x1 - x0)) / (x2 - x0) - s * u[i-1]) / p;
  }
  m[n-1] = 0;
  for (let i = n - 2; i >= 0; i--) m[i] = m[i] * m[i+1] + u[i];
  m[0] = 0;
  return x => {
    x = clamp(x, knots[0][0], knots[n-1][0]);
    let i = 0;
    while (i < n - 2 && x > knots[i+1][0]) i++;
    const [x0, y0] = knots[i], [x1, y1] = knots[i+1], h = x1 - x0;
    const a = (x1 - x) / h, b = 1 - a;
    return a*y0 + b*y1 + ((a*a*a - a) * m[i] + (b*b*b - b) * m[i+1]) * h*h / 6;
  };
}

// ---------------------------------------------------------------- meshes

const blank = () => ({ p: [], n: [], i: [] });

function surface(ni, nj, at) {
  const m = blank();
  for (let i = 0; i <= ni; i++) for (let j = 0; j <= nj; j++) m.p.push(...at(i / ni, j / nj, i, j));
  for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) {
    const a = i * (nj + 1) + j, b = a + nj + 1;
    m.i.push(a, b, a + 1, b, b + 1, a + 1);
  }
  return m;
}

function append(m, other) {
  const base = m.p.length / 3;
  for (const v of other.p) m.p.push(v);
  for (const v of other.n) m.n.push(v);
  for (const k of other.i) m.i.push(base + k);
  return m;
}
const join = (...parts) => parts.reduce(append, blank());

function copy(m) { return { p: m.p.slice(), n: m.n.slice(), i: m.i.slice() }; }

function flip(m) {
  const out = { p: m.p.slice(), n: m.n.map(v => -v), i: m.i.slice() };
  for (let k = 0; k < out.i.length; k += 3) [out.i[k+1], out.i[k+2]] = [out.i[k+2], out.i[k+1]];
  return out;
}

function mirror(m) {
  const out = copy(m);
  for (let k = 0; k < out.p.length; k += 3) { out.p[k] *= -1; out.n[k] *= -1; }
  for (let k = 0; k < out.i.length; k += 3) [out.i[k+1], out.i[k+2]] = [out.i[k+2], out.i[k+1]];
  return out;
}

function sink(m, depth) {
  const out = copy(m);
  for (let k = 0; k < out.p.length; k++) out.p[k] -= out.n[k] * depth;
  return out;
}

const spare = new THREE.Vector3(), basis = new THREE.Matrix3();
function move(m, matrix) {
  const out = copy(m);
  basis.getNormalMatrix(matrix);
  for (let k = 0; k < out.p.length; k += 3) {
    spare.fromArray(out.p, k).applyMatrix4(matrix).toArray(out.p, k);
    spare.fromArray(out.n, k).applyMatrix3(basis).normalize().toArray(out.n, k);
  }
  return out;
}
const pose = (x, y, z, rx = 0, ry = 0, rz = 0) =>
  new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(rx, ry, rz, 'YXZ')).setPosition(x, y, z);

const place = v => Math.round(v * 2e4) + 1e5;
const spot = (p, k) => (place(p[k]) * 262144 + place(p[k+1])) * 262144 + place(p[k+2]);

function facet(p, a, b, c) {
  const ux = p[b] - p[a], uy = p[b+1] - p[a+1], uz = p[b+2] - p[a+2];
  const vx = p[c] - p[a], vy = p[c+1] - p[a+1], vz = p[c+2] - p[a+2];
  return [uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx];
}

// Smooth normals, welding coincident vertices across separately built patches.
function shade(m) {
  const sums = new Map(), { p, i } = m, keys = new Array(p.length / 3);
  for (let k = 0; k < keys.length; k++) keys[k] = spot(p, 3*k);
  for (let k = 0; k < i.length; k += 3) {
    const f = facet(p, 3*i[k], 3*i[k+1], 3*i[k+2]);
    for (let j = 0; j < 3; j++) {
      const key = keys[i[k+j]], sum = sums.get(key);
      if (sum) { sum[0] += f[0]; sum[1] += f[1]; sum[2] += f[2]; } else sums.set(key, f.slice());
    }
  }
  m.n = new Array(p.length);
  for (let k = 0; k < keys.length; k++) {
    let [x, y, z] = sums.get(keys[k]) || [0, 1, 0];
    if (abs(p[3*k]) < 1e-6 && abs(x) < .6 * hypot(y, z)) x = 0;
    const l = hypot(x, y, z) || 1;
    m.n[3*k] = x/l; m.n[3*k+1] = y/l; m.n[3*k+2] = z/l;
  }
  return m;
}

// Smooth within an angle, hard beyond it, for machined and moulded parts.
function crease(m, degrees = 38) {
  const limit = cos(degrees * PI / 180), { p, i } = m, faces = [], around = new Map(), out = blank();
  for (let k = 0; k < i.length; k += 3) {
    const f = facet(p, 3*i[k], 3*i[k+1], 3*i[k+2]), area = hypot(...f);
    if (area < 1e-12) continue;
    const face = { f, area, at: k };
    faces.push(face);
    for (let j = 0; j < 3; j++) {
      const key = spot(p, 3*i[k+j]);
      if (around.has(key)) around.get(key).push(face); else around.set(key, [face]);
    }
  }
  for (const { f, area, at } of faces) for (let j = 0; j < 3; j++) {
    const v = 3 * i[at+j];
    let x = 0, y = 0, z = 0;
    for (const g of around.get(spot(p, v))) {
      if (f[0]*g.f[0] + f[1]*g.f[1] + f[2]*g.f[2] < limit * area * g.area) continue;
      x += g.f[0]; y += g.f[1]; z += g.f[2];
    }
    const l = hypot(x, y, z);
    out.i.push(out.p.length / 3);
    out.p.push(p[v], p[v+1], p[v+2]);
    out.n.push(x/l, y/l, z/l);
  }
  return out;
}

function outward(m) {
  const { p, i } = m;
  let volume = 0;
  for (let k = 0; k < i.length; k += 3) {
    const a = 3*i[k], [x, y, z] = facet(p, a, 3*i[k+1], 3*i[k+2]);
    volume += p[a]*x + p[a+1]*y + p[a+2]*z;
  }
  if (volume >= 0) return m;
  for (let k = 0; k < i.length; k += 3) [i[k+1], i[k+2]] = [i[k+2], i[k+1]];
  return m;
}

function solid(geometry, degrees = 38) {
  const index = geometry.index;
  const p = Array.from(geometry.attributes.position.array);
  return crease({ p, n: [], i: index ? Array.from(index.array) : p.slice(0, p.length / 3).map((_, k) => k) }, degrees);
}

// Divide a mesh where f changes sign: [f < 0, f >= 0].
function split(m, f) {
  const { p, n, i } = m, count = p.length / 3, side = new Float64Array(count);
  let negative = 0;
  for (let k = 0; k < count; k++) {
    side[k] = f(p[3*k], p[3*k+1], p[3*k+2], n[3*k], n[3*k+1], n[3*k+2]);
    if (side[k] < 0) negative++;
  }
  if (!negative) return [blank(), m];
  if (negative === count) return [m, blank()];
  const inside = blank(), outside = blank();
  const kept = [new Int32Array(count).fill(-1), new Int32Array(count).fill(-1)];
  const push = (dst, v) => {
    dst.p.push(v[0], v[1], v[2]); dst.n.push(v[3], v[4], v[5]);
    return dst.p.length / 3 - 1;
  };
  const keep = (which, k) => {
    if (kept[which][k] < 0) kept[which][k] = push(which ? outside : inside,
      [p[3*k], p[3*k+1], p[3*k+2], n[3*k], n[3*k+1], n[3*k+2]]);
    return kept[which][k];
  };
  const cuts = new Map();
  const cut = (a, b) => {
    if (a > b) [a, b] = [b, a];
    const key = a * count + b;
    let at = cuts.get(key);
    if (!at) {
      const t = side[a] / (side[a] - side[b]), v = [];
      for (let j = 0; j < 3; j++) v.push(lerp(p[3*a+j], p[3*b+j], t));
      for (let j = 0; j < 3; j++) v.push(lerp(n[3*a+j], n[3*b+j], t));
      const l = hypot(v[3], v[4], v[5]) || 1;
      v[3] /= l; v[4] /= l; v[5] /= l;
      cuts.set(key, at = [push(inside, v), push(outside, v)]);
    }
    return at;
  };
  for (let k = 0; k < i.length; k += 3) {
    let a = i[k], b = i[k+1], c = i[k+2];
    const sa = side[a] < 0, sb = side[b] < 0, sc = side[c] < 0;
    if (sa === sb && sb === sc) {
      const w = sa ? 0 : 1;
      (w ? outside : inside).i.push(keep(w, a), keep(w, b), keep(w, c));
      continue;
    }
    if (sa === sc) [a, b, c] = [b, c, a]; else if (sa === sb) [a, b, c] = [c, a, b];
    const w = side[a] < 0 ? 0 : 1, ab = cut(a, b), ac = cut(a, c);
    (w ? outside : inside).i.push(keep(w, a), ab[w], ac[w]);
    const far = 1 - w, kb = keep(far, b), kc = keep(far, c);
    (far ? outside : inside).i.push(ab[far], kb, kc, ab[far], kc, ac[far]);
  }
  return [inside, outside];
}

// A convex opening, as half-spaces n·p + d < 0. `axes` names the drawing plane
// and `limits` are extra half-spaces that keep the far side of the car intact.
function region(axes, points, ...limits) {
  const u = 'xyz'.indexOf(axes[0]), v = 'xyz'.indexOf(axes[1]);
  let area = 0;
  points.forEach(([a, b], k) => { const [c, d] = points[(k+1) % points.length]; area += a*d - b*c; });
  return [...limits, ...points.map(([a, b], k) => {
    const [c, d] = points[(k+1) % points.length], l = hypot(c - a, d - b) * sign(area), plane = [0, 0, 0, 0];
    plane[u] = (d - b) / l;
    plane[v] = (a - c) / l;
    plane[3] = -plane[u] * a - plane[v] * b;
    return plane;
  })];
}
const inset = (planes, by) => planes.map(([a, b, c, d]) => [a, b, c, d + by]);

function rounded(points, radius, steps = 4) {
  return points.flatMap((b, k) => {
    const a = points.at(k - 1), c = points[(k+1) % points.length];
    const la = hypot(a[0]-b[0], a[1]-b[1]), lc = hypot(c[0]-b[0], c[1]-b[1]);
    const r = Math.min(radius, la * .45, lc * .45), out = [];
    for (let j = 0; j <= steps; j++) {
      const t = j / steps, wa = (1-t)*(1-t) * r / la, wc = t*t * r / lc;
      out.push([0, 1].map(e => b[e] + wa * (a[e]-b[e]) + wc * (c[e]-b[e])));
    }
    return out;
  });
}

function carve(m, planes) {
  let panel = m;
  const skin = blank();
  for (const [a, b, c, d] of planes) {
    const [inside, outside] = split(panel, (x, y, z) => a*x + b*y + c*z + d);
    append(skin, outside);
    panel = inside;
  }
  return [skin, panel];
}

// The return flange around an opening: open edges of `panel` selected by `on`.
function flange(panel, depth, on) {
  const edges = new Map(), { p, n, i } = panel, count = p.length / 3, out = blank();
  for (let k = 0; k < i.length; k += 3) for (let j = 0; j < 3; j++) {
    const a = i[k+j], b = i[k+(j+1)%3], key = Math.min(a, b) * count + Math.max(a, b);
    if (edges.has(key)) edges.delete(key); else edges.set(key, [b, a]);
  }
  for (const [a, b] of edges.values()) {
    const pa = p.slice(3*a, 3*a+3), pb = p.slice(3*b, 3*b+3);
    if (!on(pa, pb)) continue;
    const base = out.p.length / 3;
    const qa = pa.map((v, j) => v - n[3*a+j] * depth), qb = pb.map((v, j) => v - n[3*b+j] * depth);
    const face = facet([...pa, ...qa, ...qb], 0, 3, 6), l = hypot(...face);
    if (l < 1e-12) continue;
    out.p.push(...pa, ...qa, ...qb, ...pb);
    for (let j = 0; j < 4; j++) out.n.push(face[0]/l, face[1]/l, face[2]/l);
    out.i.push(base, base+1, base+2, base, base+2, base+3);
  }
  return out;
}
const along = planes => (a, b) => planes.some(([x, y, z, d]) =>
  abs(x*a[0] + y*a[1] + z*a[2] + d) < 1e-5 && abs(x*b[0] + y*b[1] + z*b[2] + d) < 1e-5);

// Where a line parallel to `axis` meets a mesh, for seating parts on a skin.
function probe(m, axis, a, b) {
  const { p, n, i } = m, u = (axis + 1) % 3, v = (axis + 2) % 3;
  if (axis === 1) [a, b] = [b, a];
  for (let k = 0; k < i.length; k += 3) {
    const [q, r, s] = [3*i[k], 3*i[k+1], 3*i[k+2]];
    const ax = p[q+u] - a, ay = p[q+v] - b, bx = p[r+u] - a, by = p[r+v] - b, cx = p[s+u] - a, cy = p[s+v] - b;
    const wa = bx*cy - by*cx, wb = cx*ay - cy*ax, wc = ax*by - ay*bx, sum = wa + wb + wc;
    if (abs(sum) < 1e-12 || wa/sum < -1e-6 || wb/sum < -1e-6 || wc/sum < -1e-6) continue;
    const at = [0, 1, 2].map(j => (wa*p[q+j] + wb*p[r+j] + wc*p[s+j]) / sum);
    const normal = [0, 1, 2].map(j => (wa*n[q+j] + wb*n[r+j] + wc*n[s+j]) / sum);
    return { at, normal };
  }
  return null;
}

// ------------------------------------------------------------- primitives

function lathe(profile, segments, degrees = 40) {
  return crease(surface(profile.length - 1, segments, (_, v, i) => {
    const [x, r] = profile[i], a = -v * TAU;
    return [x, r * cos(a), r * sin(a)];
  }), degrees);
}

function extrude(points, depth, bevel, degrees) {
  const shape = new THREE.Shape(points.map(([a, b]) => new THREE.Vector2(a, b)));
  return new THREE.ExtrudeGeometry(shape, {
    depth: depth - 2 * bevel, bevelEnabled: bevel > 0, bevelThickness: bevel, bevelSize: bevel,
    bevelOffset: -bevel, bevelSegments: 2, curveSegments: 6,
  }).translate(0, 0, bevel);
}
// Plan-view [x, z] outline, thickness rising from y.
const slab = (points, y, thickness, bevel = .003) =>
  solid(extrude(points.map(([x, z]) => [x, -z]), thickness, bevel).rotateX(-PI / 2).translate(0, y, 0));
// Side-view [z, y] outline, thickness centred on x.
const blade = (points, x, thickness, bevel = .002) =>
  solid(extrude(points, thickness, bevel).translate(0, 0, -thickness / 2).rotateY(-PI / 2).translate(x, 0, 0));
const box = (w, h, d) => solid(new THREE.BoxGeometry(w, h, d));

const up = new THREE.Vector3(0, 1, 0);
function rod(a, b, r, sides = 8, r2 = r) {
  const from = new THREE.Vector3(...a), to = new THREE.Vector3(...b), axis = to.clone().sub(from);
  const g = new THREE.CylinderGeometry(r2, r, axis.length(), sides);
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(up, axis.normalize()));
  g.translate((a[0]+b[0])/2, (a[1]+b[1])/2, (a[2]+b[2])/2);
  return solid(g, 50);
}
const pipe = (points, r, sides = 8, segments = points.length * 5) => solid(new THREE.TubeGeometry(
  new THREE.CatmullRomCurve3(points.map(p => new THREE.Vector3(...p))), segments, r, sides), 60);

const power = (v, e) => sign(v) * Math.pow(abs(v), e);
function pebble(rx, ry, rz, e = 1, n = 16) {
  return shade(outward(surface(n, 2 * n, (u, v) => {
    const a = (u - .5) * PI, b = v * TAU, c = power(cos(a), e);
    return [rx * c * power(cos(b), e), ry * power(sin(a), e), rz * c * power(sin(b), e)];
  })));
}

// Closed aerofoil section, leading edge at 0. Cambered for downforce.
function foil(thickness, camber, n = 12) {
  const top = [], bottom = [];
  for (let k = 0; k <= n; k++) {
    const x = .5 - .5 * cos(PI * k / n), arch = -4 * camber * x * (1 - x);
    const t = 5 * thickness * (.2969*Math.sqrt(x) - .126*x - .3516*x*x + .2843*x**3 - .1036*x**4);
    top.push([x, arch + t]);
    bottom.push([x, arch - t]);
  }
  return [...top.reverse(), ...bottom.slice(1)];
}
// stations: [x, leading z, leading y, chord, pitch]
function wing(section, stations) {
  return crease(outward(surface(section.length - 1, stations.length - 1, (_u, _v, i, j) => {
    const [c, h] = section[i], [x, z, y, chord, pitch] = stations[j];
    return [x, y + chord * (h * cos(pitch) + c * sin(pitch)), z + chord * (c * cos(pitch) - h * sin(pitch))];
  })), 50);
}

// Hex mesh inside a set of half-planes, bent onto a surface by `seat`.
function honeycomb([u0, v0, u1, v1], cell, planes, seat) {
  const out = blank(), h = cell * Math.sqrt(3) / 2, w = cell * .13, corners = [];
  const inside = (u, v) => { const p = seat(u, v, 0); return p && planes.every(([a, b, c, d]) => a*p[0] + b*p[1] + c*p[2] + d < 0); };
  for (let row = 0; v0 + row * h < v1 + h; row++) for (let u = u0 + (row % 2) * cell / 2; u < u1 + cell; u += cell) {
    const v = v0 + row * h;
    for (let k = 0; k < 6; k++) corners[k] = [u + cell / Math.sqrt(3) * sin(k * PI / 3), v + cell / Math.sqrt(3) * cos(k * PI / 3)];
    for (let k = 0; k < 3; k++) {
      const a = corners[k], b = corners[k+1];
      if (!inside(...a) || !inside(...b)) continue;
      const l = hypot(b[0]-a[0], b[1]-a[1]), nu = -(b[1]-a[1]) / l * w / 2, nv = (b[0]-a[0]) / l * w / 2;
      const base = out.p.length / 3, wire = [[a, -1, .012], [a, 0, 0], [a, 1, .012], [b, -1, .012], [b, 0, 0], [b, 1, .012]]
        .map(([q, s, depth]) => seat(q[0] + nu * s, q[1] + nv * s, depth));
      if (!wire.every(Boolean)) continue;
      out.p.push(...wire.flat());
      out.i.push(base, base+1, base+3, base+1, base+4, base+3, base+1, base+2, base+4, base+2, base+5, base+4);
    }
  }
  return crease(out, 20);
}

// --------------------------------------------------------------- the skin

// Longitudinal feature lines, bottom to top: half-width and height at each
// station, then where the line meets the centre of the nose and the tail.
const STATIONS = [-2.05, -1.7, -1.3, -.9, -.4, .2, .8, 1.3, 1.7, 2.0];
const lower = [
  { x: [.855, .865, .80, .785, .785, .785, .785, .80, .86, .835], y: [.205, .195, .18, .165, .16, .16, .165, .18, .225, .265], nose: -1.985, tail: 1.905 },
  { x: [.895, .90, .83, .818, .820, .822, .822, .83, .895, .87], y: [.285, .275, .26, .25, .245, .245, .25, .26, .305, .345], nose: -2.045, tail: 1.985 },
  { x: [.90, .90, .82, .796, .793, .793, .797, .82, .893, .875], y: [.405, .40, .40, .40, .40, .40, .41, .42, .445, .47], nose: -2.06, tail: 2.015 },
  { x: [.885, .885, .82, .80, .797, .797, .803, .83, .88, .862], y: [.525, .53, .555, .57, .58, .585, .595, .605, .615, .615], nose: -2.05, tail: 2.01 },
  { x: [.84, .855, .828, .834, .841, .845, .849, .853, .855, .838], y: [.632, .672, .722, .752, .772, .785, .795, .80, .785, .755], nose: -2.02, tail: 1.962 },
  { x: [.79, .805, .79, .803, .81, .814, .818, .822, .82, .805], y: [.682, .752, .806, .845, .87, .885, .898, .905, .885, .85], nose: -1.985, tail: 1.94 },
  { x: [.72, .745, .752, .762, .768, .771, .774, .778, .772, .755], y: null, nose: -1.935, tail: 1.90 },
].map(row => ({ ...row, x: spline(STATIONS.map((z, k) => [z, row.x[k]])), y: row.y && spline(STATIONS.map((z, k) => [z, row.y[k]])) }));

const shoulder = spline([[-2.05, .702], [-1.9, .744], [-1.7, .797], [-1.3, .856], [-.9, .90], [-.4, .926], [.2, .941], [.8, .955], [1.3, .963], [1.7, .953], [1.95, .925]]);
const bonnet = spline([[-2.05, .716], [-1.9, .774], [-1.7, .834], [-1.3, .903], [-.9, .950], [-.6, .972], [0, .98], [2, .98]]);
function deck(x, z) {
  const t = Math.min(abs(x) / lower[6].x(z), 1), body = shoulder(z) + (bonnet(z) - shoulder(z)) * (1 - t ** 2.6);
  const spine = lerp(.30, .44, smoothstep(z, -1.95, -.8));
  const dome = .017 * (1 - smoothstep(abs(x), spine - .035, spine + .035)) * smoothstep(z, -1.99, -1.6);
  const haunch = .022 * Math.exp(-(((abs(x) - .665) / .075) ** 2) - ((z + 1.28) / .34) ** 2);
  return body + dome + haunch;
}

const roofline = spline([[0, 1.362], [.35, 1.398], [.7, 1.408], [1.1, 1.392], [1.5, 1.345]]);
const roof = (x, z) => roofline(z) - .05 * (x / .53) ** 2;
const taper = spline([[-.8, 1.0], [0, 1.0], [.8, .985], [1.3, .95], [1.9, .895]]);
const upper = [
  [0, .757, -.815, 1.90], [.2, .735, -.665, 1.845], [.45, .70, -.468, 1.765],
  [.7, .655, -.262, 1.675], [.87, .603, -.112, 1.592], [1, .53, .05, 1.497],
].map(([f, x, nose, tail]) => ({
  x: z => x * taper(z),
  y: (z, across) => lerp(shoulder(z) - .025, roof(across, clamp(z, 0, 1.5)), f), nose, tail,
}));

const LOWER = { rows: lower, nose: { length: .37, power: 2.5 }, tail: { length: .30, power: 3.1 }, columns: [30, 84, 28], levels: 36, lid: deck, fold: 4 };
const UPPER = { rows: upper, nose: { length: .40, power: 2.35 }, tail: { length: .24, power: 2.9 }, columns: [26, 40, 22], levels: 26, lid: roof };

function corner(t, e) {
  const a = t * PI / 2, r = Math.pow(sin(a) ** e + cos(a) ** e, -1 / e);
  return [r * cos(a), r * sin(a)];
}

// One coordinate of a cross-section, optionally creased at a feature line.
function section(knots, e, fold) {
  const line = knots.map((k, r) => [r, k[e]]);
  if (!fold) return spline(line);
  const below = spline(line.slice(0, fold + 1)), above = spline(line.slice(fold));
  return t => t < fold ? below(t) : above(t);
}

// Half a closed shell: feature lines wrapped from the nose centreline round
// the side to the tail centreline, then a lid across the top. Returns both.
function shell({ rows, nose, tail, columns: [front, side, back], levels, lid, fold }) {
  const total = front + side + back, columns = [], steps = [];
  for (let k = 0; k <= levels; k++) steps.push(k / levels * (rows.length - 1));
  if (fold) steps.push(fold - .07, fold + .07);
  steps.sort((a, b) => a - b);
  for (let c = 0; c <= total; c++) {
    const knots = rows.map(row => {
      const z0 = row.nose + nose.length, z1 = row.tail - tail.length;
      let z = lerp(z0, z1, clamp((c - front) / side, 0, 1)), k = 1, reach = 0;
      if (c < front) { [reach, k] = corner(c / front, nose.power); z = z0 - nose.length * reach; }
      if (c > front + side) { [reach, k] = corner((total - c) / back, tail.power); z = z1 + tail.length * reach; }
      const x = c === 0 || c === total ? 0 : row.x(z) * k;
      return [x, row.y ? row.y(z, x) : lid(x, z), z];
    });
    const lines = [0, 1, 2].map(e => section(knots, e, fold));
    columns.push(t => lines.map(line => line(t)));
  }
  const wall = surface(steps.length - 1, total, (_u, _v, i, j) => columns[j](steps[i]));
  const top = surface(total, 34, (_u, b, c) => {
    const [x, , z] = columns[c](rows.length - 1);
    return [x * b, lid(x * b, z), z];
  });
  const count = wall.p.length / 3, whole = shade(join(wall, top));
  const part = keep => ({ p: whole.p, n: whole.n, i: whole.i.filter((_, k) => (whole.i[k - k % 3] < count) === keep) });
  return [part(true), part(false)].map(compact);
}

function compact(m) {
  const out = blank(), seen = new Map();
  for (const k of m.i) {
    if (!seen.has(k)) {
      seen.set(k, out.p.length / 3);
      out.p.push(m.p[3*k], m.p[3*k+1], m.p[3*k+2]); out.n.push(m.n[3*k], m.n[3*k+1], m.n[3*k+2]);
    }
    out.i.push(seen.get(k));
  }
  return out;
}

// Half-width of the lower body at a height and station, corners included.
function flank(y, z) {
  const { nose, tail } = LOWER;
  const knots = lower.map(row => {
    const z0 = row.nose + nose.length, z1 = row.tail - tail.length;
    const reach = Math.min(Math.max((z0 - z) / nose.length, (z - z1) / tail.length, 0), 1), e = z < 0 ? nose.power : tail.power;
    const x = row.x(z) * Math.pow(1 - reach ** e, 1 / e);
    return [x, row.y ? row.y(z) : deck(x, z)];
  });
  const [xs, ys] = [0, 1].map(e => section(knots, e, LOWER.fold));
  let a = 0, b = lower.length - 1;
  for (let k = 0; k < 24; k++) { const t = (a + b) / 2; if (ys(t) < y) a = t; else b = t; }
  return xs(a);
}

// Boxed arch extension: from the lip, square across the tyre, back into the body.
const ARCH = .376;
function flare(axle, { front, rear, top, power: e }) {
  const lip = surface(20, 72, (u, v) => {
    const a = lerp(-.40, PI + .40, v), dz = -cos(a), dy = sin(a);
    const reach = Math.pow(abs(dz / (dz < 0 ? front : rear)) ** e + Math.max(dy, 0) ** e / top ** e, -1 / e);
    const y = RADIUS + dy * reach, z = axle + dz * reach, inner = flank(Math.max(y, .175), z) - .005;
    const boxy = lerp(2.3, 3.9, smoothstep(dy, .1, .85)), t = u * PI / 2;
    const out = Math.pow(sin(t), 2 / boxy), back = Math.pow(cos(t), 2 / boxy);
    const edge = .948 - .012 * (1 - smoothstep(dy, -.2, .5));
    const r = lerp(ARCH, reach, out);
    return [lerp(inner, edge, back), RADIUS + Math.max(dy * r, -.155), axle + dz * r];
  });
  return shade(lip);
}
const FLARES = [
  [-AXLE, { front: .505, rear: .63, top: .525, power: 3.1 }],
  [AXLE, { front: .62, rear: .575, top: .55, power: 3.1 }],
];

// ----------------------------------------------------------------- livery

// Atlas islands. Pixel = origin + scale * coordinate, for the two named axes.
const SIZE = 4096;
const islands = {
  right: { axes: [2, 1], o: [1720, 1136], k: [-800, -800], rect: [0, 0, 3440, 1038] },
  left: { axes: [2, 1], o: [1720, 2176], k: [800, -800], rect: [0, 1040, 3440, 1038] },
  rear: { axes: [0, 1], o: [950, 3440], k: [1000, -1000], rect: [0, 2080, 1900, 1145] },
  front: { axes: [0, 1], o: [760, 3880], k: [-800, -800], rect: [0, 3230, 1520, 545] },
  hood: { axes: [0, 2], o: [2550, 3720], k: [800, 800], rect: [1910, 2080, 1280, 1160] },
  roof: { axes: [0, 2], o: [3645, 2110], k: [800, 800], rect: [3195, 2080, 900, 1245] },
  flap: { axes: [0, 2], o: [2760, 1147], k: [1180, 1180], rect: [1910, 3330, 1700, 345] },
  belly: { axes: [0, 2], o: [2690, 6080], k: [1080, -1080], rect: [1840, 3780, 1700, 312] },
  plate: { axes: [0, 1], o: [3770, 80], k: [1150, -1150], rect: [3460, 5, 620, 150] },
  mudflap: { axes: [0, 1], o: [3600, 175], k: [1000, -1000], rect: [3460, 170, 280, 340] },
  banner: { axes: [0, 1], o: [620, 5392], k: [-1200, -1200], rect: [0, 3785, 1240, 125] },
  number: { axes: [0, 1], o: [1300, 5116], k: [1100, -1100], rect: [1520, 3785, 300, 200] },
  endRight: { axes: [2, 1], o: [5200, 1780], k: [-800, -800], rect: [3460, 520, 634, 390] },
  endLeft: { axes: [2, 1], o: [2360, 2180], k: [800, -800], rect: [3460, 920, 634, 390] },
};
const paints = {
  // colour, clearcoat, roughness, metalness
  ivory: ['#ece4d4', 1, .36, 0], vermilion: ['#e03413', 1, .34, .12], black: ['#0b0d0f', 1, .30, 0],
  graphite: ['#23272b', 1, .36, .65], satin: ['#121416', .12, .55, 0], gap: ['#040505', 0, .95, 0], white: ['#f6f2ea', 1, .4, 0],
};
const swatches = Object.fromEntries(Object.keys(paints).map((name, k) => [name, [3480 + 70 * k, 1400]]));

const GLYPHS = {
  S: [1, [[1, 0], [.2, 0], [0, .17], [0, .34], [.18, .5], [.82, .5], [1, .66], [1, .83], [.8, 1], [0, 1]]],
  I: [0, [[0, 0], [0, 1]]],
  G: [1, [[1, 0], [.2, 0], [0, .17], [0, .83], [.2, 1], [1, 1], [1, .53], [.52, .53]]],
  N: [1.02, [[0, 1], [0, 0], [.1, 0], [.92, 1], [1.02, 1], [1.02, 0]]],
  A: [1.04, [[0, 1], [0, .25], [.25, 0], [1.04, 0], [1.04, 1]], [[0, .64], [1.04, .64]]],
  L: [.86, [[0, 0], [0, .83], [.18, 1], [.86, 1]]],
  0: [.84, [[.18, 0], [.66, 0], [.84, .15], [.84, .85], [.66, 1], [.18, 1], [0, .85], [0, .15], [.18, 0], [.3, 0]]],
  8: [.84, [[.16, 0], [.68, 0], [.84, .13], [.84, .37], [.70, .5], [.84, .63], [.84, .87], [.68, 1], [.16, 1], [0, .87], [0, .63], [.14, .5], [0, .37], [0, .13], [.16, 0], [.3, 0]], [[.14, .5], [.70, .5]]],
};

function canvas(width, height = width) {
  const c = document.createElement('canvas');
  c.width = width; c.height = height;
  return c.getContext('2d');
}

// Colour and finish painted together, so a dirty patch is also a matte one.
function painter(size) {
  const layers = [[canvas(size), size / SIZE], [canvas(size / 2), size / SIZE / 2]];
  let space;
  const ink = (name, alpha) => {
    const [color, coat, rough, metal] = paints[name] || name;
    return [color, `rgb(${[coat, rough, metal].map(v => Math.round(v * 255))})`].map(css => [css, alpha]);
  };
  const each = (name, alpha, draw) => {
    const inks = ink(name, alpha);
    layers.forEach(([ctx, k], which) => {
      ctx.globalAlpha = inks[which][1];
      ctx.fillStyle = ctx.strokeStyle = inks[which][0];
      draw(ctx, k);
    });
  };
  const path = (ctx, points, closed) => {
    ctx.beginPath();
    points.forEach(([a, b], k) => k ? ctx.lineTo(a, b) : ctx.moveTo(a, b));
    if (closed) ctx.closePath();
  };
  const device = (ctx, k) => ctx.setTransform(k, 0, 0, k, 0, 0);
  const metres = (ctx, k) => ctx.setTransform(k * space.k[0], 0, 0, k * space.k[1], k * space.o[0], k * space.o[1]);
  // Local frame for lettering: unit = `height` metres, y down, never mirrored.
  const lettering = (ctx, k, [u, v], height, turn, slant) => {
    const s = k * abs(space.k[0]) * height, c = turn ? -s : s;
    ctx.setTransform(c, 0, -slant * c, c, k * (space.o[0] + space.k[0] * u), k * (space.o[1] + space.k[1] * v));
  };
  return {
    layers,
    within(name, draw) {
      space = islands[name];
      for (const [ctx, k] of layers) {
        ctx.save();
        device(ctx, k);
        ctx.beginPath(); ctx.rect(...space.rect); ctx.clip();
      }
      draw();
      for (const [ctx] of layers) ctx.restore();
    },
    flood(name) { each(name, 1, (ctx, k) => { device(ctx, k); ctx.fillRect(...space.rect); }); },
    fill(name, points, alpha = 1) { each(name, alpha, (ctx, k) => { metres(ctx, k); path(ctx, points, true); ctx.fill(); }); },
    line(name, points, width, closed = false, alpha = 1) {
      each(name, alpha, (ctx, k) => { metres(ctx, k); path(ctx, points, closed); ctx.lineWidth = width; ctx.lineJoin = 'round'; ctx.stroke(); });
    },
    dot(name, u, v, r, stretch, alpha) {
      each(name, alpha, (ctx, k) => { metres(ctx, k); ctx.beginPath(); ctx.ellipse(u, v, r * stretch, r, 0, 0, TAU); ctx.fill(); });
    },
    // A soft band: opaque at `from`, gone by `to`, along the vertical coordinate.
    fade(name, [u0, u1], from, to, alpha) {
      const inks = ink(name, alpha);
      layers.forEach(([ctx, k], which) => {
        metres(ctx, k);
        const g = ctx.createLinearGradient(0, from, 0, to), color = new THREE.Color(inks[which][0]).getStyle();
        const rgb = color.slice(4, -1);
        g.addColorStop(0, `rgba(${rgb},${alpha})`); g.addColorStop(.45, `rgba(${rgb},${alpha * .34})`); g.addColorStop(1, `rgba(${rgb},0)`);
        ctx.globalAlpha = 1; ctx.fillStyle = g;
        ctx.fillRect(Math.min(u0, u1), Math.min(from, to), abs(u1 - u0), abs(to - from));
      });
    },
    // Custom stencil capitals and numerals; `at` is the centre of the word.
    word(text, name, at, height, { weight = .2, slant = .2, turn = false, gap = .24 } = {}) {
      const glyphs = [...text].map(ch => GLYPHS[ch]), pitch = weight + gap;
      const width = glyphs.reduce((sum, [w]) => sum + w * (1 - weight) + pitch, -gap);
      each(name, 1, (ctx, k) => {
        lettering(ctx, k, at, height, turn, slant);
        let x = -width / 2 + weight / 2;
        ctx.lineWidth = weight; ctx.lineJoin = 'miter'; ctx.miterLimit = 3; ctx.lineCap = 'butt';
        for (const [w, ...strokes] of glyphs) {
          for (const stroke of strokes) {
            ctx.save();
            ctx.beginPath(); ctx.rect(x - weight, -.5, w * (1 - weight) + 2 * weight, 1); ctx.clip();
            path(ctx, stroke.map(([a, b]) => [x + a * (1 - weight), -.5 + b * (stroke.length === 2 && a === stroke[1][0] ? 1 : 1 - weight) + (stroke.length === 2 && a === stroke[1][0] ? 0 : weight / 2)]), false);
            ctx.stroke();
            // Run open vertical ends out to the cap line.
            for (const end of [stroke[0], stroke.at(-1)]) {
              if (end[1] !== 0 && end[1] !== 1) continue;
              const next = end === stroke[0] ? stroke[1] : stroke.at(-2);
              if (next[0] !== end[0]) continue;
              ctx.fillRect(x + end[0] * (1 - weight) - weight / 2, end[1] ? .5 - weight : -.5, weight, weight);
            }
            ctx.restore();
          }
          x += w * (1 - weight) + pitch;
        }
      });
      return width * height;
    },
    // Small print. The three slanted bars are the team mark.
    print(text, name, at, height, { turn = false, align = 'center', slant = .16, weight = 700 } = {}) {
      each(name, 1, (ctx, k) => {
        lettering(ctx, k, at, height / 100, turn, slant);
        ctx.font = `${weight} 138px "Barlow Condensed", "Avenir Next Condensed", "Helvetica Neue", Arial, sans-serif`;
        ctx.textAlign = align; ctx.textBaseline = 'middle';
        ctx.fillText(text, 0, 4);
      });
    },
    mark(name, at, height, turn = false) {
      each(name, 1, (ctx, k) => {
        lettering(ctx, k, at, height, turn, .36);
        for (const x of [-.72, -.16, .40]) ctx.fillRect(x, -.5, .33, 1);
      });
    },
  };
}

const mud = ['#4a3d30', 0, .92, 0], film = ['#6d6255', .25, .8, 0], splash = ['#352c24', 0, .96, 0];

function spatter(skin, rng, count, spread, size, stretch = 1.6) {
  for (let k = 0; k < count; k++) {
    const [u, v, a = 1] = spread(rng);
    const r = size * (.25 + 1.6 * rng() ** 4);
    skin.dot(rng() < .3 ? splash : mud, u, v, r, 1 + (stretch - 1) * rng(), a * (.35 + .6 * rng()));
  }
}

function panelGap(skin, points, closed = false, width = .0042) {
  skin.line('gap', points, width * 3.6, closed, .16);
  skin.line('gap', points, width, closed);
}

const GAPS = {
  door: rounded([[-.60, .30], [-.585, .60], [-.50, .92], [-.44, .97], [.44, .975], [.505, .80], [.485, .30]], .05, 6),
};

function paintSide(skin, side) {
  const rng = random(side === 'right' ? 8 : 80);
  skin.within(side, () => {
    skin.flood('ivory');
    // One pulse and its echoes, swept back from sill to roof.
    const slash = (from, width, name, low = .1, high = 1.45) => skin.fill(name,
      [[from + low * .62, low], [from + width + low * .62, low], [from + width + high * .62, high], [from + high * .62, high]]);
    slash(.17, .47, 'vermilion');
    slash(.67, .115, 'black');
    slash(.815, .05, 'vermilion');
    skin.fill('black', [[-2.2, .05], [-2.2, .285], [-1.66, .30], [-.95, .30], [-.52, .335], [.30, .335], [.62, .43], [1.7, .45], [2.2, .47], [2.2, .05]]);
    skin.fill('vermilion', [[-.95, .30], [-.52, .335], [.30, .335], [.62, .43], [1.7, .45], [2.2, .47], [2.2, .478], [1.7, .461], [.61, .444], [.292, .349], [-.523, .349], [-.95, .309]]);
    // Front wing pulses.
    for (const [z, w] of [[-1.92, .10], [-1.785, .055], [-1.70, .028]])
      skin.fill('vermilion', [[z, .30], [z + w, .30], [z + w + .27, .735], [z + .27, .735]]);
    // Greenhouse posts read as one dark band.
    skin.fill('black', [[-.9, .944], [-.45, .938], [.5, .952], [1.02, .962], [1.21, 1.30], [1.0, 1.318], [.1, 1.318], [-.9, 1.318]]);
    skin.word('08', 'black', [-.10, .60], .36, { weight: .235, slant: .2, gap: .14 });
    skin.word('SIGNAL', 'black', [-.095, .845], .062, { weight: .2 });
    skin.word('SIGNAL', 'ivory', [-.18, .272], .066, { weight: .21 });
    skin.word('SIGNAL', 'ivory', [.985, .915], .050, { weight: .22 });
    skin.print('POLICY  /  MAP', 'ivory', [.80, 1.001], .019);
    skin.print('2 BIT / 400 MS', 'black', [-.10, .392], .025);
    skin.print('ALPINE  600', 'black', [1.66, .70], .030);
    skin.print('PACE NOTES BY RADIO', 'black', [1.66, .665], .0165);
    // Panels.
    panelGap(skin, GAPS.door, true);
    panelGap(skin, [[-1.62, .20], [-1.66, .43], [-1.60, .58], [-1.66, .78]]);
    panelGap(skin, [[-.60, .235], [.72, .235]]);
    for (const [z, y] of [[-.40, .905], [.47, .72]]) skin.dot('vermilion', z, y, .008, 1, 1);
    // Road film first, then spray thrown back from each wheel.
    skin.fade(film, [-2.2, 2.2], .14, .62, .62);
    skin.fade(mud, [-2.2, 2.2], .13, .36, .72);
    for (const axle of [-AXLE, AXLE]) {
      spatter(skin, rng, 2600, r => {
        const back = r() ** 1.7, y = .17 + .50 * r() ** 2.3 * (1 - .45 * back);
        return [axle + .38 + .68 * back, y, 1 - .6 * back];
      }, .0021, 2.8);
      spatter(skin, rng, 700, r => {
        const a = lerp(-.3, PI + .3, r()), d = ARCH + .10 * r() ** 2.4;
        return [axle - cos(a) * d, RADIUS + sin(a) * d];
      }, .0019);
    }
    spatter(skin, rng, 900, r => [lerp(-2.1, 2.1, r()), .16 + .75 * r() ** 3], .0016, 2.2);
  });
}

function paintRear(skin) {
  const rng = random(808);
  skin.within('rear', () => {
    skin.flood('ivory');
    for (const s of [-1, 1]) {
      skin.fill('vermilion', [[s*.96, .50], [s*.62, .555], [s*.60, .535], [s*.96, .468]]);
      skin.fill('black', [[s*.97, .466], [s*.60, .53], [s*.36, .465], [0, .465], [0, .2], [s*.97, .2]]);
    }
    // Lamp band across the tailgate.
    skin.fill('black', [[-.97, .745], [-.40, .755], [-.35, .735], [.35, .735], [.40, .755], [.97, .745], [.97, .93], [.62, .925], [.58, .915], [-.58, .915], [-.62, .925], [-.97, .93]]);
    skin.word('SIGNAL', 'ivory', [0, .806], .063, { weight: .19, gap: .42 });
    skin.word('08', 'black', [.455, .648], .098, { weight: .23, gap: .14 });
    skin.mark('vermilion', [-.455, .648], .085);
    skin.print('LAST PACKET WINS', 'black', [-.455, .578], .017);
    skin.print('RALLY LAB', 'black', [.455, .578], .017);
    panelGap(skin, [[-.60, 1.0], [-.655, .92], [-.60, .725], [-.38, .705], [.38, .705], [.60, .725], [.655, .92], [.60, 1.0]]);
    panelGap(skin, [[-.96, .69], [-.60, .725]]); panelGap(skin, [[.96, .69], [.60, .725]]);
    skin.fade(film, [-1, 1], .24, .98, .72);
    skin.fade(mud, [-1, 1], .24, .50, .52);
    spatter(skin, rng, 3200, r => {
      const x = (r() < .5 ? -1 : 1) * (1 - .8 * r() ** 1.4) * .93;
      return [x, .24 + .72 * r() ** 1.9, .8];
    }, .0021, 1.2);
  });
}

function paintFront(skin) {
  skin.within('front', () => {
    skin.flood('ivory');
    skin.fill('black', [[-1, .1], [-1, .30], [-.60, .33], [-.545, .52], [.545, .52], [.60, .33], [1, .30], [1, .1]]);
    for (const s of [-1, 1]) {
      skin.fill('vermilion', [[s*.62, .345], [s*.60, .315], [s, .285], [s, .305]]);
      skin.fill('vermilion', [[s*.585, .515], [s*.555, .515], [s*.50, .60], [s*.53, .60]]);
      panelGap(skin, [[s*.465, .70], [s*.44, .60], [s*.45, .55]]);
    }
    skin.fade(film, [-1, 1], .14, .60, .5);
    spatter(skin, random(18), 2200, r => [lerp(-.95, .95, r()), .16 + .6 * r() ** 1.8, .8], .0019, 1);
  });
}

function paintTop(skin) {
  skin.within('hood', () => {
    skin.flood('ivory');
    // Anti-glare centre, with the pulses either side of it.
    skin.fill('satin', [[-.19, -2.05], [.19, -2.05], [.27, -1.62], [.47, -.60], [-.47, -.60], [-.27, -1.62]]);
    for (const s of [-1, 1]) {
      skin.fill('vermilion', [[s*.205, -2.05], [s*.285, -2.05], [s*.365, -1.62], [s*.60, -.60], [s*.488, -.60], [s*.285, -1.62]]);
      skin.fill('vermilion', [[s*.305, -2.05], [s*.32, -2.05], [s*.40, -1.62], [s*.645, -.60], [s*.622, -.60], [s*.383, -1.62]]);
      panelGap(skin, [[s*.43, -1.93], [s*.60, -1.72], [s*.69, -1.30], [s*.715, -.62]]);
      for (const [x, z] of [[.36, -1.84], [.62, -.90]]) {
        skin.dot('graphite', s * x, z, .021, 1, 1); skin.dot('gap', s * x, z, .011, 1, 1); skin.dot('graphite', s * x, z, .007, 1, 1);
      }
    }
    skin.mark('ivory', [0, -1.79], .15, true);
    skin.word('SIGNAL', 'ivory', [0, -1.03], .108, { turn: true, weight: .2 });
    spatter(skin, random(28), 500, r => [lerp(-.8, .8, r()), -2 + 1.3 * r() ** 2, .7], .0014, 1);
  });
  skin.within('roof', () => {
    skin.flood('ivory');
    const chevron = (z, depth, name) => skin.fill(name, [[-.6, z + .34], [0, z], [.6, z + .34], [.6, z + .34 + depth], [0, z + depth], [-.6, z + .34 + depth]]);
    chevron(.58, 1.6, 'vermilion');
    chevron(.50, .035, 'black');
    skin.word('08', 'ivory', [0, 1.13], .40, { weight: .235, gap: .14 });
    skin.fill('black', [[-.6, -.1], [.6, -.1], [.6, .20], [.35, .115], [0, .085], [-.35, .115], [-.6, .20]]);
    skin.word('SIGNAL', 'black', [.40, .55], .035, { weight: .2 });
    skin.word('SIGNAL', 'black', [-.40, .55], .035, { weight: .2 });
  });
  for (const side of ['flap', 'belly']) skin.within(side, () => {
    skin.flood('vermilion');
    skin.word('SIGNAL', 'ivory', [0, 1.990], .118, { weight: .2, gap: .62, slant: .24 });
    for (const s of [-1, 1]) skin.fill('black', [[s*.60, 1.8], [s*.75, 1.8], [s*.75, 2.2], [s*.66, 2.2]]);
  });
}

function paintParts(skin) {
  skin.within('plate', () => {
    skin.flood('white');
    skin.line('black', [[-.252, -.050], [.252, -.050], [.252, .050], [-.252, .050]], .004, true);
    skin.fill('vermilion', [[-.25, -.048], [-.195, -.048], [-.195, .048], [-.25, .048]]);
    skin.mark('white', [-.222, .004], .034);
    skin.print('SL·600 08', 'black', [.03, .001], .072, { slant: 0, weight: 600 });
    skin.fade(film, [-.27, .27], -.06, .05, .4);
  });
  skin.within('banner', () => {
    skin.flood('vermilion');
    skin.word('SIGNAL', 'ivory', [0, 1.287], .040, { weight: .2, gap: .7 });
  });
  skin.within('number', () => {
    skin.flood('vermilion');
    skin.word('08', 'ivory', [.332, 1.105], .108, { weight: .235, gap: .14 });
  });
  skin.within('mudflap', () => {
    skin.flood('satin');
    skin.word('SIGNAL', 'ivory', [0, -.085], .034, { weight: .2 });
    skin.mark('vermilion', [0, -.16], .06);
    skin.fade(mud, [-.15, .15], -.32, -.06, .75);
  });
  for (const side of ['endRight', 'endLeft']) skin.within(side, () => {
    skin.flood('black');
    for (const [z, w, name] of [[1.58, .13, 'vermilion'], [1.74, .055, 'vermilion'], [1.82, .024, 'ivory']])
      skin.fill(name, [[z, 1.05], [z + w, 1.05], [z + w + .3, 1.6], [z + .3, 1.6]]);
    skin.word('SIGNAL', 'ivory', [2.035, 1.405], .028, { weight: .21 });
  });
}

// Beads of rain, as a tileable normal map laid over the clear coat.
function rain(size, count, seed) {
  const rng = random(seed), height = new Float32Array(size * size), data = new Uint8Array(size * size * 4);
  for (let k = 0; k < count; k++) {
    const cx = rng() * size, cy = rng() * size, r = 1.6 + 8.5 * rng() ** 5, tall = 1 + .5 * rng();
    for (let y = Math.floor(-r * tall); y <= r * tall; y++) for (let x = Math.floor(-r); x <= r; x++) {
      const d = 1 - (x*x + y*y / tall / tall) / (r*r);
      if (d <= 0) continue;
      const at = ((Math.floor(cy + y) + size) % size) * size + (Math.floor(cx + x) + size) % size;
      height[at] = Math.max(height[at], Math.sqrt(d) * r * .55);
    }
  }
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const at = y * size + x;
    const dx = height[y * size + (x + size - 1) % size] - height[y * size + (x + 1) % size];
    const dy = height[((y + size - 1) % size) * size + x] - height[((y + 1) % size) * size + x];
    const l = hypot(dx, dy, 2);
    data.set([127.5 + 127.5 * dx / l, 127.5 + 127.5 * dy / l, 127.5 + 255 / l, 255], 4 * at);
  }
  const t = new THREE.DataTexture(data, size, size);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true; t.anisotropy = 4; t.needsUpdate = true;
  return t;
}

function texture(ctx, color = true) {
  const t = new THREE.CanvasTexture(ctx.canvas);
  if (color) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

function twill() {
  const ctx = canvas(128), n = 8, s = 128 / n;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const warp = (x + y) % 4 < 2;
    const g = warp ? ctx.createLinearGradient(0, y*s, 0, (y+1)*s) : ctx.createLinearGradient(x*s, 0, (x+1)*s, 0);
    const [dark, light] = warp ? ['#0c0e10', '#2b2f33'] : ['#08090a', '#181b1e'];
    g.addColorStop(0, dark); g.addColorStop(.5, light); g.addColorStop(1, dark);
    ctx.fillStyle = g;
    ctx.fillRect(x*s, y*s, s, s);
  }
  const t = texture(ctx);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}

// ------------------------------------------------------------- collection

const tint = new THREE.Color();
const linear = css => tint.set(css).toArray();

// Merged geometry for one material.
function batch() {
  const p = [], n = [], c = [], t = [], index = [];
  return {
    add(m, color, uv) {
      const base = p.length / 3, count = m.p.length / 3;
      for (const v of m.p) p.push(v);
      for (const v of m.n) n.push(v);
      for (const k of m.i) index.push(base + k);
      for (let k = 0; k < count; k++) {
        const q = 3 * k;
        if (color) c.push(...(typeof color === 'function' ? color(m.p, m.n, q) : color));
        if (uv) t.push(...uv(m.p, q));
      }
    },
    mesh(material, channels = 3) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
      g.setAttribute('normal', new THREE.Float32BufferAttribute(n, 3));
      if (c.length) g.setAttribute('color', new THREE.Float32BufferAttribute(c, channels));
      if (t.length) g.setAttribute('uv', new THREE.Float32BufferAttribute(t, 2));
      g.setIndex(index);
      const mesh = new THREE.Mesh(g, material);
      mesh.castShadow = mesh.receiveShadow = true;
      return mesh;
    },
  };
}

// The sky does not reach the underside: darken the diffuse, keep the gloss.
const shelter = (p, n, k) => {
  const v = lerp(.34, 1, smoothstep(n[k+1], -.75, .2)) * lerp(.55, 1, smoothstep(p[k+1], .12, .46));
  return [v, v, v];
};

function workshop() {
  const parts = Object.fromEntries(['paint', 'carbon', 'trim', 'metal', 'glass', 'light', 'brake'].map(k => [k, batch()]));
  const atlas = name => {
    if (swatches[name]) { const [x, y] = swatches[name], uv = [(x + 25) / SIZE, 1 - (y + 25) / SIZE]; return () => uv; }
    const { axes: [u, v], o, k } = islands[name];
    return (p, q) => [(o[0] + k[0] * p[q+u]) / SIZE, 1 - (o[1] + k[1] * p[q+v]) / SIZE];
  };
  const kit = {
    // Flat parts carry the coordinates they were drawn in as `local`.
    paint(m, island) {
      const uv = atlas(island);
      parts.paint.add(m, shelter, m.local ? (_p, q) => uv(m.local, q) : uv);
    },
    // Box-projected weave, resolved per triangle so it never smears.
    carbon(m) {
      const flat = blank(), uv = [];
      for (let k = 0; k < m.i.length; k += 3) {
        const v = [3*m.i[k], 3*m.i[k+1], 3*m.i[k+2]], face = facet(m.p, ...v).map(abs);
        const axis = face.indexOf(Math.max(...face)), a = axis === 0 ? 2 : 0, b = axis === 1 ? 2 : 1;
        for (const q of v) {
          flat.i.push(flat.p.length / 3);
          flat.p.push(m.p[q], m.p[q+1], m.p[q+2]); flat.n.push(m.n[q], m.n[q+1], m.n[q+2]);
          uv.push([m.p[q+a] / .026, m.p[q+b] / .026]);
        }
      }
      parts.carbon.add(flat, shelter, (_p, q) => uv[q / 3]);
    },
    trim: (m, color) => { const c = linear(color); parts.trim.add(m, () => c); },
    metal: (m, color) => { const c = linear(color); parts.metal.add(m, () => c); },
    glass: (m, alpha, color = '#050708') => { const c = [...linear(color), alpha]; parts.glass.add(m, () => c); },
    light: (m, color, gain) => { const c = linear(color).map(v => v * gain); parts.light.add(m, () => c); },
    brake: m => parts.brake.add(m),
  };
  // Everything above is one-sided; this adds the reflected twin.
  const both = {};
  for (const name of Object.keys(kit)) both[name] = (m, ...rest) => {
    kit[name](m, ...rest);
    const twin = { right: 'left', endRight: 'endLeft' }[rest[0]];
    kit[name](mirror(m), ...(twin ? [twin, ...rest.slice(1)] : rest));
  };
  return { kit, both, parts };
}

// --------------------------------------------------------------- bodywork

const behind = z => [0, 0, -1, z], ahead = z => [0, 0, 1, -z];
const strip = (m, axes, points) => carve(m, region(axes, points))[1];

// End-on panels take the front or rear artwork, the rest the side artwork.
function dress(both, m) {
  const [side, face] = split(m, (_x, _y, _z, nx, _ny, nz) => abs(nz) - nx);
  const [front, rear] = split(face, (_x, _y, z) => z);
  both.paint(side, 'right');
  both.paint(front, 'front');
  both.paint(rear, 'rear');
}

function buildBody({ kit, both }) {
  let [wall, lid] = shell(LOWER);
  const clear = f => { wall = split(wall, f)[1]; lid = split(lid, f)[1]; };
  // Open to the cabin below the glass, and to the wheels.
  clear((x, y, z) => {
    const fore = clamp((-.42 - z) / .365, 0, 1), aft = clamp((z - 1.66) / .215, 0, 1);
    return y < .8 ? .1 : x - .738 * taper(z) * Math.pow(Math.max(1 - fore ** 2.35 - aft ** 2.9, 0), .38);
  });
  for (const axle of [-AXLE, AXLE]) clear((x, y, z) => x < .3 ? .1 : hypot(y - RADIUS, z - axle) - .432);

  const open = (planes, depth, color = '#050607') => {
    const [skin, panel] = carve(wall, planes);
    wall = skin;
    both.trim(flange(panel, depth, along(planes)), color);
    return panel;
  };
  const grille = (planes, bounds, cell) => {
    const panel = open(planes, .05);
    both.trim(sink(panel, .05), '#030404');
    both.trim(honeycomb(bounds, cell, inset(planes, -cell * .3), (u, v, d) => {
      const hit = probe(panel, 2, abs(u), v);
      if (!hit) return null;
      const p = hit.at.map((q, j) => q - hit.normal[j] * (.018 + d));
      if (u < 0) p[0] *= -1;
      return p;
    }), '#1c2023');
  };

  // Nose: a wide low mouth, a slot above it, brake ducts at the corners.
  grille(region('xy', [[-.01, .235], [.47, .235], [.535, .315], [.49, .485], [-.01, .485]], ahead(-1.7)), [0, .22, .56, .50], .032);
  grille(region('xy', [[-.01, .552], [.40, .552], [.428, .618], [-.01, .640]], ahead(-1.7)), [0, .53, .44, .65], .022);
  const duct = open(region('xy', rounded([[.635, .285], [.835, .305], [.845, .475], [.69, .515], [.62, .40]], .02), ahead(-1.55)), .06);
  both.trim(sink(duct, .06), '#030404');
  both.carbon(strip(sink(duct, .012), 'xy', [[.60, .385], [.90, .405], [.90, .417], [.60, .397]]));

  // Headlamps wrap the corner under a daylight blade.
  const glazing = open(region('xy', [[.458, .608], [.70, .580], [.97, .618], [.97, .752], [.74, .718], [.482, .668]], ahead(-1.585)), .035, '#0a0b0c');
  both.glass(glazing, .08);
  both.trim(sink(glazing, .036), '#0b0d0f');
  for (const points of [[[.478, .659], [.74, .707], [.74, .695], [.478, .648]], [[.74, .707], [.97, .740], [.97, .729], [.74, .695]]])
    both.light(strip(sink(glazing, .012), 'xy', points), '#fff4e2', 6);
  for (const [x, y] of [[.545, .627], [.625, .631], [.705, .641]]) {
    const { at } = probe(glazing, 2, x, y);
    const lens = pose(at[0], at[1], at[2] + .026, 0, PI / 2 - .16);
    both.metal(move(lathe([[-.004, .029], [.012, .029], [.014, .027], [.012, .0235], [.0, .020]], 22), lens), '#8b8f94');
    both.light(move(pebble(.007, .0195, .0195, 1, 8), lens), '#ffefd2', 8);
  }

  // Tail lamps: the three slanted bars of the team mark under a light blade
  // that runs the full width of the tailgate.
  const smoked = open(region('xy', [[.405, .768], [.97, .758], [.97, .912], [.62, .912], [.455, .890]], behind(1.63)), .03, '#0a0304');
  both.glass(smoked, .12, '#240402');
  both.trim(sink(smoked, .031), '#0d0405');
  const inner = sink(smoked, .012);
  const bar = (target, points) => {
    const planes = region('xy', points), piece = carve(inner, planes)[1];
    target(piece);
    target(flange(piece, .012, along(planes)));
  };
  const steady = m => both.light(m, '#ff1505', 3.4);
  bar(steady, [[.462, .8835], [.62, .9045], [.62, .8915], [.462, .8705]]);
  bar(steady, [[.62, .9045], [.97, .9045], [.97, .8915], [.62, .8915]]);
  for (const x of [.445, .543, .641]) bar(both.brake, [[x, .784], [x + .060, .784], [x + .092, .862], [x + .032, .862]]);
  bar(both.brake, [[.742, .784], [.97, .784], [.97, .802], [.749, .802]]);
  for (const y of [.822, .846]) bar(steady, [[.758, y], [.97, y], [.97, y + .006], [.760, y + .006]]);
  steady(sink(open(region('xy', [[-.01, .868], [.441, .868], [.449, .880], [-.01, .880]], behind(1.7)), .012, '#120404'), .007));

  // Plate recess, and the open bumper corners behind the rear wheels.
  both.paint(sink(open(region('xy', [[-.01, .520], [.272, .520], [.286, .655], [-.01, .655]], behind(1.7)), .022, '#101214'), .022), 'black');
  const outlet = open(region('xy', rounded([[.605, .30], [.835, .325], [.865, .525], [.80, .60], [.655, .565]], .018), behind(1.6)), .07);
  both.trim(sink(outlet, .07), '#020303');
  for (const y of [.355, .425, .495]) {
    const slat = strip(sink(outlet, .015), 'xy', [[.55, y - .016], [.90, y + .016], [.90, y + .028], [.55, y - .004]]);
    both.carbon(slat);
    both.carbon(flange(slat, .035, () => true));
  }

  // Bonnet extractors, with blades raked against the airflow.
  const vent = region('xz', [[.145, -1.47], [.335, -1.40], [.375, -1.16], [.165, -1.24]]);
  const [bonnetSkin, extractor] = carve(lid, vent);
  both.trim(flange(extractor, .035, along(vent)), '#08090a');
  both.trim(sink(extractor, .05), '#030404');
  for (let k = 0; k < 4; k++) both.carbon(carve(shade(surface(5, 12, (v, u) => {
    const x = lerp(.12, .40, u), z = -1.455 + k * .062 + (x - .145) * .37 + v * .046;
    return [x, deck(x, z) - .026 * (1 - v) - .002, z];
  })), vent)[1]);
  const [hood, sides] = split(bonnetSkin, (_x, _y, z) => z + .60);
  both.paint(hood, 'hood');
  both.paint(sides, 'right');
  dress(both, wall);

  buildFlares({ both });

  // Dark liners, floor and the parts that hang below the paint.
  for (const axle of [-AXLE, AXLE]) {
    const arc = (r0, r1, x0, x1) => shade(surface(6, 40, (u, v) => {
      const a = lerp(-.42, PI + .42, v), r = lerp(r0, r1, u);
      return [lerp(x0, x1, u), RADIUS + r * sin(a), axle - r * cos(a)];
    }));
    both.trim(arc(.428, .428, .50, .925), '#0a0a0a');
    both.trim(arc(.0, .43, .50, .50), '#070707');
  }
  kit.trim(slab([[-.78, -.84], [-.52, -.84], [-.50, -1.80], [.50, -1.80], [.52, -.84], [.78, -.84], [.78, .84], [.52, .84], [.50, 1.60], [-.50, 1.60], [-.52, .84], [-.78, .84]], .128, .03), '#0a0b0b');
  return wall;
}

function buildFlares({ both }) {
  const louvred = (m, planes, slats) => {
    const [skin, panel] = carve(m, planes);
    both.trim(flange(panel, .045, along(planes)), '#070808');
    both.trim(sink(panel, .045), '#030404');
    for (const points of slats) {
      const slat = strip(sink(panel, .008), 'zy', points);
      both.carbon(slat);
      both.carbon(flange(slat, .03, () => true));
    }
    return skin;
  };
  FLARES.forEach(([axle, form], rear) => {
    let m = flare(axle, form);
    const lip = shade(surface(3, 72, (u, v) => {
      const a = lerp(-.40, PI + .40, v), r = ARCH + .004 * sin(u * PI);
      return [.948 - .012 * (1 - smoothstep(sin(a), -.2, .5)) - .032 * u, RADIUS + sin(a) * r, axle - cos(a) * r];
    }));
    both.trim(flip(lip), '#101214');
    if (rear) m = louvred(m, region('zy', rounded([[.735, .47], [.79, .435], [.855, .62], [.835, .735], [.775, .705]], .015)),
      [.52, .60, .68].map(y => [[.6, y - .01], [.95, y + .03], [.95, y + .041], [.6, y + .001]]));
    else m = louvred(m, region('zy', rounded([[-.885, .405], [-.80, .36], [-.715, .58], [-.765, .715], [-.85, .70]], .015)),
      [.44, .51, .58, .65].map(y => [[-1, y + .035], [-.6, y - .025], [-.6, y - .013], [-1, y + .047]]));
    both.paint(m, 'right');
    // Fixings round the outside of the arch.
    for (let k = 0; k < 11; k++) {
      const a = lerp(.12, PI - .12, k / 10), dz = -cos(a), dy = sin(a);
      const reach = Math.pow(abs(dz / (dz < 0 ? form.front : form.rear)) ** form.power + (dy / form.top) ** form.power, -1 / form.power);
      const hit = probe(m, 0, RADIUS + dy * lerp(ARCH, reach, .80), axle + dz * lerp(ARCH, reach, .80));
      if (hit) both.metal(move(pebble(.0032, .0058, .0058, 1, 5), pose(...hit.at)), '#4b4f54');
    }
  });
}

function buildCabin({ kit, both }) {
  const [wall, lid] = shell(UPPER);
  both.paint(lid, 'roof');
  const lining = '#0b0d0e';
  both.trim(flip(sink(lid, .02)), lining);
  let [front, rest] = split(wall, (_x, _y, _z, nx, _ny, nz) => nx + 1.5 * nz);
  let [rear, side] = split(rest, (_x, _y, _z, nx, _ny, nz) => nx - 1.15 * nz);
  // An opening with a black ceramic edge and the pane just below the skin.
  const glaze = (m, planes, border = .017) => {
    const [skin, panel] = carve(m, planes), [seal, pane] = carve(panel, inset(planes, border));
    both.trim(flange(panel, .004, along(planes)), '#050606');
    both.paint(sink(seal, .004), 'black');
    return [skin, sink(pane, .004)];
  };
  let screen, door, quarter, backlight;
  [front, screen] = glaze(front, region('xy', rounded([[-.4, .952], [.655, .970], [.505, 1.322], [-.4, 1.340]], .03)), .02);
  [side, door] = glaze(side, region('zy', rounded([[-.40, .958], [.405, .966], [.335, 1.285], [.115, 1.282]], .022)));
  [side, quarter] = glaze(side, region('zy', rounded([[.475, .966], [1.25, .986], [1.385, 1.075], [1.13, 1.268], [.405, 1.286]], .028)));
  [rear, backlight] = glaze(rear, region('xy', rounded([[-.4, .992], [.590, 1.000], [.478, 1.280], [-.4, 1.298]], .03)), .022);

  const [banner, clearScreen] = split(screen, (_x, y) => 1.262 - y);
  both.paint(banner, 'banner');
  both.glass(clearScreen, .34);
  both.glass(door, .52);
  const [names, clearQuarter] = split(quarter, (_x, y) => y - 1.018);
  both.paint(names, 'right');
  both.glass(clearQuarter, .60);
  // The race number sits on one side of the rear window only.
  const [clearRight, panel] = carve(backlight, region('xy', [[.205, 1.035], [.420, 1.035], [.455, 1.175], [.240, 1.175]]));
  kit.paint(panel, 'number');
  kit.glass(clearRight, .5);
  kit.glass(mirror(backlight), .5);
  // Defroster lines on the inside of the glass.
  for (let y = 1.045; y < 1.27; y += .026) both.trim(strip(sink(backlight, .004), 'xy', [[-.4, y], [.6, y], [.6, y + .0016], [-.4, y + .0016]]), '#2a1712');

  both.paint(front, 'black');
  both.paint(side, 'right');
  both.paint(rear, 'rear');
  for (const m of [front, side, rear]) both.trim(flip(sink(m, .014)), lining);

  // Wipers and scuttle.
  for (const [x0, x1, lean] of [[-.50, .06, .10], [.12, .60, .08]]) {
    const seat = (x, lift) => {
      const hit = probe(clearScreen, 2, abs(x), 1.0 + lift) || probe(clearScreen, 2, abs(x), 1.03);
      return [x, hit.at[1] + .010, hit.at[2] - .010];
    };
    const a = seat(x0, .0), b = seat((x0 + x1) / 2, lean * .35), c = seat(x1, lean * .3);
    kit.trim(rod(a, b, .0055), '#0b0c0d');
    kit.trim(rod(b, c, .0055), '#0b0c0d');
    kit.trim(rod([x0, .955, -.80], b, .008, 8, .005), '#111315');
  }

  // Roof intake, open at the front.
  const scoop = z => .070 * (1 - smoothstep(z, .34, .86));
  const cowl = shade(surface(24, 30, (u, v) => {
    const x = lerp(-.175, .175, v), z = lerp(.19, .88, u), t = abs(x) / .175;
    return [x, roof(x, z) - .004 + (scoop(z) + .004) * Math.pow(1 - t ** 5, .4), z];
  }));
  kit.carbon(cowl);
  kit.trim(flip(sink(cowl, .006)), '#040505');
  kit.carbon(shade(surface(1, 30, (u, v) => {
    const x = lerp(-.175, .175, v), rise = .074 * Math.pow(1 - (abs(x) / .175) ** 5, .4);
    return [x * (1 - .05 * (1 - u)), roof(x, .19) - .004 + rise * lerp(.92, 1, u), .19];
  })));
  kit.trim(move(box(.33, .06, .004), pose(0, roof(0, .24) + .028, .26)), '#020202');
  for (const x of [-.06, .06]) kit.carbon(move(box(.005, .062, .08), pose(x, roof(x, .23) + .029, .235)));
}

function buildInterior({ kit, both }) {
  kit.trim(move(flip(box(1.42, .70, 2.50)), pose(0, .59, .54)), '#090a0b');
  kit.trim(move(pebble(.68, .085, .20, .5, 14), pose(0, .885, -.40)), '#0c0d0e');
  kit.trim(move(box(.26, .11, .02), pose(0, .965, -.225, -.25)), '#0d0f10');
  kit.light(move(box(.12, .055, .003), pose(-.05, .97, -.213, -.25)), '#9fdcdf', .9);
  kit.light(move(box(.012, .055, .003), pose(.05, .97, -.213, -.25)), '#ff5226', 1.6);
  // Cage: hoops, crosses and stays.
  const tube = (...points) => { for (let k = 1; k < points.length; k++) both.trim(rod(points[k-1], points[k], .0205, 10), '#b7b1a5'); };
  tube([.655, .30, .70], [.638, .95, .70], [.505, 1.292, .70], [0, 1.318, .70]);
  tube([.638, .95, .70], [-.505, 1.27, .72]);
  tube([.505, 1.285, .70], [.50, .72, 1.62]);
  tube([.505, 1.285, .71], [-.02, .74, 1.60]);
  tube([.505, 1.285, .69], [.468, 1.295, .16], [.610, .955, -.44]);
  tube([.60, .52, .66], [-.60, .98, .70]);
  tube([.468, 1.297, .16], [0, 1.315, .15]);
  tube([.505, 1.30, .68], [0, 1.325, .42]);
  // Crew: seats, belts, suits, helmets.
  for (const [x, helmet, stripe] of [[-.35, 'ivory', 'vermilion'], [.35, 'vermilion', 'ivory']]) {
    kit.trim(move(pebble(.225, .34, .075, .45, 12), pose(x, .82, .55, .20)), '#0b0c0d');
    kit.trim(move(pebble(.225, .07, .23, .5, 10), pose(x, .48, .34)), '#0b0c0d');
    for (const s of [-1, 1]) {
      kit.trim(move(pebble(.035, .10, .13, .5, 8), pose(x + s * .165, 1.10, .53, .1)), '#0d0e0f');
      kit.trim(move(box(.052, .30, .008), pose(x + s * .075, .90, .632, .20)), '#c8301a');
      kit.trim(rod([x + s * .19, .93, .40], [x + s * .13, .80, .02], .042, 8, .032), '#23272b');
    }
    kit.trim(move(pebble(.205, .22, .125, .7, 12), pose(x, .82, .40, .12)), '#23272b');
    const head = move(pebble(.122, .138, .142, .93, 14), pose(x, 1.115, .375));
    const visor = region('xy', [[x - .2, 1.095], [x + .2, 1.095], [x + .2, 1.162], [x - .2, 1.162]], ahead(.335));
    const [casque, eyes] = carve(head, visor), band = region('xy', [[x - .025, .9], [x + .025, .9], [x + .025, 1.3], [x - .025, 1.3]]);
    const [base, line] = carve(casque, band);
    kit.paint(base, helmet); kit.paint(line, stripe); kit.paint(eyes, 'black');
  }
}

function buildAero({ kit, both }) {
  const twin = points => [...points, ...points.slice().reverse().filter(([x]) => x > 0).map(([x, z]) => [-x, z])];
  // Splitter with stays, fences and dive planes.
  kit.carbon(slab(twin([[0, -2.150], [.42, -2.140], [.70, -2.075], [.865, -1.955], [.938, -1.80], [.938, -1.70], [0, -1.70]]), .112, .014, .004));
  both.carbon(blade([[-1.93, .115], [-1.70, .115], [-1.70, .235], [-1.78, .225]], .934, .007));
  for (const x of [.20, .46]) both.metal(rod([x, .122, -2.105], [x, .275, -2.02], .0055), '#a9abad');
  const plane = (y, rise, points) => {
    const m = slab(points, 0, .007, .002);
    for (let k = 0; k < m.p.length; k += 3) m.p[k+1] += y + rise * (m.p[k+2] + 2.0) + .10 * Math.max(m.p[k] - .80, 0);
    both.carbon(crease(m, 30));
  };
  plane(.520, .22, [[.55, -1.99], [.665, -2.045], [.835, -1.965], [.930, -1.84], [.950, -1.72], [.84, -1.70], [.76, -1.88]]);
  plane(.270, .20, [[.60, -1.98], [.705, -2.025], [.860, -1.945], [.940, -1.83], [.950, -1.72], [.84, -1.70], [.78, -1.86]]);

  // Side floor with an upturned edge.
  const sill = solid(extrude([[.76, .150], [.925, .150], [.946, .168], [.948, .222], [.940, .224], [.934, .182], [.905, .170], [.835, .230], [.79, .240]], 1.74, .002), 30);
  both.carbon(move(sill, pose(0, 0, -.87)));
  both.carbon(blade([[.52, .20], [.885, .20], [.885, .325], [.80, .315]], .944, .007));

  // Diffuser.
  const ramp = z => .132 + .235 * Math.pow(clamp((z - 1.50) / .62, 0, 1), 1.35);
  const under = surface(20, 12, (u, v) => { const z = lerp(1.50, 2.118, u); return [lerp(-.60, .60, v), ramp(z), z]; });
  kit.carbon(shade(copy(under)));
  kit.carbon(flip(sink(shade(under), .010)));
  kit.carbon(move(solid(extrude([[-.60, -.012], [.60, -.012], [.60, .004], [-.60, .004]], .012, .002)), pose(0, ramp(2.118), 2.112)));
  for (const x of [.105, .285, .455, .600]) {
    const edge = x > .5, low = z => .132 + (edge ? .035 : .075) * smoothstep(z, 1.55, 2.15), outline = [];
    for (let k = 0; k <= 10; k++) { const z = lerp(1.56, 2.128, k / 10); outline.push([z, ramp(z) + (edge ? .035 * smoothstep(z, 1.75, 2.1) : 0)]); }
    for (let k = 10; k >= 0; k--) { const z = lerp(1.56, 2.10, k / 10); outline.push([z, low(z) - .012]); }
    both.carbon(blade(outline, x, edge ? .009 : .006, .0015));
  }
  kit.trim(move(box(1.18, .13, .02), pose(0, .335, 1.90)), '#060707');

  // Rear wing: main plane off the roof edge, slotted flap, tall end plates.
  const main = foil(.085, .055), flap = foil(.075, .07), span = [-.728, -.55, -.25, 0, .25, .55, .728];
  kit.carbon(wing(main, span.map(x => [x, 1.425 + .10 * abs(x) ** 2, 1.392 - .012 * abs(x), .44 - .10 * abs(x) ** 2, .13])));
  const top = wing(flap, span.map(x => [x, 1.866, 1.462, .262, .44]));
  const [face, belly] = split(top, (_x, _y, _z, _nx, ny) => .1 - ny);
  kit.paint(face, 'flap');
  kit.paint(belly, 'belly');
  // Trailing gurney.
  kit.carbon(move(box(1.452, .026, .005), pose(0, 1.582, 2.106, -.2)));
  const end = [[1.425, 1.352], [1.455, 1.452], [1.80, 1.545], [2.105, 1.618], [2.150, 1.612], [2.150, 1.425], [2.052, 1.222], [1.99, 1.185], [1.715, 1.185], [1.64, 1.245], [1.575, 1.325]];
  const fin = blade(rounded(end, .014, 4), .735, .012, .003), [inboard, outboard] = split(fin, (_x, _y, _z, nx) => nx - .7);
  both.paint(outboard, 'endRight');
  both.carbon(inboard);
  for (const y of [1.285, 1.315]) both.carbon(blade([[1.98, y], [2.10, y + .035], [2.11, y + .046], [1.98, y + .010]], .745, .014, .001));
  // End plates stand on blended legs; twin pylons carry the middle.
  const leg = foil(.16, 0, 8);
  both.carbon(crease(outward(surface(leg.length - 1, 8, (_u, v, k) => {
    const [c, h] = leg[k], x = lerp(.595, .735, 1 - (1 - v) ** 2.2), y = lerp(1.085, 1.215, v ** 1.5);
    return [x - h * .16 * v, y + h * .16 * (1 - v), lerp(1.60, 1.72, v) + c * lerp(.17, .24, v)];
  })), 50));
  both.carbon(blade([[1.36, 1.30], [1.40, 1.385], [1.56, 1.425], [1.70, 1.44], [1.62, 1.33], [1.58, 1.22], [1.50, 1.22]], .235, .010, .003));
  for (const x of [0, .36]) (x ? both : kit).carbon(blade([[1.56, 1.42], [1.70, 1.50], [1.88, 1.545], [1.965, 1.535], [1.90, 1.475], [1.80, 1.44]], x, .007, .002));
  // High stop lamp tucked under the main plane.
  kit.trim(move(box(.36, .022, .04), pose(0, 1.327, 1.50)), '#0a0b0c');
  kit.brake(move(box(.33, .011, .006), pose(0, 1.327, 1.522)));
}

function buildFittings({ kit, both }, wall) {
  // Mirrors on blade stalks.
  const cup = move(pebble(.088, .056, .062, .62, 16), pose(.862, 1.020, -.375, 0, -.10));
  const [shellFront, glass] = split(cup, (_x, _y, z) => z + .345);
  both.paint(split(shellFront, (_x, y) => 1.006 - y)[0], 'ivory');
  both.carbon(split(shellFront, (_x, y) => 1.006 - y)[1]);
  both.metal(move(pebble(.078, .046, .004, .55, 10), pose(.862, 1.020, -.342, 0, -.10)), '#9aa4ab');
  both.trim(split(glass, (_x, _y, z) => z + .338)[0], '#0a0b0c');
  both.carbon(blade([[-.44, .955], [-.36, .955], [-.355, .985], [-.42, .985]], .775, .10, .003));

  // Door pulls, tow loops, jack points, bonnet pins.
  const pull = probe(wall, 0, .805, .40);
  both.paint(move(pebble(.010, .013, .070, .6, 10), pose(pull.at[0] + .006, .805, .40)), 'black');
  kit.trim(move(solid(new THREE.TorusGeometry(.036, .0085, 8, 20, PI * 1.25)), pose(.34, .215, -2.115, 0, PI / 2 - .15, -.4)), '#dc3016');
  kit.trim(move(solid(new THREE.TorusGeometry(.036, .0085, 8, 20, PI * 1.25)), pose(-.41, .400, 2.045, 0, -PI / 2, -.7)), '#dc3016');
  for (const [x, z] of [[.36, -1.84], [.62, -.90]]) {
    const y = deck(x, z);
    both.metal(move(rod([0, 0, 0], [0, .010, 0], .0065, 10), pose(x, y, z)), '#b9bbbd');
    both.metal(move(rod([-.016, .007, 0], [.016, .007, 0], .0022, 6), pose(x, y, z, 0, .5)), '#d4d5d6');
  }

  // Exhaust, blued towards the tip.
  const tail = [.355, .305, 2.045], outlet = pose(...tail, 0, -PI / 2, 0).multiply(new THREE.Matrix4().makeScale(1, .82, 1.25));
  kit.metal(move(lathe([[-.10, .050], [.055, .052], [.060, .050], [.055, .046]], 32), outlet), '#8e867e');
  kit.metal(move(lathe([[.028, .0525], [.056, .0532], [.0612, .0502]], 32), outlet), '#4f5f86');
  kit.trim(move(lathe([[.055, .046], [-.09, .044], [-.09, 0]], 24), outlet), '#050403');

  // Number plate and rain lamp.
  const plate = extrude([[-.258, -.055], [.258, -.055], [.258, .055], [-.258, .055]], .006, .0015);
  const seat = probe(wall, 2, .30, .588).at[2];
  const registration = solid(plate), tag = move(registration, pose(0, .588, seat + .001));
  // The plate is painted flat in its own space, then hung on the bumper.
  tag.local = registration.p;
  kit.paint(tag, 'plate');
  const mid = probe(wall, 2, .02, .435).at[2];
  kit.trim(move(pebble(.082, .036, .02, .35, 10), pose(0, .435, mid)), '#070808');
  for (let k = 0; k < 6; k++) for (let j = 0; j < 2; j++)
    kit.light(move(box(.015, .015, .006), pose(-.0525 + .021 * k, .4245 + .021 * j, mid + .019)), '#ff1405', 3.2);

  // Mudflaps, hung just behind the tyres.
  const flapShape = extrude([[-.125, -.27], [.125, -.27], [.135, -.24], [.135, 0], [-.135, 0], [-.135, -.24]], .005, .001);
  for (const [z, y] of [[-.862, .345], [1.735, .345]]) for (const s of [-1, 1]) {
    const sheet = solid(flapShape.clone()), hung = move(sheet, pose(s * .800, y, z, -.10));
    hung.local = sheet.p;
    kit.paint(hung, 'mudflap');
  }

  // Aerials.
  kit.trim(rod([.30, roof(.30, 1.02), 1.02], [.31, roof(.3, 1.02) + .30, 1.20], .0042, 6, .0022), '#0b0c0d');
  kit.trim(move(pebble(.014, .012, .022, .7, 8), pose(.30, roof(.30, 1.02) + .006, 1.02)), '#0b0c0d');
  kit.carbon(blade([[.98, roof(0, .98) - .01], [1.02, roof(0, 1.0) + .03], [1.10, roof(0, 1.0) + .058], [1.15, roof(0, 1.0) + .056], [1.17, roof(0, 1.17) - .01]], -.30, .014, .004));
}

// ----------------------------------------------------------------- wheels

// Outer face towards +X, axle at the origin.
function tyreTexture() {
  const w = 1024, h = 512, ink = canvas(w, h), relief = canvas(w, h);
  ink.fillStyle = '#131415'; ink.fillRect(0, 0, w, h);
  relief.fillStyle = '#808080'; relief.fillRect(0, 0, w, h);
  const top = h * .31, bottom = h * .69, rng = random(33);
  // Wet pattern: rain channels and swept sipes. Drawn with wraparound.
  const groove = (points, width, dark = '#050505') => {
    for (const [ctx, style] of [[ink, dark], [relief, '#101010']]) for (const shift of [-w, 0, w]) {
      ctx.strokeStyle = style; ctx.lineWidth = width; ctx.lineJoin = 'round';
      ctx.beginPath();
      points.forEach(([x, y], k) => k ? ctx.lineTo(x + shift, y) : ctx.moveTo(x + shift, y));
      ctx.stroke();
    }
  };
  for (const t of [.27, .5, .73]) groove([[0, lerp(top, bottom, t)], [w, lerp(top, bottom, t)]], 11);
  for (let k = 0; k < 16; k++) {
    const x = k * w / 16;
    groove([[x, h * .5], [x + 26, lerp(top, bottom, .27)], [x + 38, top - 8]], 6);
    groove([[x + 32, h * .5], [x + 58, lerp(top, bottom, .73)], [x + 70, bottom + 8]], 6);
    groove([[x + 34, lerp(top, bottom, .16)], [x + 60, top - 2]], 3);
    groove([[x + 66, lerp(top, bottom, .84)], [x + 92, bottom + 2]], 3);
  }
  for (const y of [.05, .09, .27, .73, .91, .95]) { relief.fillStyle = '#a0a0a0'; relief.fillRect(0, y * h, w, 2); }
  // Sidewall lettering, one word per quarter turn on each side.
  for (const [y, outer] of [[h * .82, false], [h * .18, true]]) for (const [ctx, css] of [[ink, '#c9c3b6'], [relief, '#d8d8d8']]) {
    ctx.save();
    ctx.translate(w / 2, y);
    ctx.scale(outer ? 1.25 : -1.25, outer ? -1 : 1);
    ctx.strokeStyle = css; ctx.lineWidth = 10; ctx.lineJoin = 'miter'; ctx.miterLimit = 3;
    let x = -170;
    for (const ch of 'SIGNAL') {
      const [width, ...strokes] = GLYPHS[ch];
      for (const stroke of strokes) {
        ctx.beginPath();
        stroke.forEach(([a, b], k) => k ? ctx.lineTo(x + a * 40, -20 + b * 40) : ctx.moveTo(x + a * 40, -20 + b * 40));
        ctx.stroke();
      }
      x += width * 40 + 25;
    }
    ctx.restore();
  }
  // Road film on the shoulders and a scrubbed tread.
  for (let k = 0; k < 2600; k++) {
    const y = rng() * h, shoulder = 1 - smoothstep(Math.min(abs(y - top), abs(y - bottom)), 0, 60);
    ink.fillStyle = 'rgba(88,76,62,' + (.05 + .30 * shoulder * rng()) + ')';
    ink.fillRect(rng() * w, y, 1 + 3 * rng(), 1 + 2 * rng());
  }
  // At speed the eye only sees each ring's average.
  const smear = canvas(4, h), pixels = ink.getImageData(0, 0, w, h).data, line = smear.createImageData(4, h);
  for (let y = 0; y < h; y++) for (let c = 0; c < 3; c++) {
    let sum = 0;
    for (let x = 0; x < w; x += 4) sum += pixels[4 * (y * w + x) + c];
    for (let x = 0; x < 4; x++) { line.data[4 * (y * 4 + x) + c] = sum / (w / 4); line.data[4 * (y * 4 + x) + 3] = 255; }
  }
  smear.putImageData(line, 0, 0);
  const wrap = t => { t.wrapS = THREE.RepeatWrapping; return t; };
  return { still: wrap(texture(ink)), blurred: wrap(texture(smear)), relief: wrap(texture(relief, false)) };
}

function buildTyre() {
  const half = [[0, .3300], [.050, .3296], [.092, .3272], [.108, .3205], [.1165, .305], [.1185, .287], [.1135, .264], [.1025, .243], [.098, .232]];
  const profile = [...half.slice(1).reverse().map(([x, r]) => [-x, r]), ...half], reach = [0];
  for (let k = 1; k < profile.length; k++) reach.push(reach[k-1] + hypot(profile[k][0] - profile[k-1][0], profile[k][1] - profile[k-1][1]));
  const m = shade(surface(profile.length - 1, 72, (_u, v, i) => {
    const [x, r] = profile[i], a = -v * TAU;
    return [x, r * cos(a), r * sin(a)];
  })), g = new THREE.BufferGeometry(), uv = [];
  for (let i = 0; i < profile.length; i++) for (let j = 0; j <= 72; j++) uv.push(j / 72 * 4, reach[i] / reach.at(-1));
  g.setAttribute('position', new THREE.Float32BufferAttribute(m.p, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(m.n, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(m.i);
  return g;
}

const SPOKES = 7;
function buildRim() {
  const face = batch(), white = linear('#c9c0b1'), graphite = linear('#1b1e21'), red = linear('#c92a10'), steel = linear('#8d9194');
  // Brake dust gathers inboard, where little light reaches.
  const add = (m, c) => face.add(m, (p, _n, k) => c.map(v => v * lerp(.16, 1, smoothstep(p[k], .012, .074))));
  add(flip(lathe([[-.108, .236], [-.100, .226], [-.02, .206], [.062, .213], [.086, .2245]], 72)), steel);
  add(lathe([[.086, .2245], [.100, .2275], [.108, .2325], [.108, .2375], [.100, .2395]], 72), white);
  add(lathe([[.1015, .2285], [.1062, .2316]].map(([x, r]) => [x + .0009, r]), 72), red);
  // Paired spokes, dished towards the hub, flaring into the rim.
  const section = [[-1, -.030], [-1, -.006], [-.62, 0], [.62, 0], [1, -.006], [1, -.030]];
  for (let k = 0; k < SPOKES; k++) for (const s of [-1, 1]) {
    const m = surface(section.length - 1, 10, (_u, v, i) => {
      const r = lerp(.040, .2245, v), a = k * TAU / SPOKES + s * lerp(.27, .105, v ** .45);
      const w = lerp(.0125, .0078, smoothstep(v, 0, .6)) + .006 * smoothstep(v, .80, 1);
      const [t, d] = section[i], x = lerp(.050, .088, v ** 1.7) + d * lerp(1, .8, v), q = t * w;
      return [x, r * cos(a) - q * sin(a), r * sin(a) + q * cos(a)];
    });
    add(crease(outwardX(m), 24), white);
  }
  add(lathe([[.020, .062], [.050, .060], [.058, .055], [.059, .036]], 36), white);
  add(lathe([[.059, .036], [.052, .034], [.050, 0]], 28), graphite);
  add(lathe([[.050, .024], [.074, .023], [.080, .019], [.080, .013], [.070, .011], [.070, 0]], 6, 20), red);
  for (let k = 0; k < 5; k++) {
    const a = k * TAU / 5 + .3;
    add(move(lathe([[.050, .0085], [.066, .0080], [.068, .005], [.068, 0]], 6, 20), pose(0, .046 * cos(a), .046 * sin(a))), steel);
  }
  add(rod([.080, .206, .012], [.098, .200, .014], .0035, 6), steel);
  return face;
}
// Spoke faces point outboard whichever way the ribbon was wound.
function outwardX(m) {
  let x = 0;
  for (let k = 0; k < m.i.length; k += 3) {
    const f = facet(m.p, 3*m.i[k], 3*m.i[k+1], 3*m.i[k+2]);
    x += f[0];
  }
  return x < 0 ? flip({ ...m, n: m.p.map(() => 0) }) : m;
}

// What a turning wheel leaves on the shutter: the spokes' coverage by radius.
function buildSweep() {
  const alloy = linear('#8a8378');
  const rings = [.040, .062, .066, .085, .110, .140, .170, .200, .216, .2245];
  const m = shade(outwardX(surface(rings.length - 1, 64, (_u, v, i) => {
    const r = rings[i], a = v * TAU, t = clamp((r - .040) / .1845, 0, 1);
    return [lerp(.050, .088, t ** 1.7) + .0015, r * cos(a), r * sin(a)];
  })));
  return { m, color(k) {
    const r = hypot(m.p[k+1], m.p[k+2]), cover = clamp(SPOKES * 2 * .0205 / (TAU * r) * (1 + .6 * smoothstep(r, .20, .2245)), 0, 1);
    return [...alloy, r < .064 ? 1 : clamp(cover * 1.25, 0, 1)];
  } };
}

function buildHub() {
  const g = batch(), add = (m, css) => { const c = linear(css); g.add(m, () => c); };
  add(lathe([[-.02, .080], [.022, .078], [.026, .070], [.026, 0]], 30), '#2a2c2e');
  // Caliper ahead of the axle.
  const jaw = [];
  for (let k = 0; k <= 8; k++) { const a = lerp(-.52, .52, k / 8); jaw.push([-cos(a) * .198, sin(a) * .198]); }
  for (let k = 8; k >= 0; k--) { const a = lerp(-.46, .46, k / 8); jaw.push([-cos(a) * .118, sin(a) * .118]); }
  add(blade(jaw, .012, .084, .008), '#c92c12');
  for (const y of [-.05, 0, .05]) add(move(lathe([[0, .016], [.004, .015], [.004, 0]], 16), pose(.053, y, -.158)), '#8a8d90');
  add(rod([-.02, 0, 0], [-.30, .02, 0], .022, 10), '#25282a');
  add(rod([-.05, .05, .05], [-.13, .38, .06], .027, 12), '#33373b');
  add(rod([-.04, -.07, 0], [-.32, -.10, .09], .016, 8), '#25282a');
  add(rod([-.04, -.07, 0], [-.32, -.10, -.10], .016, 8), '#25282a');
  return g;
}

function buildWheels() {
  const tyres = tyreTexture();
  const rubber = new THREE.MeshStandardMaterial({ map: tyres.still, bumpMap: tyres.relief, bumpScale: 1, roughness: .74 });
  const instance = (g, material) => {
    const mesh = new THREE.InstancedMesh(g, material, 4);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    return mesh;
  };
  const alloy = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: .40, metalness: .55, clearcoat: .6, clearcoatRoughness: .14 });
  const sweepInk = new THREE.MeshStandardMaterial({ vertexColors: true, transparent: true, opacity: 0, roughness: .5, metalness: .1, depthWrite: false });
  const iron = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .46, metalness: .55 });
  const disc = new THREE.MeshStandardMaterial({ color: '#34322f', roughness: .42, metalness: .85, emissive: '#ff3a06', emissiveIntensity: 0 });
  const sweep = buildSweep(), swept = batch();
  swept.add(sweep.m, (_p, _n, k) => sweep.color(k));
  const rotor = batch();
  rotor.add(lathe([[-.014, .105], [-.014, .176], [.014, .176], [.014, .105], [.018, .102], [.018, .078]], 56));
  return {
    tyres, rubber, sweepInk, disc,
    tyre: instance(buildTyre(), rubber),
    rim: instance(buildRim().mesh().geometry, alloy),
    sweep: instance(swept.mesh(undefined, 4).geometry, sweepInk),
    hub: instance(buildHub().mesh().geometry, iron),
    rotor: instance(rotor.mesh().geometry, disc),
  };
}

// ------------------------------------------------------------------- car

function materials() {
  const skin = painter(SIZE);
  paintSide(skin, 'right');
  paintSide(skin, 'left');
  paintRear(skin); paintFront(skin); paintTop(skin); paintParts(skin);
  for (const [name, [x, y]] of Object.entries(swatches)) {
    const [css, coat, rough, metal] = paints[name];
    skin.layers.forEach(([ctx, k], which) => {
      ctx.setTransform(k, 0, 0, k, 0, 0);
      ctx.globalAlpha = 1;
      ctx.fillStyle = which ? 'rgb(' + [coat, rough, metal].map(v => Math.round(v * 255)) + ')' : css;
      ctx.fillRect(x, y, 60, 60);
    });
  }
  const [color, finish] = skin.layers.map(([ctx], k) => texture(ctx, !k));
  const beads = rain(512, 520, 5), weave = twill(), wetCarbon = beads.clone();
  beads.repeat.set(22, 22);
  wetCarbon.repeat.set(.11, .11);
  // Reflections are added at full strength; opacity only dims what is behind.
  const pane = { transparent: true, depthWrite: false, fog: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor };
  return {
    paint: new THREE.MeshPhysicalMaterial({
      map: color, vertexColors: true, roughnessMap: finish, metalnessMap: finish, clearcoatMap: finish,
      roughness: 1, metalness: 1, clearcoat: 1, clearcoatRoughness: .045,
      clearcoatNormalMap: beads, clearcoatNormalScale: new THREE.Vector2(.55, .55),
    }),
    carbon: new THREE.MeshPhysicalMaterial({
      map: weave, vertexColors: true, roughness: .46, metalness: .35, clearcoat: .9, clearcoatRoughness: .10,
      clearcoatNormalMap: wetCarbon, clearcoatNormalScale: new THREE.Vector2(.35, .35),
    }),
    trim: new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .66 }),
    metal: new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .28, metalness: 1 }),
    glass: new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: .025, ior: 1.6, ...pane }),
    light: new THREE.MeshBasicMaterial({ vertexColors: true }),
    brake: new THREE.MeshBasicMaterial({ color: '#ff0d03' }),
  };
}

export function createCar() {
  const root = new THREE.Group(), chassis = new THREE.Group();
  root.name = 'rally-car';
  chassis.name = 'chassis';
  root.add(chassis);

  const shop = workshop();
  const wall = buildBody(shop);
  buildCabin(shop);
  buildInterior(shop);
  buildAero(shop);
  buildFittings(shop, wall);

  const inks = materials();
  for (const [name, part] of Object.entries(shop.parts)) {
    const mesh = part.mesh(inks[name], name === 'glass' ? 4 : 3);
    mesh.name = name;
    if (name === 'glass' || name === 'light' || name === 'brake') mesh.castShadow = mesh.receiveShadow = false;
    chassis.add(mesh);
  }
  const wheels = buildWheels();
  for (const name of ['tyre', 'rim', 'sweep', 'hub', 'rotor']) {
    wheels[name].name = name;
    root.add(wheels[name]);
  }
  wheels.sweep.castShadow = false;

  const stop = new THREE.Color('#ff0d03');
  const euler = new THREE.Euler(0, 0, 0, 'YZX'), turn = new THREE.Matrix4();
  let roll = 0, clock = null, pace = 0;

  function update({ speed, wheel, yaw, pedal, time }) {
    // Distance between poses, forwards or backwards, so scrubbing rolls true.
    if (clock !== null) roll = (roll + (time - clock) * (speed + pace) / 2 / RADIUS) % TAU;
    clock = time;
    pace = speed;

    const load = clamp(yaw * speed, -11, 11), rush = Math.min(speed / 26, 1);
    const shake = sin(time * 23.1) * .5 + sin(time * 37.7 + 1.3) * .3 + sin(time * 61.3 + .4) * .2;
    const sway = sin(time * 17.3 + 2.1) * .6 + sin(time * 29.9) * .4;
    chassis.position.y = -.004 * rush + .0022 * rush * shake;
    chassis.rotation.set(.0062 * pedal * (pedal < 0 ? 1.7 : 1) + .0007 * rush * sway, 0, .0026 * load + .0008 * rush * shake);

    for (let k = 0; k < 4; k++) {
      const right = k & 1, front = k < 2, camber = right ? .028 : -.028;
      euler.set(0, (right ? 0 : PI) - (front ? wheel : 0), right ? camber : -camber);
      turn.makeRotationFromEuler(euler).setPosition(right ? HUB : -HUB, RADIUS, front ? -AXLE : AXLE);
      wheels.hub.setMatrixAt(k, turn);
      wheels.rotor.setMatrixAt(k, turn);
      wheels.sweep.setMatrixAt(k, turn);
      euler.x = right ? -roll : roll;
      turn.makeRotationFromEuler(euler).setPosition(right ? HUB : -HUB, RADIUS, front ? -AXLE : AXLE);
      wheels.tyre.setMatrixAt(k, turn);
      wheels.rim.setMatrixAt(k, turn);
    }
    for (const name of ['tyre', 'rim', 'sweep', 'hub', 'rotor']) wheels[name].instanceMatrix.needsUpdate = true;

    // Spokes give way to their sweep as they outrun the frame rate.
    const blur = smoothstep(speed, 3.5, 9);
    wheels.sweepInk.opacity = blur;
    wheels.sweep.visible = blur > 0;
    wheels.rubber.map = blur > .5 ? wheels.tyres.blurred : wheels.tyres.still;
    wheels.rubber.bumpScale = 1 - blur;

    const braking = smoothstep(-pedal, .02, .12);
    inks.brake.color.copy(stop).multiplyScalar(lerp(.5, 6.5, braking));
    wheels.disc.emissiveIntensity = 1.5 * smoothstep(-pedal, .15, 1) * smoothstep(speed, 6, 24);
  }
  update({ speed: 0, wheel: 0, yaw: 0, pedal: 0, time: 0 });
  clock = null;
  return { root, update };
}
