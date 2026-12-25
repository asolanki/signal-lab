// Wet tarmac, gravel verges and roadside furniture for one rally stage.
//
// Textures in ./asphalt are local. The tarmac and verge maps are repacked from CC0 scans on
// polyhaven.com: "Worn Asphalt", "Asphalt Pit Lane" and "Brown Mud Rocks 01". The puddle, crack,
// steel and sign maps are original; the wordmark is set in Barlow Condensed (OFL).
import * as THREE from 'three';
import { mergeGeometries, mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';

// Everything is in metres. "lat" is the signed offset from the centreline, positive to the right.
const LEAD = 50; // road drawn behind the start line
const FINISH = 600;
const RAIL_LAT = 6.2;
const RAIL_Y = 0.6;
const STAGE_END = 624; // beyond this the run-off may cross an earlier part of the stage
const ATLAS = { width: 2048, height: 768, gantry: [1, 1, 2046, 190], banner: [1, 209, 1022, 254], chevron: [1041, 209, 510, 510] };

const { clamp, lerp, smoothstep } = THREE.MathUtils;

/* Shared textures and materials, kept across stages */

const loader = new THREE.TextureLoader();
const pending = [];

function texture(file, srgb = false, anisotropy = 8) {
  let map;
  pending.push(new Promise((resolve, reject) => {
    const url = new URL(`./asphalt/${file}`, import.meta.url).href;
    map = loader.load(url, resolve, undefined, () => reject(new Error(`Could not load ${url}`)));
  }));
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = anisotropy;
  if (srgb) map.colorSpace = THREE.SRGBColorSpace;
  return map;
}

const maps = {
  tarmacNormal: texture('tarmac-normal.jpg'),
  tarmacData: texture('tarmac-data.jpg'), // R tone, G roughness, B height
  macro: texture('road-macro.jpg', false, 16), // R water level, G mottling, B streaks; 10 x 128 m
  marks: texture('road-marks.jpg', false, 16), // R cracks, G sealant, B patches as distances; 10 x 40 m
  vergeColor: texture('verge-color.jpg', true),
  vergeNormal: texture('verge-normal.jpg'),
  vergeData: texture('verge-data.jpg'), // R occlusion, G roughness, B height
  steelColor: texture('steel-color.jpg', true),
  steelRough: texture('steel-rough.jpg'),
  signs: texture('signs.jpg', true),
};

/** Resolves once every texture has loaded. createRoad works before then, but untextured. */
export const roadReady = Promise.all(pending);

/** Live art-direction uniforms: share of the road under standing water, grit relief, dry tone. */
export const roadLook = {
  water: { value: 0.2 },
  relief: { value: 1 },
  tone: { value: new THREE.Color(0.07, 0.0715, 0.0745) },
};

const SURFACE_VERTEX_PARS = /* glsl */`
attribute vec2 aRoad;
varying vec2 vRoad;
varying vec3 vRoadWorld;
#ifdef ROAD_FLOW
  attribute vec3 aFlow;
  varying vec3 vFlow;
#endif
`;

const SURFACE_VERTEX = /* glsl */`
#include <begin_vertex>
vRoad = aRoad;
vRoadWorld = (modelMatrix * vec4(position, 1.0)).xyz;
#ifdef ROAD_FLOW
  vFlow = aFlow;
#endif
`;

const SURFACE_PARS = /* glsl */`
uniform sampler2D tRoadMacro;
uniform sampler2D tRoadNormal;
uniform sampler2D tRoadData;
varying vec2 vRoad;
varying vec3 vRoadWorld;
// A second, rotated and rescaled copy of each scan hides its repeat.
const mat2 ROAD_TURN = mat2(0.8, -0.6, 0.6, 0.8);

// Relief lost to minification comes back as roughness, so distant grit glows instead of sparkling.
float roadRoughness(float rough, vec3 n, float keep) {
  float len = clamp(length(n), 0.3, 1.0);
  float r2 = rough * rough;
  return clamp(sqrt(sqrt(r2 * r2 + (1.0 - len) / len * 0.55 * keep)), 0.05, 1.0);
}
`;

const TARMAC_PARS = /* glsl */`
uniform sampler2D tRoadMarks;
uniform float uRoadWater;
uniform float uRoadRelief;
uniform vec3 uRoadTone;
varying vec3 vFlow;

float wheelTracks(float lat, float centre, float width) {
  float d = (abs(lat - centre) - 0.78) / width;
  return exp(-d * d);
}
// Box-filtered painted line: stays stable when narrower than a pixel.
float painted(float d, float halfWidth, float aa) {
  return clamp((halfWidth - d) / aa + 0.5, 0.0, 1.0) * min(1.0, 2.0 * halfWidth / aa);
}
`;

const TARMAC_SURFACE = /* glsl */`
float rLat = vRoad.x;
float rAlong = vRoad.y;
float rEdge = abs(rLat);
float rLatAA = max(fwidth(rLat), 1e-4);
float rAlongAA = max(fwidth(rAlong), 1e-4);
vec2 rPlan = vec2(vRoadWorld.x, -vRoadWorld.z);
vec2 rTurned = ROAD_TURN * rPlan;
vec3 rMacro = texture2D(tRoadMacro, vec2(rLat * 0.1 + 0.5, rAlong / 128.0)).rgb;
vec3 rMarks = texture2D(tRoadMarks, vec2(rLat * 0.1 + 0.5, rAlong / 40.0)).rgb;
vec3 rDataA = texture2D(tRoadData, rPlan / 2.05).rgb;
vec3 rDataB = texture2D(tRoadData, rTurned / 3.35).rgb;
vec3 rNormA = texture2D(tRoadNormal, rPlan / 2.05).xyz * 2.0 - 1.0;
vec3 rNormB = texture2D(tRoadNormal, rTurned / 3.35).xyz * 2.0 - 1.0;
rNormB.xy = rNormB.xy * ROAD_TURN;
float rBlend = smoothstep(0.3, 0.7, rMacro.g + (rDataB.b - rDataA.b) * 0.35);
vec3 rData = mix(rDataA, rDataB, rBlend);
vec3 rN = mix(rNormA, rNormB, rBlend);
float rTone = rData.r * rData.r * 4.0;
float rHeight = rData.b;

// Age: cracks, bitumen sealant and saw-cut repair patches.
float rPatch = smoothstep(0.46, 0.54, rMarks.b);
float rCut = smoothstep(0.80, 0.95, 1.0 - abs(rMarks.b * 2.0 - 1.0));
float rCrack = max(smoothstep(0.80, 0.92, rMarks.r) * (1.0 - rPatch), rCut * 0.6);
float rSeal = smoothstep(0.52, 0.62, rMarks.g);

// Rubber: worn wheel paths following the racing line, and dark braking marks into each bend.
float rStreak = smoothstep(0.25, 0.70, rMacro.b);
float rWidth = rLatAA * 0.7;
float rTrack = max(max(
  wheelTracks(rLat, vFlow.x + 0.12 * sin(rAlong * 0.05), 0.17 + rWidth),
  0.6 * wheelTracks(rLat, vFlow.x * 0.7 + 0.55 + 0.12 * sin(rAlong * 0.05 + 1.7), 0.13 + rWidth)),
  0.5 * wheelTracks(rLat, vFlow.x * -0.25 - 1.6 + 0.12 * sin(rAlong * 0.05 - 4.8), 0.15 + rWidth));
rTrack *= 0.35 + 0.65 * rStreak;
float rSkid = max(
  wheelTracks(rLat, vFlow.x * 1.15 + 0.10 * sin(rAlong * 0.11), 0.085 + rWidth),
  0.8 * wheelTracks(rLat, vFlow.x * 0.85 - 0.45 + 0.14 * sin(rAlong * 0.07 + 2.0), 0.07 + rWidth));
rSkid *= vFlow.y * (0.4 + 0.6 * rStreak);

// Water finds the low ground first, so aggregate breaks the shoreline.
float rLevel = rMacro.r - 1.0 + uRoadWater - (rHeight - 0.5) * 0.13 + rCrack * 0.08 - rPatch * 0.05;
float rLevelAA = min(fwidth(rLevel), 0.1);
float roadPool = smoothstep(-rLevelAA, 0.05 + rLevelAA, rLevel) * step(0.001, uRoadWater);
float roadFilm = smoothstep(-0.17, 0.0, rLevel);
float rDamp = smoothstep(-0.70, -0.10, rLevel);

vec3 rAlbedo = uRoadTone * rTone * 1.25 * (0.72 + 0.5 * rMacro.g);
rAlbedo *= (1.0 - 0.38 * rTrack) * (1.0 - 0.62 * rSkid) * (1.0 - 0.3 * rPatch) * (1.0 - 0.82 * rCrack);
rAlbedo = mix(rAlbedo, vec3(0.012, 0.012, 0.013), rSeal * 0.8);

// Silt washed in from the verge, dragged further across where cars cut the inside of a bend.
float rCutIn = smoothstep(0.15, 1.0, vFlow.z * sign(rLat)) * smoothstep(0.0, 1.0, rEdge);
float rDirt = 0.65 * smoothstep(4.0 - 1.5 * rCutIn, 5.05 - 0.4 * rCutIn,
  rEdge + (rMacro.b - 0.5) * 0.8 + (rMacro.g - 0.5) * 0.5);
rAlbedo = mix(rAlbedo, vec3(0.085, 0.064, 0.043) * (0.6 + 0.6 * rTone), rDirt);

// Faded paint: edge stripes, start line and a finish checker. Traffic wears it off the high stones.
float rPaint = painted(abs(rEdge - 4.62 - (rMacro.g - 0.5) * 0.03), 0.06, rLatAA);
float rAcross = painted(rEdge, 4.45, rLatAA);
rPaint = max(rPaint, painted(abs(rAlong - 2.9), 0.07, rAlongAA) * rAcross);
vec2 rCells = sin(vec2(rLat, rAlong - ${FINISH.toFixed(1)}) * PI2);
float rCheck = rCells.x * rCells.y;
rCheck = clamp(rCheck / max(fwidth(rCheck), 0.02) + 0.5, 0.0, 1.0);
rPaint = max(rPaint, rCheck * painted(abs(rAlong - ${FINISH.toFixed(1)}), 0.5, rAlongAA) * rAcross);
rPaint *= smoothstep(0.18, 0.5, 1.02 - rHeight * 0.55 - (1.0 - rMacro.g) * 0.62 + (rMacro.b - 0.5) * 0.2)
  * (1.0 - rCrack) * (1.0 - 0.45 * rTrack) * (1.0 - 0.6 * rDirt);
rAlbedo = mix(rAlbedo, vec3(0.56, 0.55, 0.51) * (0.75 + 0.25 * rTone), rPaint);

rAlbedo *= 1.0 - 0.5 * rDamp - 0.12 * roadFilm;
diffuseColor.rgb *= rAlbedo;

float rRough = mix(0.78, 0.42, rDamp);
rRough = mix(rRough, 0.13, 0.62 * roadFilm) + (rData.g - 0.5) * 0.25 - 0.10 * rTrack - 0.12 * rSkid + 0.08 * (rPatch + rDirt);
rRough = mix(mix(rRough, 0.28, rSeal * 0.6), 0.45, rPaint * 0.6);
rRough = roadRoughness(mix(rRough, 0.05, roadPool), rN, 1.0 - roadPool);

float rRelief = uRoadRelief * mix(1.0, 0.55, rDamp) * (1.0 - 0.6 * roadFilm) * (1.0 - roadPool)
  * (1.0 - 0.6 * rSeal) * (1.0 - 0.3 * rTrack);
vec2 rRipple = (rMacro.gb - 0.5) * vec2(0.012, 0.008) * roadPool;
vec3 roadNormal = normalize(vec3(rN.x * rRelief + rRipple.x, max(rN.z, 0.2), -rN.y * rRelief - rRipple.y));
`;

const VERGE_SURFACE = /* glsl */`
float rEdge = abs(vRoad.x);
vec2 rPlan = vec2(vRoadWorld.x, -vRoadWorld.z);
vec2 rTurned = ROAD_TURN * rPlan;
vec3 rMacro = texture2D(tRoadMacro, vec2(rEdge * 0.1, vRoad.y / 61.0 + step(0.0, vRoad.x) * 0.43)).rgb;
vec3 rDataA = texture2D(tRoadData, rPlan / 1.35).rgb;
vec3 rDataB = texture2D(tRoadData, rTurned / 2.7).rgb;
vec3 rNormA = texture2D(tRoadNormal, rPlan / 1.35).xyz * 2.0 - 1.0;
vec3 rNormB = texture2D(tRoadNormal, rTurned / 2.7).xyz * 2.0 - 1.0;
rNormB.xy = rNormB.xy * ROAD_TURN;
float rBlend = smoothstep(0.35, 0.65, rMacro.g + (rDataB.b - rDataA.b) * 0.5);
vec3 rData = mix(rDataA, rDataB, rBlend);
vec3 rN = mix(rNormA, rNormB, rBlend);
vec3 rAlbedo = mix(texture2D(tRoadColor, rPlan / 1.35).rgb, texture2D(tRoadColor, rTurned / 2.7).rgb, rBlend);
float rHeight = rData.b;

// Loose stones spill over the tarmac on one side and sink into the forest floor on the other.
float rGrain = (rMacro.g - 0.5) * 0.34 + (rMacro.b - 0.5) * 0.22 + (rHeight - 0.5) * 0.3;
float rInner = max(smoothstep(0.0, 0.16, rEdge - 4.93 + rGrain), smoothstep(5.08, 5.2, rEdge))
  * smoothstep(4.6, 4.72, rEdge);
float rOuter = smoothstep(0.0, 0.35, 7.02 - rEdge + rGrain * 1.2) * (1.0 - smoothstep(7.2, 7.3, rEdge));
diffuseColor.a *= rInner * rOuter;

// Fine mud collects between the stones, with standing water in the wheel rut.
float rRut = 1.0 - smoothstep(0.15, 0.55, abs(rEdge - 5.68));
float rMud = smoothstep(0.0, 0.28, rMacro.r - 0.42 + rRut * 0.18 - rHeight * 0.55);
float rWater = smoothstep(0.0, 0.07, rMacro.r - 0.98 + rRut * 0.24 - (rHeight - 0.4) * 0.3);
rAlbedo = mix(rAlbedo, vec3(0.058, 0.043, 0.029), rMud * 0.75);
rAlbedo *= mix(vec3(1.0), vec3(0.72, 0.80, 0.62), smoothstep(6.1, 7.1, rEdge));
rAlbedo *= mix(0.74, 0.5, max(rMud, rWater)) * (0.55 + 0.45 * rData.r);
diffuseColor.rgb *= rAlbedo;

float rRough = mix(0.45 + 0.4 * rData.g, 0.4, rMud);
rRough = roadRoughness(mix(rRough, 0.07, rWater), rN, 1.0 - rWater);
rN.xy *= mix(1.0, 0.45, rMud) * (1.0 - rWater);
`;

function patchSurface(shader, uniforms, pars, surface, normals) {
  Object.assign(shader.uniforms, uniforms);
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', `#include <common>\n${SURFACE_VERTEX_PARS}`)
    .replace('#include <begin_vertex>', SURFACE_VERTEX);
  shader.fragmentShader = shader.fragmentShader
    .replace('#include <common>', `#include <common>\n${SURFACE_PARS}\n${pars}`)
    .replace('#include <map_fragment>', surface)
    .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = roughness * rRough;')
    .replace('#include <normal_fragment_maps>', normals);
}

// One material per stage, so it can be patched again without stacking hooks. In its fragment
// shader these stay in scope from normal_fragment_maps onwards: roadPool (0..1 standing water),
// roadFilm (0..1 wet sheen around it), roadNormal (world space) and vRoadWorld (world position).
function tarmacMaterial() {
  const material = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 1, metalness: 0 });
  material.defines.ROAD_FLOW = '';
  material.onBeforeCompile = (shader) => patchSurface(shader, {
    tRoadMacro: { value: maps.macro },
    tRoadNormal: { value: maps.tarmacNormal },
    tRoadData: { value: maps.tarmacData },
    tRoadMarks: { value: maps.marks },
    uRoadWater: roadLook.water,
    uRoadRelief: roadLook.relief,
    uRoadTone: roadLook.tone,
  }, TARMAC_PARS, TARMAC_SURFACE, 'normal = normalize((viewMatrix * vec4(roadNormal, 0.0)).xyz);');
  return material;
}

const vergeMaterial = new THREE.MeshStandardMaterial({
  color: 0xffffff, roughness: 1, metalness: 0, transparent: true, alphaTest: 0.02,
  polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2,
});
vergeMaterial.onBeforeCompile = (shader) => patchSurface(shader, {
  tRoadMacro: { value: maps.macro },
  tRoadNormal: { value: maps.vergeNormal },
  tRoadData: { value: maps.vergeData },
  tRoadColor: { value: maps.vergeColor },
}, 'uniform sampler2D tRoadColor;', VERGE_SURFACE, `
  normal = normalize(normal * max(rN.z, 0.2) + mat3(viewMatrix) * vec3(rN.x, 0.0, -rN.y));`);

// Retroreflective sheeting returns the car's own headlights, which light sources alone don't model.
function retroreflective(material) {
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace('#include <emissivemap_fragment>', /* glsl */`
      #include <emissivemap_fragment>
      totalEmissiveRadiance *= pow2(saturate(dot(normal, normalize(vViewPosition))))
        / (1.0 + dot(vViewPosition, vViewPosition) * 4e-4);`);
  };
  return material;
}

const materials = {
  steel: new THREE.MeshStandardMaterial({
    map: maps.steelColor, roughnessMap: maps.steelRough, metalness: 0.82, side: THREE.DoubleSide,
  }),
  black: new THREE.MeshStandardMaterial({ color: 0x0c0d0e, roughness: 0.48, metalness: 0.2 }),
  plastic: new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.42 }),
  lens: retroreflective(new THREE.MeshStandardMaterial({
    color: 0x8a3806, roughness: 0.16, emissive: new THREE.Color(1, 0.4, 0.07), emissiveIntensity: 2.2,
  })),
  sign: retroreflective(new THREE.MeshStandardMaterial({
    map: maps.signs, roughness: 0.4, emissive: 0xffffff, emissiveMap: maps.signs, emissiveIntensity: 0.28,
    polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -4,
  })),
  fabric: new THREE.MeshStandardMaterial({
    map: maps.signs, roughness: 0.68, side: THREE.DoubleSide,
    // Low sun behind thin polyester shows through as a faint glow.
    emissive: 0xffffff, emissiveMap: maps.signs, emissiveIntensity: 0.07,
  }),
  lamp: new THREE.MeshStandardMaterial({ color: 0x000000, emissive: new THREE.Color(1, 0.74, 0.45), emissiveIntensity: 5 }),
  stone: new THREE.MeshStandardMaterial({ map: maps.vergeColor, roughness: 0.46 }),
  leaf: new THREE.MeshStandardMaterial({ roughness: 0.38, side: THREE.DoubleSide }),
};

/* Deterministic randomness */

function random(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function lattice(x, y) {
  let h = Math.imul(x, 0x9e3779b1) ^ Math.imul(y, 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 15), 0xc2b2ae35);
  return ((h ^ (h >>> 13)) >>> 0) / 2147483648 - 1;
}

/** Smooth value noise in -1..1 with one feature per unit. */
function noise(x, y) {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const u = smoothstep(x - x0, 0, 1);
  const v = smoothstep(y - y0, 0, 1);
  return lerp(
    lerp(lattice(x0, y0), lattice(x0 + 1, y0), u),
    lerp(lattice(x0, y0 + 1), lattice(x0 + 1, y0 + 1), u),
    v,
  );
}

/* Stage path */

function gaussian(source, sigma) {
  const reach = Math.ceil(sigma * 3);
  const last = source.length - 1;
  const kernel = Float32Array.from({ length: reach * 2 + 1 }, (_, i) => Math.exp(-0.5 * ((i - reach) / sigma) ** 2));
  const total = kernel.reduce((sum, w) => sum + w, 0);
  return Float32Array.from(source, (_, i) => {
    let sum = 0;
    for (let j = -reach; j <= reach; j++) sum += source[clamp(i + j, 0, last)] * kernel[j + reach];
    return sum / total;
  });
}

function tracePath(road) {
  const count = road.length / 2 + LEAD;
  const x = new Float32Array(count);
  const z = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const s = i - LEAD;
    x[i] = s < 0 ? road[0] + (road[2] - road[0]) * s : road[2 * s];
    z[i] = s < 0 ? road[1] + (road[3] - road[1]) * s : road[2 * s + 1];
  }
  const tx = new Float32Array(count);
  const tz = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const a = Math.max(0, i - 1);
    const b = Math.min(count - 1, i + 1);
    const length = Math.hypot(x[b] - x[a], z[b] - z[a]);
    tx[i] = (x[b] - x[a]) / length;
    tz[i] = (z[b] - z[a]) / length;
  }
  // Signed curvature in 1/m, positive for right-hand bends.
  const curve = new Float32Array(count);
  for (let i = 1; i < count - 1; i++) curve[i] = (tx[i - 1] * tz[i + 1] - tz[i - 1] * tx[i + 1]) / 2;

  function at(s, lat) {
    const i = clamp(Math.floor(s) + LEAD, 0, count - 2);
    const f = s + LEAD - i;
    const dx = lerp(tx[i], tx[i + 1], f);
    const dz = lerp(tz[i], tz[i + 1], f);
    return {
      x: lerp(x[i], x[i + 1], f) - dz * lat,
      z: lerp(z[i], z[i + 1], f) + dx * lat,
      yaw: Math.atan2(-dx, -dz), // turns local -Z to face along the road
    };
  }

  // The lead-in and run-off can cross the stage itself; nothing solid may stand on the other arm.
  function clearOfStage(s, p, gap) {
    if (s > -32 && s < STAGE_END) return true;
    for (let i = LEAD; i <= LEAD + STAGE_END; i++) {
      if (Math.abs(i - LEAD - s) > 30 && Math.hypot(x[i] - p.x, z[i] - p.z) < gap) return false;
    }
    return true;
  }

  const bends = [];
  for (let s = 0; s < FINISH - 12; s++) {
    const k = curve[s + LEAD];
    if (Math.abs(k) < 0.012) continue;
    const turn = Math.sign(k);
    const open = bends.at(-1);
    if (open?.turn === turn && open.to === s - 1) {
      open.to = s;
      open.angle += Math.abs(k);
    } else bends.push({ from: s, to: s, turn, angle: Math.abs(k) });
  }
  return { count, x, z, tx, tz, curve, at, clearOfStage, bends };
}

/* Ground ribbons */

// The run-off dips 2 cm so that, where it meets the stage, the stage surface wins cleanly.
const settle = (s) => -0.02 * (smoothstep(s, STAGE_END, STAGE_END + 8) + smoothstep(-s, 32, 40));

function ribbon(path, lats, height, flow) {
  const across = lats.length;
  const position = new Float32Array(path.count * across * 3);
  const roadCoord = new Float32Array(path.count * across * 2);
  const flowCoord = flow && new Float32Array(path.count * across * 3);
  const index = new Uint32Array((path.count - 1) * (across - 1) * 6);
  let v = 0;
  let t = 0;
  for (let i = 0; i < path.count; i++) {
    const s = i - LEAD;
    for (let j = 0; j < across; j++, v++) {
      const lat = lats[j];
      position[3 * v] = path.x[i] - path.tz[i] * lat;
      position[3 * v + 1] = settle(s) + height(s, lat);
      position[3 * v + 2] = path.z[i] + path.tx[i] * lat;
      roadCoord[2 * v] = lat;
      roadCoord[2 * v + 1] = s;
      if (flow) for (let c = 0; c < 3; c++) flowCoord[3 * v + c] = flow[c][i];
      if (i + 1 === path.count || j + 1 === across) continue;
      const far = v + across;
      index.set([v, v + 1, far, v + 1, far + 1, far], t);
      t += 6;
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(position, 3));
  geometry.setAttribute('aRoad', new THREE.BufferAttribute(roadCoord, 2));
  if (flow) geometry.setAttribute('aFlow', new THREE.BufferAttribute(flowCoord, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  geometry.computeVertexNormals();
  return geometry;
}

/** Racing line offset, braking-mark strength and signed bend tightness for every metre. */
function trafficFlow({ curve }) {
  const near = gaussian(curve, 9);
  const wide = gaussian(curve, 30);
  const tight = gaussian(curve.map(Math.abs), 5);
  const line = near.map((k, i) => clamp(k * 78 - wide[i] * 45, -2.5, 2.5));
  const skid = tight.map((_, i) => {
    const ahead = Math.min(i + 6, tight.length - 2);
    return clamp((tight[ahead + 1] - tight[ahead - 1]) * 165, 0, 1);
  });
  const bend = near.map((k) => clamp(k * 26, -1, 1));
  return [line, skid, bend];
}

const VERGE_PROFILE = [
  [4.6, 0.004], [4.85, 0.006], [5.1, 0.01], [5.4, 0.012], [5.7, -0.006],
  [6, 0.006], [6.35, 0.014], [6.7, 0.002], [7, -0.014], [7.3, -0.03],
];

function vergeHeight(s, lat) {
  const edge = clamp(Math.abs(lat), 4.6, 7.3);
  let k = 1;
  while (VERGE_PROFILE[k][0] < edge) k++;
  const [e0, y0] = VERGE_PROFILE[k - 1];
  const [e1, y1] = VERGE_PROFILE[k];
  const bumps = 0.016 * clamp((edge - 4.85) / 0.5, 0, 1) * clamp((7.3 - edge) / 0.6, 0, 1);
  return lerp(y0, y1, (edge - e0) / (e1 - e0)) + bumps * noise(s * 0.7, edge * 2 + (lat > 0 ? 64 : 0));
}

/* Furniture geometry. Local axes at the start line match the world: x right, y up, z backwards. */

const box = (w, h, d, x, y, z) => new THREE.BoxGeometry(w, h, d).translate(x, y, z);

const UP = new THREE.Vector3(0, 1, 0);
function tube(a, b, radius, sides = 6) {
  const axis = new THREE.Vector3().subVectors(b, a);
  const length = axis.length();
  const turn = new THREE.Quaternion().setFromUnitVectors(UP, axis.divideScalar(length));
  return new THREE.CylinderGeometry(radius, radius, length, sides, 1)
    .translate(0, length / 2, 0).applyQuaternion(turn).translate(a.x, a.y, a.z);
}

function merge(parts) {
  const flat = parts.map((part) => (part.index ? part.toNonIndexed() : part));
  const merged = mergeGeometries(flat);
  for (const part of [...parts, ...flat]) part.dispose();
  return merged;
}

function roundedRect(width, height, radius) {
  const x = width / 2;
  const y = height / 2;
  const shape = new THREE.Shape();
  shape.moveTo(-x + radius, -y);
  shape.lineTo(x - radius, -y).quadraticCurveTo(x, -y, x, -y + radius);
  shape.lineTo(x, y - radius).quadraticCurveTo(x, y, x - radius, y);
  shape.lineTo(-x + radius, y).quadraticCurveTo(-x, y, -x, y - radius);
  shape.lineTo(-x, -y + radius).quadraticCurveTo(-x, -y, -x + radius, -y);
  return shape;
}

/** Points a flat, upright geometry at one sign in the atlas; "upward" runs the text bottom to top. */
function fromAtlas(geometry, [x, y, w, h], upward = false) {
  geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox;
  const { position, uv } = geometry.attributes;
  for (let i = 0; i < position.count; i++) {
    const a = (position.getX(i) - min.x) / (max.x - min.x);
    const b = (position.getY(i) - min.y) / (max.y - min.y);
    uv.setXY(i, (x + (upward ? b : a) * w) / ATLAS.width, 1 - (y + (upward ? a : 1 - b) * h) / ATLAS.height);
  }
  return geometry;
}

function cloth(width, height, segments, sign, upward, wave) {
  const geometry = fromAtlas(new THREE.PlaneGeometry(width, height, ...segments), sign, upward);
  const { position } = geometry.attributes;
  for (let i = 0; i < position.count; i++) {
    position.setZ(i, wave(position.getX(i) / width + 0.5, position.getY(i) / height + 0.5));
  }
  geometry.computeVertexNormals();
  return geometry;
}

// W-beam section as [depth towards the road, height from the beam centre].
const BEAM_HALF = [
  [0.018, 0.156], [0.005, 0.15], [0.008, 0.138], [0.058, 0.119], [0.077, 0.108], [0.083, 0.093],
  [0.079, 0.078], [0.06, 0.064], [0.024, 0.032], [0.013, 0.016],
];
const BEAM = [...BEAM_HALF, [0.01, 0], ...BEAM_HALF.map(([d, y]) => [d, -y]).reverse()];

/** Sweeps the W-beam through rows of { x, y, z, nx, nz, u }, where n points towards the road. */
function sweepBeam(rows, proud = 0) {
  const position = [];
  const uv = [];
  const index = [];
  rows.forEach((row, i) => {
    let v = 0;
    BEAM.forEach(([depth, y], j) => {
      if (j) v += Math.hypot(depth - BEAM[j - 1][0], y - BEAM[j - 1][1]);
      const d = depth + proud;
      position.push(row.x + row.nx * d, row.y + y, row.z + row.nz * d);
      uv.push(row.u / 1.6, v / 1.6);
      if (!i || !j) return;
      const at = i * BEAM.length + j;
      index.push(at - 1, at, at - BEAM.length, at - 1, at - BEAM.length, at - BEAM.length - 1);
    });
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  return geometry;
}

const bolt = (x, y, z) => new THREE.CylinderGeometry(0.011, 0.015, 0.012, 8).rotateZ(Math.PI / 2).translate(x, y, z);

function delineator() {
  const mud = [0.09, 0.066, 0.043];
  const white = [0.74, 0.74, 0.7];
  const black = [0.013, 0.013, 0.014];
  // [height, how far the ring follows the slanted top, colour]
  const rings = [
    [-0.2, 0, mud], [0.03, 0, mud], [0.12, 0, [0.42, 0.39, 0.33]], [0.34, 0, white], [0.7, 1, white],
    [0.7, 1, black], [0.94, 1, black], [0.94, 1, white], [1.03, 1, white],
  ];
  const sides = 16;
  const position = [];
  const color = [];
  const index = [];
  const point = (i, y, slant, tint) => {
    const a = (i / sides) * Math.PI * 2;
    const x = 0.06 * Math.sign(Math.cos(a)) * Math.abs(Math.cos(a)) ** 0.55;
    const z = 0.036 * Math.sign(Math.sin(a)) * Math.abs(Math.sin(a)) ** 0.55;
    position.push(x, y + slant * x * 0.4, z);
    color.push(...tint);
  };
  rings.forEach(([y, slant, tint], r) => {
    for (let i = 0; i < sides; i++) {
      point(i, y, slant, tint);
      if (!r || rings[r - 1][0] === y) continue;
      const a = (r - 1) * sides + i;
      const b = (r - 1) * sides + ((i + 1) % sides);
      index.push(a, a + sides, b, b, a + sides, b + sides);
    }
  });
  const cap = position.length / 3;
  for (let i = 0; i < sides; i++) point(i, 1.03, 1, white);
  for (let i = 1; i < sides - 1; i++) index.push(cap, cap + i + 1, cap + i);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(color, 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  return geometry;
}

/** Crushed rock: a sphere cut by random planes, about one unit in radius. */
function stone(detail, seed) {
  const rng = random(seed);
  const cuts = Array.from({ length: 13 }, () => ({
    normal: new THREE.Vector3(rng() - 0.5, rng() - 0.5, rng() - 0.5).normalize(),
    depth: 0.58 + rng() * 0.3,
  }));
  const ball = new THREE.IcosahedronGeometry(1, detail);
  ball.deleteAttribute('uv');
  ball.deleteAttribute('normal');
  const geometry = mergeVertices(ball);
  const { position } = geometry.attributes;
  const uv = new Float32Array(position.count * 2);
  const p = new THREE.Vector3();
  for (let i = 0; i < position.count; i++) {
    p.fromBufferAttribute(position, i).normalize();
    let radius = 1;
    for (const { normal, depth } of cuts) {
      const facing = p.dot(normal);
      if (facing > 0) radius = Math.min(radius, depth / facing);
    }
    p.multiplyScalar(radius).multiply({ x: 1, y: 0.66, z: 0.84 });
    position.setXYZ(i, p.x, p.y, p.z);
    uv[2 * i] = (p.x + p.y * 0.7) * 0.12;
    uv[2 * i + 1] = (p.z + p.y * 0.5) * 0.12;
  }
  geometry.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geometry.computeVertexNormals();
  return geometry;
}

function birchLeaf() {
  const position = [];
  const index = [];
  [[0, 0.02], [0.18, 0.27], [0.42, 0.36], [0.7, 0.2], [1, 0.01]].forEach(([t, half], row) => {
    const curl = 0.16 * (t - 0.4) ** 2;
    position.push(-half, half * 0.32 + curl, t - 0.5, 0, curl, t - 0.5, half, half * 0.32 + curl, t - 0.5);
    if (!row) return;
    for (let c = 0; c < 2; c++) {
      const a = (row - 1) * 3 + c;
      index.push(a, a + 3, a + 1, a + 1, a + 3, a + 4);
    }
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  return geometry;
}

function truss(parts, from, to, size) {
  const axis = new THREE.Vector3().subVectors(to, from);
  const bays = Math.round(axis.length() / 0.46);
  const u = new THREE.Vector3(0, 0, size / 2);
  const v = new THREE.Vector3().crossVectors(axis, u).setLength(size / 2);
  const corner = (k, t) => new THREE.Vector3().copy(from).addScaledVector(axis, t)
    .addScaledVector(u, k === 0 || k === 3 ? 1 : -1).addScaledVector(v, k < 2 ? 1 : -1);
  for (let k = 0; k < 4; k++) {
    parts.push(tube(corner(k, 0), corner(k, 1), 0.025, 8));
    const next = (k + 1) % 4;
    for (let i = 0; i < bays; i++) {
      const flip = (i + k) % 2;
      parts.push(tube(corner(flip ? next : k, i / bays), corner(flip ? k : next, (i + 1) / bays), 0.012, 5));
      parts.push(tube(corner(k, i / bays), corner(next, i / bays), 0.012, 5));
    }
  }
}

function gantryFrame() {
  const parts = [];
  truss(parts, new THREE.Vector3(-7.3, 5.35, 0), new THREE.Vector3(7.3, 5.35, 0), 0.42);
  for (const x of [-7.1, 7.1]) {
    truss(parts, new THREE.Vector3(x, 0.3, 0), new THREE.Vector3(x, 5.14, 0), 0.36);
    parts.push(box(0.62, 0.02, 0.62, x, 0.31, 0));
  }
  return merge(parts);
}

function buildProps() {
  const ripple = (x, y) => 0.018 * Math.sin(x * 21 + y * 3) + 0.012 * Math.sin(x * 47 - y * 5);
  const tie = (x, z) => new THREE.Vector3(x, 0, z);
  return {
    railPost: merge([
      box(0.005, 1.1, 0.1, 0.105, 0.18, 0),
      box(0.055, 1.1, 0.005, 0.13, 0.18, 0.0475),
      box(0.055, 1.1, 0.005, 0.13, 0.18, -0.0475),
      box(0.11, 0.2, 0.07, 0.047, RAIL_Y, 0),
      bolt(-0.016, RAIL_Y, 0),
    ]),
    railSplice: merge([
      sweepBeam([-0.18, 0.18].map((z) => ({ x: 0, y: RAIL_Y, z, nx: -1, nz: 0, u: z })), 0.004),
      ...[-0.11, 0.11].flatMap((z) => [
        bolt(-0.09, RAIL_Y + 0.092, z), bolt(-0.09, RAIL_Y - 0.092, z),
        bolt(-0.034, RAIL_Y + 0.034, z), bolt(-0.034, RAIL_Y - 0.034, z),
      ]),
    ]),
    lens: new THREE.ExtrudeGeometry(roundedRect(0.038, 0.15, 0.014), {
      depth: 0.004, bevelThickness: 0.004, bevelSize: 0.004, bevelSegments: 2, curveSegments: 3,
    }),
    delineator: delineator(),
    chevron: fromAtlas(new THREE.ShapeGeometry(roundedRect(0.7, 0.7, 0.045), 4), ATLAS.chevron),
    chevronMount: merge([
      new THREE.ExtrudeGeometry(roundedRect(0.7, 0.7, 0.045), { depth: 0.003, bevelEnabled: false, curveSegments: 4 })
        .translate(0, 1.38, -0.004),
      box(0.62, 0.04, 0.025, 0, 1.58, -0.017),
      box(0.62, 0.04, 0.025, 0, 1.18, -0.017),
      new THREE.CylinderGeometry(0.03, 0.03, 2.1, 12).translate(0, 0.7, -0.06),
    ]),
    banner: cloth(3, 0.75, [30, 5], ATLAS.banner, false,
      (x, y) => (ripple(x, y) - 0.05 * Math.sin(Math.PI * x)) * (0.45 + 0.55 * Math.sin(Math.PI * y))),
    bannerStake: tube(new THREE.Vector3(0, -0.3, 0), new THREE.Vector3(0, 1.1, 0), 0.016, 8),
    flag: cloth(0.72, 2.88, [8, 26], ATLAS.banner, true,
      (x, y) => x * (0.07 * Math.sin(x * 4 + y * 8) + 0.03 * Math.sin(x * 9 - y * 15))).translate(0.38, 1.98, 0),
    flagPole: merge([
      new THREE.CylinderGeometry(0.014, 0.021, 3.5, 10).translate(0, 1.75, 0),
      tube(new THREE.Vector3(0, 3.44, 0), new THREE.Vector3(0.75, 3.44, 0), 0.01, 8),
      box(0.5, 0.03, 0.5, 0, 0.015, 0),
      tube(tie(-0.24, 0).setY(0.03), tie(0, 0).setY(0.34), 0.009),
      tube(tie(0, 0.24).setY(0.03), tie(0, 0).setY(0.34), 0.009),
      tube(tie(0, -0.24).setY(0.03), tie(0, 0).setY(0.34), 0.009),
    ]),
    gantry: gantryFrame(),
    gantryBase: merge([box(0.95, 0.34, 0.95, -7.1, 0.13, 0), box(0.95, 0.34, 0.95, 7.1, 0.13, 0)]),
    gantryBanner: cloth(11.4, 1.06, [96, 5], ATLAS.gantry, false,
      (x, y) => ripple(x * 3.4, y) * 0.8 * (1 - y * 0.6)).translate(0, 5.4, 0.27),
    gantryLamp: merge([box(11.2, 0.035, 0.04, 0, 4.86, 0.27), box(11.2, 0.035, 0.04, 0, 4.86, -0.27)]), // lit hem bars
    gravel: [stone(1, 11), stone(1, 23)],
    rock: stone(4, 37),
    leaf: birchLeaf(),
  };
}

let props; // built with the first stage, then shared

/* Stage assembly */

/**
 * Adds one stage to the scene and returns a function that removes it again.
 * road: interleaved x, z of the centreline at every metre from the start line.
 */
export function createRoad(scene, road, seed) {
  props ??= buildProps();
  const path = tracePath(road);
  const rng = random(seed ^ 0x51a7e);
  const group = new THREE.Group();
  group.name = 'road';
  const owned = []; // geometries, materials and instance buffers that belong to this stage only

  const one = new THREE.Vector3(1, 1, 1);
  const pose = (s, lat, y = 0, turn = 0, lean = 0) => {
    const p = path.at(s, lat);
    const spin = new THREE.Quaternion().setFromEuler(new THREE.Euler(lean, p.yaw + turn, lean * 0.6, 'YXZ'));
    return new THREE.Matrix4().compose(new THREE.Vector3(p.x, y, p.z), spin, one);
  };
  const local = (matrix, x, y, z, turnY = 0, turnZ = 0, scale = one) => matrix.clone().multiply(
    new THREE.Matrix4().compose(
      new THREE.Vector3(x, y, z), new THREE.Quaternion().setFromEuler(new THREE.Euler(0, turnY, turnZ)), scale,
    ),
  );

  function add(parent, mesh, castShadow) {
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  }
  function instances(geometry, material, matrices, { parent = group, castShadow = true, colors } = {}) {
    if (!matrices.length) return;
    const mesh = new THREE.InstancedMesh(geometry, material, matrices.length);
    matrices.forEach((matrix, i) => mesh.setMatrixAt(i, matrix));
    colors?.forEach((color, i) => mesh.setColorAt(i, color));
    owned.push(mesh);
    add(parent, mesh, castShadow);
  }

  // Ground
  const tarmac = new THREE.Mesh(
    ribbon(path, [-5.3, -4, -2.7, -1.35, 0, 1.35, 2.7, 4, 5.3], () => 0, trafficFlow(path)), tarmacMaterial(),
  );
  tarmac.name = 'wet-asphalt';
  owned.push(tarmac.geometry, tarmac.material);
  add(group, tarmac, false);
  const edges = VERGE_PROFILE.map(([edge]) => edge);
  for (const lats of [edges, edges.map((edge) => -edge).reverse()]) {
    const verge = new THREE.Mesh(ribbon(path, lats, vergeHeight), vergeMaterial);
    verge.name = 'verge';
    verge.renderOrder = -1; // blend onto the ground before mist and other transparent effects
    owned.push(verge.geometry);
    add(group, verge, false);
  }

  // Which stretches of each side already have something standing on them.
  const taken = [];
  const take = (side, from, to) => taken.push({ side, from, to });
  const free = (side, s) => !taken.some((t) => t.side === side && s > t.from - 2 && s < t.to + 2);
  const lenses = [];

  // Finish gantry and flags
  const finish = pose(FINISH, 0);
  for (const [geometry, material] of [
    [props.gantry, materials.steel], [props.gantryBase, materials.black], [props.gantryLamp, materials.lamp],
  ]) add(group, new THREE.Mesh(geometry, material), material !== materials.lamp).applyMatrix4(finish);
  instances(props.gantryBanner, materials.fabric, [finish, local(finish, 0, 0, 0, Math.PI)]);
  const flags = [17, FINISH - 14].flatMap((s) => [pose(s, 6.3, 0, 0.12), pose(s, -7.02, 0, -0.1)]);
  instances(props.flag, materials.fabric, flags);
  instances(props.flagPole, materials.black, flags);
  for (const side of [-1, 1]) {
    take(side, 15, 19);
    take(side, FINISH - 17, FINISH + 4);
  }

  // Guardrails and chevrons on the outside of bends
  const railPosts = [];
  const splices = [];
  const chevrons = [];
  const mounts = [];
  const banners = [];
  const stakes = [];
  path.bends.forEach((bend, b) => {
    const hairpin = bend.angle > 1.9;
    const side = -bend.turn;
    if (b && !hairpin && rng() > 0.5) return;

    // The first rail starts early so it leads the eye out of the opening shot.
    const from = Math.max(b ? 8 : 24, bend.from - (b ? 14 : 40));
    const to = Math.min(FINISH - 18, bend.to + (hairpin ? 16 : 10));
    if (to - from < 20) return;
    take(side, from, to);
    const nearEnd = (s) => Math.min(s - from, to - s);
    const railLat = (s) => side * (RAIL_LAT + 0.45 * (1 - smoothstep(nearEnd(s), 0, 9)));
    const drop = (s) => -0.78 * (1 - smoothstep(nearEnd(s), 0, 5)); // ramped terminals
    const steps = Math.round((to - from) * 2);
    const rows = Array.from({ length: steps + 1 }, (_, i) => {
      const s = lerp(from, to, i / steps);
      const p = path.at(s, railLat(s));
      return { x: p.x, y: RAIL_Y + drop(s), z: p.z, nx: -side * Math.cos(p.yaw), nz: side * Math.sin(p.yaw), u: s };
    });
    const rail = new THREE.Mesh(sweepBeam(rows), materials.steel);
    owned.push(rail.geometry);
    add(group, rail, true);
    const turn = side > 0 ? 0 : Math.PI;
    for (let s = from + 1; s < to; s += 2) railPosts.push(pose(s, railLat(s), drop(s), turn));
    for (let s = from + 10; s < to - 9; s += 4) splices.push(pose(s, railLat(s), 0, turn));
    for (let s = from + 7; s < to - 5; s += 8) {
      lenses.push(local(pose(s, railLat(s)), -side * 0.045, RAIL_Y, 0, 0, 0, new THREE.Vector3(1.3, 0.42, 1)));
    }

    const spacing = hairpin ? 9 : 12;
    for (let s = bend.from + 3; s <= bend.to; s += spacing) {
      const p = path.at(s, side * 6.95);
      const driver = path.at(s - 20, 0);
      const facing = Math.atan2(driver.x - p.x, driver.z - p.z) - p.yaw;
      const mount = pose(s, side * 6.95, 0, facing, (rng() - 0.5) * 0.04);
      mounts.push(mount);
      chevrons.push(local(mount, 0, 1.38, 0.006, 0, bend.turn > 0 ? 0 : Math.PI));
    }

    // A short run of course banners on the way into some hairpins.
    const start = bend.from - 28;
    if (!b || !hairpin || banners.length > 3 || start < 40 || !free(side, start) || !free(side, start + 10)) return;
    take(side, start, start + 9.6);
    for (let i = 0; i < 4; i++) {
      stakes.push(pose(start + i * 3.12, side * 6.55, 0, 0, (rng() - 0.5) * 0.06));
      if (i < 3) banners.push(pose(start + (i + 0.5) * 3.12, side * 6.52, 0.62, -side * Math.PI / 2));
    }
  });
  instances(props.railPost, materials.steel, railPosts);
  instances(props.railSplice, materials.steel, splices, { castShadow: false });
  instances(props.chevronMount, materials.steel, mounts);
  instances(props.chevron, materials.sign, chevrons, { castShadow: false });
  instances(props.banner, materials.fabric, banners);
  instances(props.bannerStake, materials.black, stakes);

  // Reflector posts, closer together through bends
  const posts = [];
  for (let s = -40; s < path.count - LEAD - 4;) {
    const i = s + LEAD;
    for (const side of [-1, 1]) {
      if (!free(side, s) || !path.clearOfStage(s, path.at(s, side * 5.9), 7.4)) continue;
      const post = pose(s, side * 5.9, vergeHeight(s, side * 5.9), side > 0 ? 0 : Math.PI, (rng() - 0.5) * 0.07);
      posts.push(post);
      lenses.push(local(post, 0, 0.82, 0.034), local(post, 0, 0.82, -0.034, Math.PI));
    }
    s += Math.abs(path.curve[Math.min(i + 6, path.count - 1)]) > 0.012 ? 12 : 25;
  }
  instances(props.delineator, materials.plastic, posts);
  instances(props.lens, materials.lens, lenses, { castShadow: false });

  // Loose stones and birch leaves, in chunks that drop out once they are too small to see
  const CHUNK = 40;
  const euler = new THREE.Euler();
  const spin = new THREE.Quaternion();
  const place = new THREE.Vector3();
  const size = new THREE.Vector3();
  for (let start = -LEAD; start < path.count - LEAD - 1; start += CHUNK) {
    const end = Math.min(start + CHUNK, path.count - LEAD - 1);
    const centre = path.at((start + end) / 2, 0);
    const kinds = [0, 1, 2, 3].map(() => ({ matrices: [], colors: [] })); // two gravels, rocks, leaves
    const scatter = (kind, s, lat, y, radius, tilt, color) => {
      const p = path.at(s, lat);
      if (!path.clearOfStage(s, p, 5.4)) return;
      spin.setFromEuler(euler.set((rng() - 0.5) * tilt, rng() * Math.PI * 2, (rng() - 0.5) * tilt));
      place.set(p.x - centre.x, y + settle(s), p.z - centre.z);
      size.set(radius, radius, radius);
      kinds[kind].matrices.push(new THREE.Matrix4().compose(place, spin, size));
      kinds[kind].colors.push(color);
    };
    const metres = end - start;
    for (let i = 0; i < metres * 11; i++) {
      const s = start + rng() * metres;
      const side = rng() < 0.5 ? -1 : 1;
      // Traffic sweeps most of the loose gravel into a line just off the tarmac.
      const edge = rng() < 0.6 ? 5.12 + (rng() + rng() + rng() - 1.5) * 0.42 : 4.9 + rng() * 2.2;
      const radius = edge < 5 ? 0.004 + rng() ** 2 * 0.008 : 0.007 + rng() ** 4 * 0.036;
      const shade = 0.75 + rng() * 0.95;
      const color = new THREE.Color(shade, shade * (0.98 + rng() * 0.05), shade * (0.98 + rng() * 0.16));
      scatter(i % 2, s, side * edge, vergeHeight(s, side * edge) + radius * 0.25, radius, 1.2, color);
    }
    for (let i = 0; i < metres * 0.16; i++) {
      const s = start + rng() * metres;
      const lat = (rng() < 0.5 ? -1 : 1) * (6.45 + rng() * 0.75);
      const radius = 0.05 + rng() ** 2 * 0.11;
      const shade = 0.8 + rng() * 0.7;
      scatter(2, s, lat, vergeHeight(s, lat) + radius * 0.12, radius, 0.7, new THREE.Color(shade, shade, shade * 1.06));
    }
    for (let i = 0; i < metres * 2.4; i++) {
      const s = start + rng() * metres;
      const edge = 3.7 + (rng() + rng()) * 1.7;
      const lat = (rng() < 0.5 ? -1 : 1) * edge;
      if (noise(s * 0.21, lat * 0.8 + 9) < -0.15) continue; // the wind leaves them in drifts
      const radius = 0.028 + rng() * 0.024;
      const hue = rng();
      const color = new THREE.Color().setRGB(0.24 + 0.32 * hue, 0.09 + 0.22 * hue * hue, 0.02 + 0.03 * hue);
      scatter(3, s, lat, (edge < 4.6 ? 0 : vergeHeight(s, lat)) + 0.004, radius, 0.35, color);
    }
    const near = new THREE.Group();
    [...props.gravel, props.rock, props.leaf].forEach((geometry, k) => {
      const { matrices, colors } = kinds[k];
      instances(geometry, k === 3 ? materials.leaf : materials.stone, matrices, { parent: near, castShadow: k === 2, colors });
    });
    const lod = new THREE.LOD();
    lod.position.set(centre.x, 0, centre.z);
    lod.addLevel(near, 0);
    lod.addLevel(new THREE.Object3D(), 90);
    group.add(lod);
  }

  // Nothing here moves, so skip per-frame matrix work.
  group.traverse((object) => {
    object.updateMatrix();
    object.matrixAutoUpdate = false;
  });
  scene.add(group);

  return function dispose() {
    scene.remove(group);
    for (const resource of owned) resource.dispose();
    owned.length = 0;
  };
}
