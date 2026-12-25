import * as THREE from 'three';

// Nordic spruce forest around the stage road, in metres: x right, y up, road surface at y = 0.
//
// Every plant texture in ./forest was grown and rendered for this project, needle by needle, by an
// offline rasteriser: branch sprays, grasses, ferns, shrubs, and the eight-view pictures of whole
// trees used far away. The ground, rock and bark photographs are public domain (CC0) from
// polyhaven.com: forest_ground_04, forrest_ground_03, forest_leaves_02, mossy_rock and pine_bark.
//
// Colour maps are opaque. The matching data maps hold the normal's x and y in red and blue, and
// opacity (foliage) or height (ground, rock) in green.

const TAU = Math.PI * 2;
const LEAN = globalThis.matchMedia?.('(pointer: coarse)').matches ?? false; // phones and tablets
const STILL = globalThis.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;

const SHOULDER = 6.6; // edge of the road mesh, measured from the centreline
const LEAD_IN = 64; // road kept clear behind the start
const REACH = 176; // terrain built this far from the road
const TILE = 40;

const LOD = LEAN ? { near: 20, mid: 58 } : { near: 34, mid: 92 };
const BLEND = 6; // metres over which neighbouring levels cross-fade
const BRUSH = LEAN ? 46 : 78; // undergrowth range
const BRUSH_CELL = 20;
const VIEWS = 8; // directions each distant tree was pictured from

// Horizontal direction toward the low sun at (-70, 28, -145).
const SUN = { x: -0.4347, z: -0.9006 };

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const mix = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, v) => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

function random(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash(x, y, seed) {
  let h = Math.imul(x, 0x27d4eb2d) ^ Math.imul(y, 0x165667b1) ^ seed;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function noise(x, y, seed) {
  const i = Math.floor(x);
  const j = Math.floor(y);
  let u = x - i;
  let v = y - j;
  u = u * u * (3 - 2 * u);
  v = v * v * (3 - 2 * v);
  return mix(
    mix(hash(i, j, seed), hash(i + 1, j, seed), u),
    mix(hash(i, j + 1, seed), hash(i + 1, j + 1, seed), u),
    v,
  );
}

/* Textures, shared by every stage */

const loader = new THREE.TextureLoader();
const loading = [];

function photo(name, { tiled = false, colour = false, anisotropy = 2 } = {}) {
  let texture;
  loading.push(new Promise((resolve, reject) => {
    texture = loader.load(new URL(`./forest/${name}`, import.meta.url).href, resolve, undefined, reject);
  }));
  if (tiled) texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  if (colour) texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = anisotropy;
  return texture;
}

const pair = (name, options) => ({
  map: photo(`${name}.webp`, { ...options, colour: true }),
  data: photo(`${name}-data.jpg`, options),
});

const branches = pair('branches');
const brush = pair('brush');
const portraits = pair('portraits');
const gravel = pair('gravel', { tiled: true, anisotropy: 8 });
const needles = pair('needles', { tiled: true, anisotropy: 8 });
const moss = pair('moss', { tiled: true, anisotropy: 8 });
const rock = pair('rock', { tiled: true, anisotropy: 4 });

// Resolves once every texture is ready to draw. Foliage is invisible until its texture arrives.
export const forestReady = Promise.all(loading).then(() => {});

/* Materials */

const uniforms = {
  eye: { value: new THREE.Vector3(0, 2, 7) },
  time: { value: 0 },
};

const SUNLIGHT = 'getDirectionalLightInfo( directionalLight, directLight );';
// Sunlight fades by canopy the shadow map does not reach. Headlights are left alone.
const shadedLights = THREE.ShaderChunk.lights_fragment_begin.replace(SUNLIGHT, `${SUNLIGHT}\n\t\tdirectLight.color *= sunlit;`);

const FOLIAGE_VERTEX = /* glsl */`
  uniform vec3 uEye;
  uniform float uTime;
  uniform vec4 uBand;
  varying vec4 vMood; // ambient occlusion, sun exposure, leafiness, tint
  varying vec2 vFade; // fade in, fade out
  #ifdef PORTRAIT
    uniform vec2 uCrown[ SPECIES ];
    varying vec3 vRight;
    varying float vTurn;
  #endif
  #ifdef BRUSH
    uniform vec4 uCard[ CARDS ];
    uniform vec2 uSize[ CARDS ];
  #endif
`;

const FOLIAGE_PLACE = /* glsl */`
  vec3 root = instanceMatrix[ 3 ].xyz;
  float away = distance( root + vec3( 0.0, CENTRE, 0.0 ), uEye );
  vFade = vec2( smoothstep( uBand.x, uBand.y, away ), smoothstep( uBand.z, uBand.w, away ) );

  #if defined( PORTRAIT )

    // A card turned to the viewer, or to the light when casting a shadow.
    int species = int( instanceColor.z );
    #ifdef SHADOW
      vec2 look = vec2( viewMatrix[ 0 ][ 2 ], viewMatrix[ 2 ][ 2 ] );
      if ( fract( instanceColor.z ) < 0.25 ) transformed = vec3( 0.0 );
    #else
      vec2 look = uEye.xz - root.xz;
      if ( away < uBand.x ) transformed = vec3( 0.0 );
    #endif
    look = normalize( vec2( dot( instanceMatrix[ 0 ].xz, look ), dot( instanceMatrix[ 2 ].xz, look ) ) );
    float turn = atan( look.x, look.y ) * float( VIEWS ) / 6.2831853 + float( VIEWS );
    vec3 right = vec3( look.y, 0.0, - look.x );
    transformed = right * transformed.x * uCrown[ species ].x + vec3( 0.0, transformed.y * uCrown[ species ].y, 0.0 );
    float row = ( float( SPECIES - 1 - species ) + uv.y ) / float( SPECIES );
    #ifdef SHADOW
      vAlphaMapUv = vec2( ( mod( floor( turn + 0.5 ), float( VIEWS ) ) + uv.x ) / float( VIEWS ), row );
    #else
      vAlphaMapUv = vec2( uv.x, row );
      vTurn = turn;
      vRight = normalize( ( viewMatrix * instanceMatrix * vec4( right, 0.0 ) ).xyz );
    #endif
    vMood = vec4( mix( mix( 0.4, 1.0, instanceColor.y ), 1.0, smoothstep( 0.05, 0.55, uv.y ) ), mix( instanceColor.y, 1.0, smoothstep( 0.4, 0.95, uv.y ) ), 1.0, instanceColor.x );

  #else

    float flex = color.g;
    vMood = vec4( color.r, 1.0, color.b, instanceColor.x );

    #ifdef BRUSH
      // Ranks thin the undergrowth with distance; survivors sink into the ground rather than vanish.
      int card = int( instanceColor.z );
      vAlphaMapUv = uCard[ card ].xy + uv * uCard[ card ].zw;
      transformed *= vec3( uSize[ card ].x, uSize[ card ].y, uSize[ card ].x );
      float keep = mix( 1.0, 0.22, smoothstep( 16.0, 62.0, away ) ) * ( 1.0 - smoothstep( uBand.z, uBand.w, away ) );
      transformed *= smoothstep( 0.0, 0.1, keep - instanceColor.y );
      vMood.y = fract( instanceColor.z ) * 1.25;
      vFade = vec2( 1.0, 0.0 );
    #else
      float height = position.y;
      vMood.x *= mix( mix( 0.45, 1.0, instanceColor.y ), 1.0, smoothstep( 0.5, 9.0, height ) );
      vMood.y = mix( instanceColor.y, 1.0, smoothstep( 5.0, 16.0, height ) );
    #endif

    vec2 gust = sin( vec2( 1.3, 1.1 ) * uTime + root.xz * 0.19 + root.zx * vec2( 0.11, 0.07 ) );
    transformed.xz += flex * ( 0.035 * gust + 0.03 + 0.011 * sin( uTime * vec2( 5.1, 4.3 ) + position.yx * 2.7 + root.x ) );

  #endif

  #ifdef USE_MAP
    vMapUv = vAlphaMapUv;
  #endif
`;

const FOLIAGE_FRAGMENT = /* glsl */`
  uniform vec2 uTexels;
  varying vec4 vMood;
  varying vec2 vFade;
  #ifdef PORTRAIT
    varying vec3 vRight;
    varying float vTurn;
  #endif

  float ditherNoise() {
    return fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) );
  }
`;

// Opacity shrinks in smaller mips, so scale it back up to keep distant foliage as full as near.
const FOLIAGE_CUTOUT = /* glsl */`
  float grain = ditherNoise();
  if ( grain >= vFade.x || grain < vFade.y ) discard;

  vec2 leafUv = vMapUv;
  vec2 leafDx = dFdx( vMapUv );
  vec2 leafDy = dFdy( vMapUv );
  #ifdef PORTRAIT
    float between = step( grain, smoothstep( 0.3, 0.7, fract( vTurn ) ) );
    leafUv.x = ( mod( floor( vTurn ) + between, float( VIEWS ) ) + clamp( leafUv.x, 0.004, 0.996 ) ) / float( VIEWS );
    leafDx.x /= float( VIEWS );
    leafDy.x /= float( VIEWS );
  #endif
  vec4 leafData = textureGrad( alphaMap, leafUv, leafDx, leafDy );
  vec2 spanX = leafDx * uTexels;
  vec2 spanY = leafDy * uTexels;
  float level = max( 0.0, 0.5 * log2( max( dot( spanX, spanX ), dot( spanY, spanY ) ) ) );
  diffuseColor.rgb *= textureGrad( map, leafUv, leafDx, leafDy ).rgb;
  diffuseColor.a = leafData.g * ( 1.0 + level * 0.2 );
`;

const FOLIAGE_NORMAL = /* glsl */`
  vec2 bump = leafData.rb * 2.0 - 1.0;
  #ifdef PORTRAIT
    vec3 rise = ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz;
    vec3 normal = normalize( vRight * bump.x + rise * bump.y + cross( vRight, rise ) * sqrt( max( 0.05, 1.0 - dot( bump, bump ) ) ) );
  #else
    vec3 normal = normalize( vNormal );
    vec3 edge1 = dFdx( - vViewPosition );
    vec3 edge2 = dFdy( - vViewPosition );
    vec3 perp1 = cross( normal, edge1 );
    vec3 perp2 = cross( edge2, normal );
    vec3 along = perp2 * leafDx.x + perp1 * leafDy.x;
    vec3 across = perp2 * leafDx.y + perp1 * leafDy.y;
    float stretch = inversesqrt( max( max( dot( along, along ), dot( across, across ) ), 1e-12 ) );
    normal = normalize( normal + ( along * bump.x + across * bump.y ) * stretch * 0.7 );
  #endif
  // Crown normals can point away from the viewer; tip them back so highlights stay plausible.
  vec3 toViewer = normalize( vViewPosition );
  normal = normalize( normal + toViewer * max( 0.0, 0.12 - dot( normal, toViewer ) ) );
  vec3 nonPerturbedNormal = normal;
`;

// Thin leaves glow when the sun is behind them.
const FOLIAGE_LIGHT = /* glsl */`
  void RE_Direct_Leaf( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
    RE_Direct_Physical( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
    float through = saturate( 0.4 - 0.6 * dot( geometryNormal, directLight.direction ) );
    float facing = saturate( - dot( geometryViewDir, directLight.direction ) );
    float glow = through * 0.35 + facing * facing * facing * facing * THINNESS;
    reflectedLight.directDiffuse += directLight.color * material.diffuseColor * vec3( 1.2, 1.05, 0.55 ) * glow * vMood.z * RECIPROCAL_PI;
  }
  #undef RE_Direct
  #define RE_Direct RE_Direct_Leaf
`;

function growFoliage(shader) {
  Object.assign(shader.uniforms, { uEye: uniforms.eye, uTime: uniforms.time }, this.userData);
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', `#include <common>\n${FOLIAGE_VERTEX}`)
    .replace('#include <begin_vertex>', `#include <begin_vertex>\n${FOLIAGE_PLACE}`)
    .replace('#include <color_vertex>', 'vColor = mix( vec3( 0.8, 0.92, 0.93 ), vec3( 1.2, 1.08, 0.82 ), instanceColor.x );');
  if (this.isMeshDepthMaterial) return;
  shader.fragmentShader = shader.fragmentShader
    .replace('#include <common>', `#include <common>\n${FOLIAGE_FRAGMENT}`)
    .replace('#include <map_fragment>', FOLIAGE_CUTOUT)
    .replace('#include <color_fragment>', 'diffuseColor.rgb *= vColor * mix( 0.72, 1.0, vMood.x );')
    .replace('#include <alphamap_fragment>', '')
    .replace('#include <normal_fragment_begin>', FOLIAGE_NORMAL)
    .replace('#include <normal_fragment_maps>', '')
    .replace('#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>\n${FOLIAGE_LIGHT}`)
    .replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\nmaterial.specularColor *= 0.75 * vMood.x;\nfloat sunlit = vMood.y;')
    .replace('#include <lights_fragment_begin>', shadedLights)
    .replace('#include <aomap_fragment>', 'reflectedLight.indirectDiffuse *= vMood.x;\nreflectedLight.indirectSpecular *= vMood.x;');
}

function foliage({ map, data }, { defines, band, texels, extra, thinness, ...options }) {
  const material = new THREE.MeshStandardMaterial({
    map,
    alphaMap: data,
    alphaTest: 0.4,
    alphaToCoverage: true,
    side: THREE.DoubleSide,
    vertexColors: true,
    roughness: 0.58,
    envMapIntensity: 0.85,
    ...options,
  });
  Object.assign(material.defines, { CENTRE: '6.0', THINNESS: thinness.toFixed(2) }, defines);
  material.userData = { uBand: { value: new THREE.Vector4(...band) }, uTexels: { value: new THREE.Vector2(...texels) }, ...extra };
  material.onBeforeCompile = growFoliage;
  return material;
}

// The shadow pass fills in the map, opacity and threshold from the visible material.
function foliageShadow(material) {
  const depth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  depth.vertexColors = true;
  depth.defines = { ...material.defines, SHADOW: '' };
  depth.userData = material.userData;
  depth.onBeforeCompile = growFoliage;
  return depth;
}

const GROUND_VERTEX = /* glsl */`
  attribute vec4 cover; // gravel, moss, dry grass, sun exposure
  varying vec4 vCover;
  varying vec3 vPlace;
  varying vec3 vUpright;
`;

const GROUND_FRAGMENT = /* glsl */`
  uniform sampler2D uGravel, uGravelData, uNeedles, uNeedlesData, uMoss, uMossData;
  varying vec4 vCover;
  varying vec3 vPlace;
  varying vec3 vUpright;
`;

// Layers meet along their own relief: stones stand clear of needles, moss fills from the low spots.
const GROUND_COLOUR = /* glsl */`
  vec2 spot = vec2( vPlace.x, - vPlace.z );
  vec3 stoneData = texture2D( uGravelData, spot / 2.7 ).xyz;
  vec3 litterData = texture2D( uNeedlesData, spot / 2.3 ).xyz;
  vec3 mossData = texture2D( uMossData, spot / 3.4 ).xyz;
  float patches = texture2D( uMossData, spot.yx / 41.0 ).g;

  float mossy = smoothstep( 0.32, 0.68, vCover.y + ( mossData.g - litterData.g ) * 0.45 + ( patches - 0.5 ) * 0.5 );
  float stony = smoothstep( 0.35, 0.65, vCover.x + ( stoneData.g - 0.5 ) * 0.5 );
  vec3 relief = mix( mix( litterData, mossData, mossy ), stoneData, stony );

  vec3 litter = texture2D( uNeedles, spot / 2.3 ).rgb * vec3( 0.5, 0.41, 0.36 );
  vec3 carpet = texture2D( uMoss, spot / 3.4 ).rgb;
  carpet = mix( vec3( dot( carpet, vec3( 0.3, 0.6, 0.1 ) ) ), carpet, 0.72 ) * vec3( 0.58, 0.66, 0.5 );
  vec3 stones = texture2D( uGravel, spot / 2.7 ).rgb * vec3( 0.5, 0.5, 0.53 );
  vec3 earth = mix( mix( litter, carpet, mossy ), stones, stony );
  earth = mix( earth, earth * vec3( 1.5, 1.25, 0.8 ), vCover.z * ( 1.0 - stony ) );
  diffuseColor.rgb = earth * ( 0.72 + patches * 0.5 );

  // Rain lies in the low places of the verge.
  float puddle = stony * smoothstep( 0.36, 0.2, stoneData.g + ( patches - 0.5 ) * 0.4 );
  diffuseColor.rgb *= 1.0 - puddle * 0.45;
`;

const GROUND_NORMAL = /* glsl */`
  vec3 upright = normalize( vUpright );
  vec2 slant = ( relief.rb * 2.0 - 1.0 ) * ( 1.0 - puddle * 0.92 ) * 1.15;
  vec3 normal = normalize( ( viewMatrix * vec4( normalize( upright + vec3( slant.x, 0.0, - slant.y ) ), 0.0 ) ).xyz );
  vec3 nonPerturbedNormal = normalize( ( viewMatrix * vec4( upright, 0.0 ) ).xyz );
`;

function layGround(shader) {
  Object.assign(shader.uniforms, {
    uGravel: { value: gravel.map }, uGravelData: { value: gravel.data },
    uNeedles: { value: needles.map }, uNeedlesData: { value: needles.data },
    uMoss: { value: moss.map }, uMossData: { value: moss.data },
  });
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', `#include <common>\n${GROUND_VERTEX}`)
    .replace('#include <begin_vertex>', '#include <begin_vertex>\nvCover = cover;\nvPlace = position;\nvUpright = normal;');
  shader.fragmentShader = shader.fragmentShader
    .replace('#include <common>', `#include <common>\n${GROUND_FRAGMENT}`)
    .replace('#include <map_fragment>', GROUND_COLOUR)
    .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = mix( mix( 0.86, 0.94, mossy ), mix( 0.42, 0.78, stoneData.g ), stony );\nroughnessFactor = mix( roughnessFactor, 0.07, puddle );')
    .replace('#include <normal_fragment_begin>', GROUND_NORMAL)
    .replace('#include <normal_fragment_maps>', '')
    .replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\nfloat sunlit = vCover.w;')
    .replace('#include <lights_fragment_begin>', shadedLights)
    .replace('#include <aomap_fragment>', 'float shelter = mix( 0.45, 1.0, vCover.w ) * mix( 0.6, 1.0, max( relief.g, puddle ) );\nreflectedLight.indirectDiffuse *= shelter;\nreflectedLight.indirectSpecular *= mix( 1.0, shelter, 0.7 );');
}

const groundMaterial = new THREE.MeshStandardMaterial();
groundMaterial.onBeforeCompile = layGround;

const ROCK_FRAGMENT = /* glsl */`
  vec3 facing = pow( abs( normalize( vUpright ) ), vec3( 5.0 ) );
  facing /= facing.x + facing.y + facing.z;
  vec3 spot = vPlace * 0.42;
  diffuseColor.rgb *= texture2D( uRock, spot.zy ).rgb * facing.x + texture2D( uRock, spot.xz ).rgb * facing.y + texture2D( uRock, spot.xy ).rgb * facing.z;
  vec3 relief = texture2D( uRockData, spot.zy ).xyz * facing.x + texture2D( uRockData, spot.xz ).xyz * facing.y + texture2D( uRockData, spot.xy ).xyz * facing.z;
  float mossy = smoothstep( 0.42, 0.72, normalize( vUpright ).y * 0.75 + relief.g * 0.45 - 0.1 ) * vMoss;
  diffuseColor.rgb = mix( diffuseColor.rgb, texture2D( uMoss, spot.xz * 1.6 ).rgb * vec3( 0.42, 0.52, 0.32 ), mossy );
`;

const rockMaterial = new THREE.MeshStandardMaterial({ color: 0xa7a5a6, side: THREE.FrontSide });
rockMaterial.onBeforeCompile = (shader) => {
  Object.assign(shader.uniforms, { uRock: { value: rock.map }, uRockData: { value: rock.data }, uMoss: { value: moss.map } });
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', '#include <common>\nvarying vec3 vPlace;\nvarying vec3 vUpright;\nvarying float vMoss;')
    .replace('#include <color_vertex>', 'vColor = vec3( instanceColor.x );')
    .replace('#include <begin_vertex>', `#include <begin_vertex>
      vPlace = ( instanceMatrix * vec4( position, 0.0 ) ).xyz + instanceColor.z;
      vUpright = mat3( instanceMatrix ) * normal;
      vMoss = instanceColor.y;`);
  shader.fragmentShader = shader.fragmentShader
    .replace('#include <common>', '#include <common>\nuniform sampler2D uRock, uRockData, uMoss;\nvarying vec3 vPlace;\nvarying vec3 vUpright;\nvarying float vMoss;')
    .replace('#include <map_fragment>', ROCK_FRAGMENT)
    .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = mix( mix( 0.38, 0.72, relief.g ), 0.95, mossy );')
    .replace('#include <normal_fragment_maps>', `
      vec3 slant = vec3( relief.rb * 2.0 - 1.0, 0.0 ).xzy;
      normal = normalize( normal + ( viewMatrix * vec4( slant * vec3( 1.0, 0.0, - 1.0 ), 0.0 ) ).xyz * 0.8 );`)
    .replace('#include <aomap_fragment>', 'reflectedLight.indirectDiffuse *= mix( 0.35, 1.0, smoothstep( - 0.75, 0.5, normalize( vUpright ).y ) );');
};

const poolMaterial = new THREE.MeshStandardMaterial({ color: 0x080a07, roughness: 0.045 });

/* Tree shapes */

// Rectangles in branches.webp, in pixels from the top left.
const SHEET = 2048;
const SPRAYS = [[0, 0, 1024, 512], [1024, 0, 1024, 512]];
const OLD_SPRAY = [0, 512, 1024, 512];
const BIRCH_SPRAY = [1024, 512, 1024, 512];
const CURTAINS = [[0, 1024, 1024, 384], [1024, 1024, 1024, 384]];
const TUFTS = [[0, 1408, 384, 384], [384, 1408, 384, 384]];
const SPIRE = [768, 1408, 384, 384];
const DEAD = [1152, 1408, 896, 384];
const BARK = { spruce: [0, 1796, 2048, 88], pine: [0, 1892, 2048, 88], birch: [0, 1988, 2048, 56] };
const BARK_LENGTH = 7.5; // metres of trunk along one strip

class Sheaf {
  position = [];
  normal = [];
  uv = [];
  color = []; // occlusion, flex, leafiness
  index = [];

  vertex(p, n, rect, s, t, occlusion, flex, leafy) {
    const l = Math.hypot(n[0], n[1], n[2]) || 1;
    this.position.push(p[0], p[1], p[2]);
    this.normal.push(n[0] / l, n[1] / l, n[2] / l);
    this.uv.push((rect[0] + s * rect[2]) / SHEET, 1 - (rect[1] + t * rect[3]) / SHEET);
    this.color.push(occlusion, flex, leafy);
    return this.position.length / 3 - 1;
  }

  // Joins consecutive rows of vertices.
  weave(rows) {
    for (let i = 1; i < rows.length; i++) {
      for (let j = 1; j < rows[i].length; j++) {
        const a = rows[i - 1][j - 1];
        const b = rows[i - 1][j];
        const c = rows[i][j - 1];
        const d = rows[i][j];
        this.index.push(a, b, c, b, d, c);
      }
    }
  }

  build() {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(this.position, 3));
    geometry.setAttribute('normal', new THREE.Float32BufferAttribute(this.normal, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(this.uv, 2));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(this.color, 3));
    geometry.setIndex(this.index);
    return geometry;
  }
}

const add = (p, d, k) => [p[0] + d[0] * k, p[1] + d[1] * k, p[2] + d[2] * k];
const blend3 = (a, i, b, j, c, k) => [0, 1, 2].map((e) => a[e] * i + b[e] * j + c[e] * k);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (v) => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};
const pingPong = (v) => 1 - Math.abs((((v % 2) + 2) % 2) - 1);

// Round limb through points. `bark` runs along it.
function limb(sheaf, points, radii, sides, bark, occlusion, flex = () => 0) {
  const rows = [];
  let run = 0;
  for (let i = 0; i < points.length; i++) {
    const ahead = unit(add(points[Math.min(i + 1, points.length - 1)], points[Math.max(i - 1, 0)], -1));
    const side = unit(cross(Math.abs(ahead[1]) > 0.8 ? [0, 0, 1] : [0, 1, 0], ahead));
    const front = cross(ahead, side);
    if (i) run += Math.hypot(...add(points[i], points[i - 1], -1));
    const row = [];
    for (let j = 0; j <= sides; j++) {
      const a = (j / sides) * TAU;
      const n = blend3(side, Math.sin(a), front, Math.cos(a), ahead, 0);
      const wrap = pingPong((j / sides) * Math.max(2, 2 * Math.round(sides / 4)));
      row.push(sheaf.vertex(add(points[i], n, radii(i / (points.length - 1), a)), n, bark, pingPong(run / BARK_LENGTH), 0.04 + wrap * 0.92, occlusion(i / (points.length - 1)), flex(i / (points.length - 1)), 0));
    }
    rows.push(row);
  }
  sheaf.weave(rows);
}

// A leafy branch card folded along its midrib, optionally with twigs hanging below it.
function spray(sheaf, base, azimuth, o) {
  const { length, pitch, lift = 0, sag = 0, fold = 0.5, roll = 0, rect, steps, wide = 1, shade, curtain } = o;
  const out = [Math.sin(azimuth), 0, Math.cos(azimuth)];
  const span = [out[2], 0, -out[0]];
  const half = (length * rect[3] * wide) / rect[2] / 2;
  const rows = [];
  const hanging = [];
  let p = base;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const a = pitch - sag * Math.sin(Math.PI * Math.min(1, t * 1.25)) + lift * t * t;
    const forward = [out[0] * Math.cos(a), Math.sin(a), out[2] * Math.cos(a)];
    const up = cross(forward, span);
    const side = blend3(span, Math.cos(roll), up, Math.sin(roll), up, 0);
    const over = blend3(up, Math.cos(roll), span, -Math.sin(roll), up, 0);
    if (i) p = add(p, forward, length / steps);
    const flex = t * t * length * 0.4;
    const ao = mix(shade, 1, Math.min(1, t * 1.25) ** 0.8);
    const row = [];
    for (const s of [-1, 0, 1]) {
      const lean = blend3(side, s * Math.cos(fold), over, -Math.sin(fold), out, 0);
      const n = blend3(up, 0.62, side, s * 0.5, out, 0.45);
      row.push(sheaf.vertex(s ? add(p, lean, half) : p, n, rect, t, (s + 1) / 2, ao * (s ? 1 : 0.86), flex, 1));
    }
    rows.push(row);
    if (curtain) {
      const drop = (length * curtain[3] * wide) / curtain[2];
      const n = blend3(out, 0.75, up, 0.35, span, roll);
      const low = add(add(p, [0, -1, 0], drop), out, drop * -0.12);
      hanging.push([
        sheaf.vertex(p, n, curtain, t, 0, ao * 0.72, flex, 1),
        sheaf.vertex(low, n, curtain, t, 1, ao * 0.92, flex * 1.6, 1),
      ]);
    }
  }
  sheaf.weave(rows);
  if (curtain) sheaf.weave(hanging);
  return p;
}

function trunk(sheaf, roll, height, radius, bark, detail) {
  const points = [];
  const steps = detail ? 12 : 5;
  const sway = [(roll() - 0.5) * 0.35, (roll() - 0.5) * 0.35];
  for (let i = 0; i <= steps; i++) {
    const t = (i / steps) ** 1.3;
    points.push([sway[0] * Math.sin(t * 5), t * height - 0.35, sway[1] * Math.sin(t * 4)]);
  }
  const lobes = roll() * TAU;
  limb(sheaf, points, (t, a) => {
    const h = t ** 1.3;
    const flare = Math.exp(-h * height * 1.5) * (0.65 + 0.4 * Math.sin(a * 5 + lobes));
    return radius * ((1 - h) ** 0.85 + flare) + 0.008;
  }, detail ? 12 : 4, bark, (t) => mix(0.55, 0.8, t));
  return (y) => {
    const t = clamp((y + 0.35) / height, 0, 1);
    return [sway[0] * Math.sin(t * 5), y, sway[1] * Math.sin(t * 4)];
  };
}

function spruce(seed, detail, { height, spread, clear, radius, ragged }) {
  const roll = random(seed);
  const sheaf = new Sheaf();
  const stem = trunk(sheaf, roll, height, radius, BARK.spruce, detail);
  const crown = height - clear;
  const gap = detail ? 0.36 : 0.6;
  for (let y = clear; y < height - 0.55; y += gap * (0.75 + roll() * 0.5) * mix(1, 0.62, (y - clear) / crown)) {
    const h = (y - clear) / crown;
    const reach = spread * (1 - h) ** 0.82 * Math.min(1, 0.72 + h * 3);
    const count = Math.round(mix(detail ? 7 : 5.4, 4, h));
    const start = roll() * TAU;
    for (let k = 0; k < count; k++) {
      if (roll() < ragged) continue;
      const azimuth = start + ((k + (roll() - 0.5) * 0.7) / count) * TAU;
      const length = reach * (0.68 + roll() * 0.46) + 0.28;
      const old = h < 0.3 && roll() < 0.45;
      const pitch = mix(-0.3, 0.62, h ** 1.4) + (roll() - 0.5) * 0.22;
      const rect = old ? OLD_SPRAY : SPRAYS[Math.floor(roll() * 2)];
      const shade = mix(0.3, 0.6, h);
      const shape = {
        pitch, rect, shade,
        length,
        lift: mix(0.55, 0.25, h),
        sag: 0.2 * (1 - h),
        fold: mix(0.5, 0.75, h) + roll() * 0.15,
        roll: (roll() - 0.5) * 0.5,
        steps: detail ? 3 : 1,
        wide: (detail ? 1.1 : 1.55) * mix(1, 1.5, h),
        curtain: length > 0.7 ? CURTAINS[Math.floor(roll() * 2)] : null,
      };
      const root = stem(y + (roll() - 0.5) * gap);
      spray(sheaf, root, azimuth, shape);
      if (detail && length > 1.7) {
        // Long boughs fork, filling the gaps between them.
        const along = [Math.sin(azimuth) * Math.cos(pitch), Math.sin(pitch), Math.cos(azimuth) * Math.cos(pitch)];
        for (const side of [-1, 1]) {
          if (roll() < 0.35) continue;
          spray(sheaf, add(root, along, length * (0.22 + roll() * 0.16)), azimuth + side * (0.5 + roll() * 0.25), {
            ...shape, length: length * (0.48 + roll() * 0.14), steps: 2, curtain: null, shade: shade + 0.15,
          });
        }
      }
    }
  }
  for (let k = 0; k < 3; k++) {
    spray(sheaf, stem(height - 1.25), (k / 3) * TAU + roll(), { length: 1.4, pitch: 1.46, fold: 0.2, rect: SPIRE, steps: 1, wide: 0.55, shade: 0.8 });
  }
  if (clear > 2) {
    for (let y = 1.6; y < clear; y += detail ? 0.42 : 1) {
      spray(sheaf, stem(y), roll() * TAU, { length: (0.7 + roll() * 1.3) * Math.min(1, spread / 2), pitch: -0.12 - roll() * 0.35, fold: 0, roll: -1.5 + (roll() - 0.5) * 0.7, rect: DEAD, steps: 1, shade: 0.55 });
    }
  }
  return sheaf.build();
}

function pine(seed, detail) {
  const roll = random(seed);
  const sheaf = new Sheaf();
  const height = 18.5;
  const stem = trunk(sheaf, roll, height, 0.18, BARK.pine, detail);
  const boughs = detail ? 46 : 30;
  for (let b = 0; b < boughs; b++) {
    const h = (b / boughs) ** 0.9;
    const y = mix(9.2, height - 0.5, h);
    const azimuth = b * 2.39996 + (roll() - 0.5) * 0.8;
    const length = 2.7 * Math.sin(Math.PI * mix(0.24, 0.93, h)) ** 0.8 * (0.62 + roll() * 0.55);
    const pitch = mix(0.02, 0.8, h) + (roll() - 0.5) * 0.3;
    const out = [Math.sin(azimuth) * Math.cos(pitch), Math.sin(pitch), Math.cos(azimuth) * Math.cos(pitch)];
    const root = stem(y);
    const elbow = add(add(root, out, length * 0.55), [0, 1, 0], -0.05 * length);
    const tip = add(add(root, out, length), [0, 1, 0], 0.12 * length);
    limb(sheaf, [root, elbow, tip], (t) => mix(0.045, 0.012, t), detail ? 4 : 3, BARK.pine, () => 0.6, (t) => t * t * length * 0.25);
    const tufts = detail ? 10 : 6;
    for (let k = 0; k < tufts; k++) {
      const t = k === 0 ? 1 : 0.42 + roll() * 0.58;
      const at = t > 0.55 ? add(elbow, add(tip, elbow, -1), (t - 0.55) / 0.45) : add(root, add(elbow, root, -1), t / 0.55);
      const turn = azimuth + (k === 0 ? 0 : (k % 2 ? 1 : -1) * (0.35 + roll() * 1.1));
      const size = (detail ? 0.78 : 1.05) * (0.8 + roll() * 0.45);
      const lean = pitch * 0.6 + 0.3 + (roll() - 0.4) * 0.7;
      const card = { length: size, pitch: lean, rect: TUFTS[k % 2], steps: 1, shade: mix(0.55, 0.8, h), wide: 0.95 };
      spray(sheaf, at, turn, { ...card, fold: 0.7, roll: roll() - 0.5 });
      if (detail) spray(sheaf, at, turn + 0.3, { ...card, fold: -1.1, length: size * 0.85 });
    }
  }
  return sheaf.build();
}

function birch(seed, detail) {
  const roll = random(seed);
  const sheaf = new Sheaf();
  const height = 8.6;
  const stem = trunk(sheaf, roll, height, 0.062, BARK.birch, detail);
  const boughs = detail ? 34 : 22;
  for (let b = 0; b < boughs; b++) {
    const h = b / boughs;
    const y = mix(1.7, height - 0.35, h);
    const azimuth = b * 2.39996 + (roll() - 0.5) * 0.7;
    const length = mix(1.75, 0.5, h ** 1.3) * (0.7 + roll() * 0.5);
    const pitch = mix(0.6, 1.05, h);
    const out = [Math.sin(azimuth) * Math.cos(pitch), Math.sin(pitch), Math.cos(azimuth) * Math.cos(pitch)];
    const root = stem(y);
    const tip = add(root, out, length);
    limb(sheaf, [root, tip], (t) => mix(0.016, 0.005, t), 3, BARK.birch, () => 0.5, (t) => t * length * 0.3);
    const count = detail ? 6 : 4;
    for (let k = 0; k < count; k++) {
      const t = 0.3 + (0.7 * (k + 1)) / count;
      spray(sheaf, add(root, out, length * t), azimuth + (k % 2 ? 1 : -1) * roll() * 1.5, {
        length: (detail ? 0.95 : 1.25) * (0.75 + roll() * 0.5), pitch: 0.35 - roll() * 0.7, sag: 0.5, lift: -0.7, fold: 0.35 + roll() * 0.6, roll: roll() - 0.5,
        rect: BIRCH_SPRAY, steps: detail ? 2 : 1, shade: 0.42, wide: detail ? 1 : 1.25,
      });
    }
  }
  return sheaf.build();
}

function fallenTrunk(seed) {
  const roll = random(seed);
  const sheaf = new Sheaf();
  const length = 8.5;
  const points = Array.from({ length: 9 }, (_, i) => [(roll() - 0.5) * 0.12, 0.14 + 0.02 * i, (i / 8 - 0.5) * length]);
  limb(sheaf, points, (t, a) => mix(0.2, 0.09, t) * (1 + 0.08 * Math.sin(a * 3 + t * 9)), 12, BARK.spruce, () => 0.75);
  for (let k = 0; k < 14; k++) {
    const t = 0.15 + roll() * 0.8;
    const at = points[Math.round(t * 8)];
    spray(sheaf, at, (roll() < 0.5 ? -1 : 1) * (0.7 + roll() * 0.7), { length: 0.6 + roll() * 0.9, pitch: 0.2 + roll() * 0.9, fold: 0, roll: -1.5 + (roll() - 0.5) * 0.8, rect: DEAD, steps: 1, shade: 0.7 });
  }
  return sheaf.build();
}

// Order matches the rows of portraits.webp. `height` and `reach` are used for clearance and culling.
const TREES = [
  { height: 17, reach: 3.2, shape: (detail) => spruce(101, detail, { height: 17, spread: 3, clear: 0.5, radius: 0.17, ragged: 0.03 }) },
  { height: 23, reach: 2.5, shape: (detail) => spruce(211, detail, { height: 23, spread: 2.35, clear: 6.2, radius: 0.2, ragged: 0.12 }) },
  { height: 7.4, reach: 1.8, shape: (detail) => spruce(307, detail, { height: 7.4, spread: 1.65, clear: 0.15, radius: 0.085, ragged: 0.02 }) },
  { height: 18.5, reach: 3, shape: (detail) => pine(401, detail) },
  { height: 8.6, reach: 2.1, shape: (detail) => birch(503, detail) },
].map(({ shape, ...tree }) => {
  const near = shape(true);
  near.computeBoundingBox();
  const { min, max } = near.boundingBox;
  const half = Math.max(max.x, max.z, -min.x, -min.z) * 1.03;
  return { ...tree, near, mid: shape(false), half, top: max.y * 1.015 };
});
const [OPEN_SPRUCE, TALL_SPRUCE, YOUNG_SPRUCE, PINE, BIRCH] = TREES.keys();

const leafy = { texels: [SHEET, SHEET], thinness: 0.55 };
const nearTree = foliage(branches, { ...leafy, band: [-2, -1, LOD.near - BLEND, LOD.near] });
const midTree = foliage(branches, { ...leafy, band: [LOD.near - BLEND, LOD.near, LOD.mid - 2 * BLEND, LOD.mid] });
const farTree = foliage(portraits, {
  band: [LOD.mid - 2 * BLEND, LOD.mid, 9e3, 1e4],
  texels: [1536, 1920],
  defines: { PORTRAIT: '', VIEWS, SPECIES: TREES.length },
  extra: { uCrown: { value: TREES.map(({ half, top }) => new THREE.Vector2(half, top)) } },
  thinness: 0.45,
  vertexColors: false,
  roughness: 0.7,
});
const treeShadow = foliageShadow(farTree);
treeShadow.vertexColors = false;

const portraitCard = new THREE.BufferGeometry();
portraitCard.setAttribute('position', new THREE.Float32BufferAttribute([-1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0], 3));
portraitCard.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
portraitCard.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
portraitCard.setIndex([0, 1, 2, 0, 2, 3]);

/* Undergrowth shapes */

// Rectangles in brush.webp with the size in metres each one stands for.
const CARDS = [
  { rect: [0, 0, 1024, 512], size: [1.5, 0.78] }, // tall straw
  { rect: [1024, 0, 1024, 512], size: [1.5, 0.74] }, // tall sedge
  { rect: [0, 512, 1024, 256], size: [0.95, 0.27] }, // short green
  { rect: [1024, 512, 1024, 256], size: [1, 0.27] }, // short straw
  { rect: [0, 1088, 512, 448], size: [0.75, 0.58] }, // bilberry
  { rect: [512, 1088, 512, 448], size: [0.72, 0.54] }, // bilberry turning red
  { rect: [1024, 1088, 512, 448], size: [0.55, 0.34] }, // lingonberry
  { rect: [1536, 1088, 512, 448], size: [0.8, 0.86] }, // spruce seedling
  { rect: [0, 768, 1024, 320], size: [1, 1] }, // fern
  { rect: [1024, 768, 1024, 320], size: [1, 1] }, // fern gone to rust
];
const [STRAW, SEDGE, GREEN, STUBBLE, BILBERRY, REDBERRY, LINGON, SEEDLING, FERN, RUST] = CARDS.keys();

const WHOLE = [0, 0, SHEET, SHEET]; // leaves uv at 0..1 for the shader to place

function tuft() {
  const roll = random(17);
  const sheaf = new Sheaf();
  for (let k = 0; k < 4; k++) {
    const a = (k / 4) * Math.PI + (roll() - 0.5) * 0.3;
    const along = [Math.cos(a), 0, Math.sin(a)];
    const face = [-along[2], 0, along[0]];
    const shift = (k % 2 ? 1 : -1) * (0.05 + roll() * 0.08);
    const lean = (k % 2 ? 1 : -1) * (0.1 + roll() * 0.12);
    sheaf.weave([0, 0.5, 1].map((t) => [-0.5, 0.5].map((s) => {
      const p = blend3(along, s, face, shift + lean * t * t, [0, 1, 0], t - 0.04);
      return sheaf.vertex(p, blend3([0, 1, 0], 0.8, along, s * 0.9, face, lean * 2), WHOLE, s + 0.5, 1 - t, mix(0.5, 1, t), t * t * 1.3, 1);
    })));
  }
  return sheaf.build();
}

function fern() {
  const roll = random(29);
  const sheaf = new Sheaf();
  for (let k = 0; k < 8; k++) {
    spray(sheaf, [0, -0.02, 0], (k / 8) * TAU + (roll() - 0.5) * 0.5, {
      length: 0.72 + roll() * 0.34, pitch: 1.12 - roll() * 0.3, lift: -1.55, sag: 0, fold: 0.22, roll: (roll() - 0.5) * 0.4, rect: WHOLE, steps: 4, wide: 0.34, shade: 0.45,
    });
  }
  return sheaf.build();
}

const brushMaterial = foliage(brush, {
  band: [-2, -1, BRUSH * 0.72, BRUSH],
  texels: [2048, 1536],
  defines: { BRUSH: '', CARDS: CARDS.length, CENTRE: '0.0' },
  extra: {
    uCard: { value: CARDS.map(({ rect: [x, y, w, h] }) => new THREE.Vector4(x / 2048, 1 - (y + h) / 1536, w / 2048, h / 1536)) },
    uSize: { value: CARDS.map(({ size }) => new THREE.Vector2(...size)) },
  },
  thinness: 0.75,
  roughness: 0.66,
});
const brushShadow = foliageShadow(brushMaterial);
const tuftShape = tuft();
const fernShape = fern();

/* Boulders: a sphere cut by random planes with softened edges, so the outline is never faceted */

function boulder(seed, columns, rows) {
  const roll = random(seed);
  const cuts = Array.from({ length: 15 }, () => {
    const y = roll() * 1.8 - 0.8;
    const a = roll() * TAU;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    return [r * Math.cos(a), y, r * Math.sin(a), 0.62 + roll() * 0.36];
  });
  const surface = (d) => {
    let sum = Math.exp(-14);
    for (const [x, y, z, reach] of cuts) {
      const facing = d[0] * x + d[1] * y + d[2] * z;
      if (facing > 0.05) sum += Math.exp((-14 * reach) / facing);
    }
    const wear = noise(d[0] * 2.6 + 9, d[1] * 2.6 + d[2] * 3.1, seed) * 0.13 + noise(d[0] * 7 + d[2] * 5, d[1] * 7 + 5, seed) * 0.05;
    const r = -Math.log(sum) / 14 - wear;
    return [d[0] * r * 1.15, d[1] * r * 0.82, d[2] * r];
  };
  const position = [];
  const normal = [];
  const index = [];
  for (let j = 0; j <= rows; j++) {
    for (let i = 0; i <= columns; i++) {
      const v = clamp(j / rows, 0.004, 0.996) * Math.PI;
      const u = (i / columns) * TAU;
      const at = (du, dv) => surface([Math.sin(v + dv) * Math.sin(u + du), Math.cos(v + dv), Math.sin(v + dv) * Math.cos(u + du)]);
      const p = at(0, 0);
      const e = 0.05;
      const turn = Math.min(1.2, e / Math.sin(v));
      position.push(...p);
      normal.push(...unit(cross(add(at(0, e), at(0, -e), -1), add(at(turn, 0), at(-turn, 0), -1))));
      if (i && j) {
        const c = j * (columns + 1) + i;
        const b = c - columns - 1;
        index.push(b - 1, c - 1, b, b, c - 1, c);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
  geometry.setIndex(index);
  return geometry;
}

const BOULDERS = [61, 67, 73].map((seed) => ({ near: boulder(seed, 36, 22), mid: boulder(seed, 16, 10) }));
const LOGS = [{ near: fallenTrunk(83) }, { near: fallenTrunk(97) }];

/* Lie of the land */

// Distance to the centreline on a 2 m grid, found by passing the nearest road point between cells.
function surveyRoad(road) {
  const count = road.length / 2;
  const points = new Float32Array((count + LEAD_IN) * 2);
  points.set(road, LEAD_IN * 2);
  const [x0, z0, x1, z1] = road;
  for (let i = 0; i < LEAD_IN; i++) {
    points[2 * i] = x0 - (x1 - x0) * (LEAD_IN - i);
    points[2 * i + 1] = z0 - (z1 - z0) * (LEAD_IN - i);
  }
  let left = Infinity, right = -Infinity, near = Infinity, far = -Infinity;
  for (let i = 0; i < points.length; i += 2) {
    left = Math.min(left, points[i]);
    right = Math.max(right, points[i]);
    near = Math.min(near, points[i + 1]);
    far = Math.max(far, points[i + 1]);
  }
  const step = 2;
  const margin = REACH + 2 * TILE;
  left = Math.floor((left - margin) / TILE) * TILE;
  near = Math.floor((near - margin) / TILE) * TILE;
  const columns = Math.ceil((right + margin - left) / step) + 1;
  const rows = Math.ceil((far + margin - near) / step) + 1;
  const nearest = new Int32Array(columns * rows).fill(-1);
  const field = new Float32Array(columns * rows).fill(1e6);
  const offer = (i, j, p) => {
    if (p < 0) return;
    const d = Math.hypot(left + i * step - points[2 * p], near + j * step - points[2 * p + 1]);
    const c = j * columns + i;
    if (d < field[c]) {
      field[c] = d;
      nearest[c] = p;
    }
  };
  for (let p = 0; p < points.length / 2; p++) {
    offer(Math.round((points[2 * p] - left) / step), Math.round((points[2 * p + 1] - near) / step), p);
  }
  for (let pass = 0; pass < 2; pass++) {
    for (const s of [1, -1]) {
      for (let b = 1; b < rows - 1; b++) {
        const j = s > 0 ? b : rows - 1 - b;
        for (let a = 1; a < columns - 1; a++) {
          const i = s > 0 ? a : columns - 1 - a;
          const c = j * columns + i;
          offer(i, j, nearest[c - s]);
          offer(i, j, nearest[c - s * columns]);
          offer(i, j, nearest[c - s * columns - 1]);
          offer(i, j, nearest[c - s * columns + 1]);
        }
      }
    }
  }
  const distance = (x, z) => {
    const u = clamp((x - left) / step, 0, columns - 1.001);
    const v = clamp((z - near) / step, 0, rows - 1.001);
    const i = Math.floor(u);
    const j = Math.floor(v);
    const c = j * columns + i;
    return mix(mix(field[c], field[c + 1], u - i), mix(field[c + columns], field[c + columns + 1], u - i), v - j);
  };
  return { distance, left, near, right: left + (columns - 1) * step, far: near + (rows - 1) * step, x0, z0 };
}

function shapeLand(road, seed) {
  const survey = surveyRoad(road);
  const { distance, x0, z0 } = survey;
  const [s1, s2, s3, s4, s5, s6] = Array.from({ length: 6 }, (_, i) => Math.floor(hash(i, 77, seed) * 0x7fffffff));

  const pool = { x: x0 - 27, y: -2.1, z: z0 - 47, radius: 24 };

  // View from behind the start line: angle left of the road, and how far out.
  const sight = (x, z) => {
    const dx = x - x0 - 2;
    const dz = z - z0 - 14;
    return [Math.atan2(-dx, -dz), Math.hypot(dx, dz)];
  };
  // Mire left of the opening straight, kept open toward the sun and the mountains.
  const clearing = (x, z) => {
    const [angle, range] = sight(x, z);
    const ragged = (noise(x / 9, z / 9, s6) - 0.5) * 0.1;
    return smooth(0.17, 0.24, angle + ragged) * smooth(0.76, 0.66, angle + ragged) * smooth(142, 118, range) * smooth(12, 20, range);
  };
  // Broader fan without hills, so the skyline stays low behind it.
  const lowland = (x, z) => {
    const [angle, range] = sight(x, z);
    return smooth(-0.34, -0.12, angle) * smooth(1.15, 0.85, angle) * smooth(330, 210, range);
  };
  // Parallel shafts of sun reach through the canopy where this is high. Constant along each ray.
  const shaft = (x, z) => {
    const w = -(x - x0) * SUN.z + (z - z0) * SUN.x;
    if (Math.abs(w) < 6.5) return 1;
    return smooth(0.44, 0.6, noise(w / 13, 0.5, s5) * 0.75 + noise(w / 4.5, 7.5, s5) * 0.25);
  };

  const height = (x, z, d = distance(x, z)) => {
    if (d < SHOULDER) return -0.035 - 0.22 * smooth(6.1, 4.6, d); // well under the road, so the two never flicker far away
    const open = clearing(x, z);
    const hills = (noise(x / 96, z / 96, s1) * 27 + noise(x / 38, z / 38, s2) * 8 - 9) * (1 - Math.max(open, lowland(x, z) * 0.85));
    const hollow = open * smooth(8.5, 24, d) * (1.7 + 1.1 * smooth(21, 7, Math.hypot(x - pool.x, z - pool.z)));
    const verge = smooth(SHOULDER, 10, d);
    const ditch = -0.34 * smooth(SHOULDER, 7.9, d) * smooth(11, 8.6, d);
    const lumps = (noise(x / 6.5, z / 6.5, s3) - 0.5) * 1.1 + (noise(x / 2.1, z / 2.1, s4) - 0.5) * 0.34;
    const edge = smooth(REACH - 34, REACH + 6, d) * 40; // the far rim drops out of sight behind its own trees
    return -0.035 + ditch + verge * lumps * mix(1, 0.35, open) + smooth(10, 70, d) * hills - hollow + verge * 0.12 - edge;
  };
  // How much direct sun reaches the forest floor where the shadow map does not cover it.
  const sunlight = (x, z, d) => clamp(Math.max(1 - smooth(11, 26, d), clearing(x, z), shaft(x, z) * 0.75), 0.16, 1);

  return { ...survey, pool, clearing, shaft, height, sunlight, thicket: (x, z) => noise(x / 21, z / 21, s2 ^ 5) * 0.7 + noise(x / 7, z / 7, s4 ^ 9) * 0.3 };
}

/* Terrain in tiles, finest beside the road */

function buildTerrain(land) {
  const columns = Math.ceil((land.right - land.left) / TILE);
  const rows = Math.ceil((land.far - land.near) / TILE);
  const steps = new Uint8Array(columns * rows);
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < columns; i++) {
      const d = land.distance(land.left + (i + 0.5) * TILE, land.near + (j + 0.5) * TILE) - TILE * 0.7;
      steps[j * columns + i] = d > REACH ? 0 : d < 22 ? 1 : d < 62 ? 2 : d < 110 ? 4 : 8;
    }
  }
  const stepAt = (i, j) => (i < 0 || j < 0 || i >= columns || j >= rows ? 0 : steps[j * columns + i]);
  const tiles = [];
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < columns; i++) {
      const step = stepAt(i, j);
      if (step) tiles.push(terrainTile(land, land.left + i * TILE, land.near + j * TILE, step, [stepAt(i - 1, j), stepAt(i + 1, j), stepAt(i, j - 1), stepAt(i, j + 1)]));
    }
  }
  return tiles;
}

function terrainTile(land, x0, z0, step, [west, east, north, south]) {
  const n = TILE / step;
  const m = n + 1;
  const wide = n + 3; // one extra ring for normals
  const heights = new Float32Array(wide * wide);
  for (let j = 0; j < wide; j++) {
    for (let i = 0; i < wide; i++) heights[j * wide + i] = land.height(x0 + (i - 1) * step, z0 + (j - 1) * step);
  }
  const position = new Float32Array(m * m * 3);
  const normal = new Float32Array(m * m * 3);
  const cover = new Uint8Array(m * m * 4);
  // Along a border with a coarser tile, follow the coarser tile's straight edges.
  const seam = (along, coarse, at) => {
    const from = Math.floor((along * step) / coarse) * coarse;
    const t = (along * step - from) / coarse;
    return t ? mix(at(from), at(from + coarse), t) : at(from);
  };
  for (let j = 0, v = 0; j < m; j++) {
    for (let i = 0; i < m; i++, v++) {
      const c = (j + 1) * wide + i + 1;
      const x = x0 + i * step;
      const z = z0 + j * step;
      let y = heights[c];
      if (i === 0 && west > step) y = seam(j, west, (t) => land.height(x, z0 + t));
      else if (i === n && east > step) y = seam(j, east, (t) => land.height(x, z0 + t));
      else if (j === 0 && north > step) y = seam(i, north, (t) => land.height(x0 + t, z));
      else if (j === n && south > step) y = seam(i, south, (t) => land.height(x0 + t, z));
      position.set([x, y, z], v * 3);
      normal.set(unit([heights[c - 1] - heights[c + 1], 2 * step, heights[c - wide] - heights[c + wide]]), v * 3);

      const d = land.distance(x, z);
      const open = land.clearing(x, z);
      const thick = land.thicket(x, z);
      cover[v * 4] = 255 * smooth(9.3, 7, d + (thick - 0.5) * 3);
      cover[v * 4 + 1] = 255 * clamp(smooth(0.3, 0.62, thick) * 0.85 + open * 0.5, 0, 1);
      cover[v * 4 + 2] = 255 * clamp(Math.max(open * 0.8, smooth(16, 9, d) * 0.6), 0, 1);
      cover[v * 4 + 3] = 255 * land.sunlight(x, z, d);
    }
  }
  const index = new Uint16Array(n * n * 6);
  for (let j = 0, k = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const a = j * m + i;
      index.set([a, a + m, a + 1, a + 1, a + m, a + m + 1], k);
      k += 6;
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(position, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normal, 3));
  geometry.setAttribute('cover', new THREE.BufferAttribute(cover, 4, true));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  const mesh = new THREE.Mesh(geometry, groundMaterial);
  mesh.receiveShadow = true;
  return mesh;
}

/* Planting */

const spin = new THREE.Quaternion();
const lean = new THREE.Euler();
const spot = new THREE.Vector3();
const girth = new THREE.Vector3();
const pose = new THREE.Matrix4();

function stand(x, y, z, turn, wide, tall, tilt = 0, tip = 0) {
  return pose.compose(spot.set(x, y, z), spin.setFromEuler(lean.set(tilt, turn, tip, 'YXZ')), girth.set(wide, tall, wide)).elements;
}

// Visits a jittered grid whose points depend only on the seed and position.
function scatter(land, size, reach, seed, visit) {
  const i0 = Math.floor(land.left / size);
  const i1 = Math.ceil(land.right / size);
  const j0 = Math.floor(land.near / size);
  const j1 = Math.ceil(land.far / size);
  // Skip whole blocks that lie outside the reach.
  const block = Math.max(1, Math.round(16 / size));
  const slack = block * size * 0.75 + size;
  for (let bj = j0; bj < j1; bj += block) {
    for (let bi = i0; bi < i1; bi += block) {
      const middle = land.distance((bi + block / 2) * size, (bj + block / 2) * size);
      if (middle > reach + slack || middle < SHOULDER - slack) continue;
      for (let j = bj; j < bj + block; j++) {
        for (let i = bi; i < bi + block; i++) {
          const x = (i + 0.08 + 0.84 * hash(i, j, seed)) * size;
          const z = (j + 0.08 + 0.84 * hash(i, j, seed ^ 0x51ab)) * size;
          const d = land.distance(x, z);
          if (d > SHOULDER - 0.4 && d < reach) visit(x, z, d, random(Math.floor(hash(i, j, seed ^ 0x77c1) * 0xffffffff)));
        }
      }
    }
  }
}

function plantTrees(land, seed) {
  const trees = [];
  scatter(land, 3.3, REACH - 6, seed ^ 0x3a17, (x, z, d, roll) => {
    const open = land.clearing(x, z);
    const thick = land.thicket(x, z);
    const density = mix(0.74, 0.34, smooth(48, 130, d)) * mix(0.3, 1, smooth(0.26, 0.42, thick));
    if (roll() > density * (1 - open)) return;
    // Open-grown spruces and saplings line the road; tall bare-stemmed ones stand behind.
    const edge = smooth(24, 10, d);
    const dry = noise(x / 46, z / 46, seed ^ 0x9d1);
    const pick = roll();
    let kind = TALL_SPRUCE;
    if (pick < 0.025 + edge * 0.05) kind = BIRCH;
    else if (pick < 0.1 + edge * 0.32) kind = YOUNG_SPRUCE;
    else if (dry > 0.6 && pick > 0.5) kind = PINE;
    else if (roll() < 0.32 + edge * 0.45) kind = OPEN_SPRUCE;
    const tree = TREES[kind];
    const size = kind === YOUNG_SPRUCE ? 0.4 + roll() * 0.85 : 0.74 + roll() * 0.5;
    const stout = size * (0.88 + roll() * 0.3);
    if (d < SHOULDER + 0.9 + tree.reach * stout) return;
    const shaft = land.shaft(x, z);
    trees.push({
      kind, x, z,
      y: land.height(x, z, d) - 0.12,
      radius: tree.reach * stout,
      top: tree.height * size,
      size: 1,
      matrix: [...stand(x, land.height(x, z, d) - 0.12, z, roll() * TAU, stout, size, (roll() - 0.5) * 0.05, (roll() - 0.5) * 0.05)],
      shade: [roll(), land.sunlight(x, z, d)],
      casts: roll() > shaft * (d < 17 ? 0.62 : 0.94),
    });
  });
  return trees;
}

function placeRocks(land, seed) {
  const rocks = [];
  const place = (x, z, d, roll, size) => {
    if (d < SHOULDER + 0.35 + size * 1.25) return;
    const squat = size * (0.8 + roll() * 0.35);
    rocks.push({
      kind: Math.floor(roll() * BOULDERS.length),
      x, z,
      y: land.height(x, z, d) + squat * 0.1,
      radius: size * 1.2,
      top: size,
      size: clamp(1.6 * Math.sqrt(size), 0.5, 2),
      matrix: [...stand(x, land.height(x, z, d) + squat * 0.1, z, roll() * TAU, size, squat, (roll() - 0.5) * 0.6, (roll() - 0.5) * 0.6)],
      shade: [0.72 + roll() * 0.4, d < 9 ? roll() * 0.4 : 0.35 + roll() * 0.65, roll() * 9],
    });
  };
  // Boulders gather where the ground is stony; cobbles collect along the ditch.
  scatter(land, 4.6, 74, seed ^ 0x60c5, (x, z, d, roll) => {
    if (roll() < 0.11 + 0.3 * smooth(0.6, 0.75, noise(x / 17, z / 17, seed ^ 0x1c3))) place(x, z, d, roll, 0.28 + roll() ** 4 * 1.5);
  });
  scatter(land, 0.9, 10.5, seed ^ 0x2f0b, (x, z, d, roll) => {
    if (roll() < 0.2 * smooth(0.35, 0.65, land.thicket(x * 2, z * 2))) place(x, z, d, roll, 0.05 + roll() ** 3 * 0.24);
  });
  return rocks;
}

function layLogs(land, seed) {
  const logs = [];
  scatter(land, 21, 42, seed ^ 0x4be9, (x, z, d, roll) => {
    if (d < 14 || roll() < 0.35) return;
    logs.push({
      kind: Math.floor(roll() * LOGS.length),
      x, z,
      y: land.height(x, z, d),
      radius: 5,
      top: 1,
      size: 1,
      matrix: [...stand(x, land.height(x, z, d) - 0.03, z, roll() * TAU, 0.85 + roll() * 0.5, 0.85 + roll() * 0.5)],
      shade: [roll(), land.sunlight(x, z, d), 0],
    });
  });
  return logs;
}

// Undergrowth, grouped into square cells and shuffled so that drawing fewer thins it evenly.
function plantBrush(land, seed) {
  const cells = new Map();
  const put = (x, z, d, roll, card, size) => {
    const key = `${Math.floor(x / BRUSH_CELL)},${Math.floor(z / BRUSH_CELL)},${card >= FERN ? 1 : 0}`;
    let cell = cells.get(key);
    if (!cell) cells.set(key, cell = { fern: card >= FERN, plants: [] });
    const tall = size * (0.78 + roll() * 0.45);
    const sun = land.sunlight(x, z, d);
    cell.plants.push({
      order: roll(),
      matrix: [...stand(x, land.height(x, z, d) - 0.02, z, roll() * TAU, size, tall, (roll() - 0.5) * 0.24, (roll() - 0.5) * 0.24)],
      tint: roll(),
      card: card + sun * 0.79,
    });
  };
  const thin = LEAN ? 0.55 : 1;
  scatter(land, 0.6, 17, seed ^ 0x18d7, (x, z, d, roll) => {
    const thick = land.thicket(x, z);
    const verge = smooth(SHOULDER - 0.2, 7.9, d);
    if (roll() > thin * mix(0.3, 0.88, verge) * mix(0.5, 1, smooth(0.3, 0.55, thick))) return;
    const pick = roll();
    if (d < 7.5) return void put(x, z, d, roll, pick < 0.4 ? STUBBLE : GREEN, 0.4 + roll() * 0.45);
    const wood = smooth(9.5, 15, d + (thick - 0.5) * 7);
    if (pick < wood) {
      const under = roll();
      const card = under < 0.4 ? BILBERRY : under < 0.47 ? REDBERRY : under < 0.66 ? LINGON : under < 0.79 ? FERN : under < 0.86 ? RUST : under < 0.9 ? SEEDLING : GREEN;
      put(x, z, d, roll, card, 0.72 + roll() * 0.6);
    } else {
      const kind = roll() * 0.6 + thick * 0.4;
      const card = kind < 0.3 ? STRAW : kind < 0.58 ? SEDGE : kind < 0.68 ? STUBBLE : kind < 0.96 ? GREEN : REDBERRY;
      put(x, z, d, roll, card, (0.62 + roll() * 0.55) * mix(0.62, 1, smooth(7.4, 9.4, d)));
    }
  });
  scatter(land, 1.05, 48, seed ^ 0x7e21, (x, z, d, roll) => {
    if (d < 16) return;
    const open = land.clearing(x, z);
    const thick = land.thicket(x, z);
    if (roll() > thin * mix(mix(0.62, 0.34, smooth(18, 46, d)) * smooth(0.24, 0.5, thick) + 0.08, 0.95, open)) return;
    const pick = roll();
    if (open > 0.4 && land.height(x, z, d) < land.pool.y - 0.12) return;
    if (open > 0.4) return void put(x, z, d, roll, pick < 0.5 ? STRAW : pick < 0.88 ? SEDGE : pick < 0.95 ? REDBERRY : STUBBLE, 0.8 + roll() * 0.65);
    const card = pick < 0.4 ? BILBERRY : pick < 0.45 ? REDBERRY : pick < 0.6 ? LINGON : pick < 0.78 ? FERN : pick < 0.85 ? RUST : pick < 0.91 ? SEEDLING : GREEN;
    put(x, z, d, roll, card, 0.9 + roll() * 0.8);
  });
  return [...cells.values()].map(brushCell);
}

function instanced(geometry, material, count) {
  const mesh = new THREE.InstancedMesh(geometry, material, count);
  mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3), 3);
  mesh.receiveShadow = true;
  return mesh;
}

const REST = new THREE.Vector3();
function boundCell(mesh, items, reach) {
  const box = new THREE.Box3();
  for (const { matrix } of items) box.expandByPoint(REST.set(matrix[12], matrix[13], matrix[14]));
  mesh.boundingSphere = box.expandByScalar(reach).getBoundingSphere(new THREE.Sphere());
}

function brushCell({ fern: ferny, plants }) {
  plants.sort((a, b) => a.order - b.order);
  const mesh = instanced(ferny ? fernShape : tuftShape, brushMaterial, plants.length);
  plants.forEach(({ matrix, tint, card }, i) => {
    mesh.instanceMatrix.array.set(matrix, i * 16);
    mesh.instanceColor.array.set([tint, i / plants.length, card], i * 3);
  });
  mesh.customDepthMaterial = brushShadow;
  boundCell(mesh, plants, 1.2);
  mesh.userData.total = plants.length;
  return mesh;
}

// Every tree also stands as a flat picture: seen in the distance, and casting the shadow nearby.
function portraitCells(trees) {
  const size = 80;
  const cells = new Map();
  for (const tree of trees) {
    const key = `${Math.floor(tree.x / size)},${Math.floor(tree.z / size)}`;
    if (!cells.has(key)) cells.set(key, []);
    cells.get(key).push(tree);
  }
  return [...cells.values()].map((group) => {
    const mesh = instanced(portraitCard, farTree, group.length);
    group.forEach(({ matrix, shade, kind, casts }, i) => {
      mesh.instanceMatrix.array.set(matrix, i * 16);
      mesh.instanceColor.array.set([...shade, kind + (casts ? 0.5 : 0)], i * 3);
    });
    mesh.castShadow = true;
    mesh.customDepthMaterial = treeShadow;
    boundCell(mesh, group, 27);
    return mesh;
  });
}

/* Detailed models near the camera, chosen again as it moves */

const frustum = new THREE.Frustum();
const projection = new THREE.Matrix4();
const ball = new THREE.Sphere();

class Crowd {
  // `levels` lists [geometry key, material, nearest, farthest]; distances scale with each item's size.
  constructor(items, models, levels, { shadow = false, capacity }) {
    this.items = items;
    this.range = levels.at(-1)[3];
    this.lift = models[0].height ? 6 : 0; // matches CENTRE in the shader
    this.levels = levels.map(([key, material, near, far]) => ({
      near,
      far,
      meshes: models.map((model) => {
        const mesh = instanced(model[key], material, Math.min(capacity, items.length));
        mesh.count = 0;
        mesh.frustumCulled = false;
        mesh.castShadow = shadow;
        mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
        return mesh;
      }),
    }));
    this.meshes = this.levels.flatMap((level) => level.meshes);
    this.cells = new Map();
    for (const item of items) {
      const key = `${Math.floor(item.x / TILE)},${Math.floor(item.z / TILE)}`;
      if (!this.cells.has(key)) this.cells.set(key, { x: (Math.floor(item.x / TILE) + 0.5) * TILE, z: (Math.floor(item.z / TILE) + 0.5) * TILE, items: [] });
      this.cells.get(key).items.push(item);
    }
  }

  gather(eye) {
    const seen = [];
    const reach = this.range * 2 + TILE; // the largest boulders are drawn from twice as far
    for (const cell of this.cells.values()) {
      if (Math.abs(cell.x - eye.x) > reach || Math.abs(cell.z - eye.z) > reach) continue;
      for (const item of cell.items) {
        const away = Math.hypot(item.x - eye.x, item.y + this.lift - eye.y, item.z - eye.z) / Math.min(2, item.size);
        if (away > this.range + 2) continue;
        ball.center.set(item.x, item.y + item.top / 2, item.z);
        ball.radius = Math.hypot(item.top / 2, item.radius) + 3;
        if (!frustum.intersectsSphere(ball)) continue;
        item.away = away;
        seen.push(item);
      }
    }
    seen.sort((a, b) => a.away - b.away); // nearest first, so hidden foliage is rejected early
    for (const mesh of this.meshes) mesh.count = 0;
    for (const item of seen) {
      for (const { near, far, meshes } of this.levels) {
        if (item.away < near - 1.5 || item.away > far + 1.5) continue;
        const mesh = meshes[item.kind];
        if (mesh.count === mesh.instanceMatrix.count) continue;
        mesh.instanceMatrix.array.set(item.matrix, mesh.count * 16);
        mesh.instanceColor.array.set(item.shade, mesh.count * 3);
        mesh.count++;
      }
    }
    for (const { instanceMatrix, instanceColor, count } of this.meshes) {
      if (!count) continue;
      for (const attribute of [instanceMatrix, instanceColor]) {
        attribute.clearUpdateRanges();
        attribute.addUpdateRange(0, count * attribute.itemSize);
        attribute.needsUpdate = true;
      }
    }
  }
}

// Dark bog water in the clearing. Its shore is wherever the ground dips below it.
function fillPool({ pool }) {
  const mesh = new THREE.Mesh(new THREE.CircleGeometry(pool.radius, 40).rotateX(-Math.PI / 2), poolMaterial);
  mesh.position.set(pool.x, pool.y, pool.z);
  mesh.receiveShadow = true;
  return mesh;
}

/**
 * Grows the landscape around a road and adds it to the scene.
 * @param {THREE.Scene} scene
 * @param {Float32Array} road interleaved x, z of the centreline at every metre
 * @param {number} seed
 * @returns {() => void} removes this stage's scenery and frees its buffers
 */
export function createForest(scene, road, seed) {
  const land = shapeLand(road, seed);
  const terrain = buildTerrain(land);
  const trees = plantTrees(land, seed);
  const portraitMeshes = portraitCells(trees);
  const brushMeshes = plantBrush(land, seed);
  const pool = fillPool(land);
  const crowds = [
    new Crowd(trees, TREES, [['near', nearTree, 0, LOD.near], ['mid', midTree, LOD.near - BLEND, LOD.mid]], { capacity: 600 }),
    new Crowd(placeRocks(land, seed), BOULDERS, [['near', rockMaterial, 0, 24], ['mid', rockMaterial, 24, LEAN ? 50 : 80]], { shadow: true, capacity: 700 }),
    new Crowd(layLogs(land, seed), LOGS, [['near', nearTree, 0, LOD.near]], { capacity: 40 }),
  ];

  const group = new THREE.Group();
  group.name = 'forest';
  group.add(...terrain, pool, ...portraitMeshes, ...brushMeshes, ...crowds.flatMap((crowd) => crowd.meshes));
  group.traverse((object) => {
    object.matrixAutoUpdate = false;
    object.updateMatrix();
  });
  scene.add(group);

  const eye = uniforms.eye.value;
  const lastEye = new THREE.Vector3(Infinity, 0, 0);
  const lastView = new THREE.Matrix4();
  const before = scene.onBeforeRender;

  function follow(renderer, world, camera, target) {
    before.call(this, renderer, world, camera, target);
    eye.setFromMatrixPosition(camera.matrixWorld);
    if (!STILL) uniforms.time.value = (performance.now() / 1000) % 3600;
    projection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const turned = projection.elements.some((v, i) => i < 12 && Math.abs(v - lastView.elements[i]) > 0.02);
    if (!turned && eye.distanceToSquared(lastEye) < 1) return;
    lastEye.copy(eye);
    lastView.copy(projection);
    frustum.setFromProjectionMatrix(projection, camera.coordinateSystem);
    for (const crowd of crowds) crowd.gather(eye);
    for (const mesh of brushMeshes) {
      const { center, radius } = mesh.boundingSphere;
      const away = Math.max(0, center.distanceTo(eye) - radius);
      mesh.visible = away < BRUSH;
      mesh.castShadow = away < 14;
      // Same thinning curve as the shader, evaluated at the cell's nearest point.
      mesh.count = Math.ceil(mesh.userData.total * mix(1, 0.22, smooth(16, 62, away)) * (1 - smooth(BRUSH * 0.72, BRUSH, away)));
    }
  }
  scene.onBeforeRender = follow;

  return () => {
    if (scene.onBeforeRender === follow) scene.onBeforeRender = before;
    scene.remove(group);
    for (const tile of terrain) tile.geometry.dispose();
    pool.geometry.dispose();
    for (const mesh of [...portraitMeshes, ...brushMeshes, ...crowds.flatMap((crowd) => crowd.meshes)]) mesh.dispose();
  };
}
