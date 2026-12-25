import * as THREE from 'three';
import { createLens } from './lens.js';
import { createCar } from './car.js';
import { createForest, forestReady } from './forest.js';
import { createRoad, roadReady } from './road.js';
import { tireSpray } from './spray.js';

const sun = new THREE.Vector3(-70, 28, -145).normalize();
const { lerp, clamp, smoothstep } = THREE.MathUtils;

async function daylight(scene) {
  // CC0 composite: Poly Haven's Alps Field (Andreas Mischok) and
  // Kloppenheim 06 Pure Sky (Greg Zaal & Jarod Guest).
  const panorama = await new THREE.TextureLoader().loadAsync('./alpine/dusk.jpg');
  panorama.colorSpace = THREE.SRGBColorSpace;
  panorama.mapping = THREE.EquirectangularReflectionMapping;
  panorama.wrapS = THREE.RepeatWrapping;
  scene.environment = panorama;
  scene.environmentIntensity = 1.55;
  scene.environmentRotation.y = Math.PI / 2;
  const sky = new THREE.Mesh(new THREE.SphereGeometry(440, 48, 24), new THREE.ShaderMaterial({
    uniforms: { dusk: { value: panorama }, sun: { value: sun } },
    vertexShader: `varying vec3 direction;
      void main() {
        direction = position;
        gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.);
      }`,
    fragmentShader: `uniform sampler2D dusk; uniform vec3 sun; varying vec3 direction;
      void main() {
        vec3 d = normalize(direction);
        vec2 uv = vec2(.5+atan(d.x,-d.z)/6.2831853,.5+asin(d.y)/3.14159265);
        vec3 color = texture2D(dusk,uv).rgb;
        float dist = length(d - sun);
        color *= 1.12 + .48 * max(d.y,0.);
        color += (22.*(1.-smoothstep(.006,.009,dist)) + 2.7*exp(-24.*dist))*vec3(1.,.68,.31);
        gl_FragColor = vec4(color,1.);
      }`,
    side: THREE.BackSide, depthWrite: false,
  }));
  sky.frustumCulled = false;
  sky.renderOrder = -100;
  scene.fog = new THREE.FogExp2(0xa2b2be, .0085);
  const key = new THREE.DirectionalLight(0xffd49e, 3.75);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { near: 1, far: 170, top: 22, left: -34, right: 34, bottom: -22 });
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.normalBias = .029;
  key.shadow.bias = -.00016;
  const fill = new THREE.HemisphereLight(0xd1e2ff, 0x9a806a, 1.08);
  scene.add(sky, key, key.target, fill);
  return key;
}

function falloff() {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 1, 64, 64, 64);
  for (const [stop, opacity] of [[0,1],[.13,.82],[.36,.37],[.72,.064],[1,0]]) g.addColorStop(stop, `rgba(255,255,255,${opacity})`);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

function carLighting(car) {
  const gradient = falloff();
  const contact = new THREE.Mesh(new THREE.PlaneGeometry(3.8, 7), new THREE.MeshBasicMaterial({
    map: gradient, transparent: true, color: 0x030304, opacity: .96, depthWrite: false,
  }));
  contact.rotation.x = -Math.PI / 2;
  contact.position.y = .021;
  car.add(contact);
  const glow = new THREE.SpriteMaterial({
    map: gradient, opacity: .4, transparent: true, color: 0xff2306, blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const rear = new THREE.PointLight(0xff1900, 3.5, 3.9);
  rear.position.set(0, .55, 2.35);
  car.add(rear);
  for (const sign of [-1, 1]) {
    const light = new THREE.SpotLight(0xfff0d5, 160, 34, .38, .68, 1.7);
    light.position.set(sign * .625, .63, -1.99);
    light.target.position.set(sign * 1.5, 0, -14);
    const tail = new THREE.Sprite(glow);
    tail.position.set(.60 * sign, .825, 1.97);
    tail.scale.set(1.24, .58, 1);
    car.getObjectByName('chassis').add(tail);
    car.add(light, light.target);
  }
  return pedal => {
    glow.opacity = pedal < 0 ? .8 : .22;
    rear.intensity = pedal < 0 ? 8 : 1.6;
  };
}

function rangefinder(scene) {
  const geometry = new THREE.BufferGeometry();
  const points = new THREE.BufferAttribute(new Float32Array(7 * 6), 3);
  geometry.setAttribute('position', points);
  const material = new THREE.LineBasicMaterial({ color: 0xffdb80, transparent: true, opacity: .84, depthTest: false });
  const rays = new THREE.LineSegments(geometry, material);
  rays.renderOrder = 5;
  rays.frustumCulled = false;
  scene.add(rays);
  return (visible, a, b, t, pos) => {
    rays.visible = visible;
    if (!visible) return;
    for (let i = 0; i < 14; i += 2) {
      points.setXYZ(i, pos.x, .26, pos.z);
      points.setXYZ(i + 1, lerp(a[i], b[i], t), .26, lerp(a[i+1], b[i+1], t));
    }
    points.needsUpdate = true;
  };
}

export async function createStage(canvas, invalidate) {
  // Some stage textures stream in after the first paused frame.
  THREE.DefaultLoadingManager.onLoad = invalidate;
  const renderer = new THREE.WebGLRenderer({ canvas, powerPreference: 'high-performance' });
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(43, 1, .08, 520);
  const [key] = await Promise.all([daylight(scene), roadReady, forestReady]);
  const lens = createLens(renderer, scene, camera, sun);
  const { root, update } = createCar();
  const lighting = carLighting(root);
  const sensors = rangefinder(scene);
  const spray = tireSpray(scene);
  scene.add(root);
  let clearForest, clearRoad;
  function load(path, seed) {
    clearForest?.(); clearRoad?.();
    clearRoad = createRoad(scene, path, seed);
    clearForest = createForest(scene, path, seed);
    lens.attach();
  }

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const scale = Math.min(devicePixelRatio, Math.sqrt(2350000 / (w*h)), 2);
    camera.aspect = w / h;
    renderer.setSize(Math.round(w * scale), Math.round(h * scale), false);
    lens.resize(canvas.width, canvas.height);
  }
  resize();
  const target = new THREE.Vector3(), offset = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
  const car = { speed: 0, steer: 0, pedal: 0, yaw: 0, lateral: 0, wheel: 0, time: 0 };
  const fields = Object.keys(car).slice(0, -1);
  function draw(frames, tick, view, motion) {
    const i = Math.floor(tick), t = tick - i;
    const a = frames[i], b = frames[i+1] || a;
    for (const k of fields) car[k] = lerp(a[k], b[k], t);
    car.time = tick * .05;
    const heading = -lerp(a.heading, b.heading, t) - Math.PI / 2;
    root.rotation.y = heading;
    root.position.set(lerp(a.x, b.x, t), 0, lerp(a.y, b.y, t));
    update(car);
    lighting(car.pedal);
    spray(frames, tick, canvas.height);
    sensors(view.sensors, a.rays, b.rays, t, root.position);
    key.target.position.set(0, 0, -10).applyAxisAngle(up, heading).add(root.position);
    key.position.copy(key.target.position).addScaledVector(sun, 96);

    // The simulation stays planar. Camera inertia comes from the recent
    // trajectory, so even frame-by-frame reverse scrubbing is deterministic.
    const wide = clamp(1.45 / camera.aspect, 1, 2.55);
    const chase = view.camera === 'Chase';
    const launch = chase ? 1 - smoothstep(car.time, .2, 2.7) : 0;
    let pan = heading, fov;
    if (chase) {
      const old = frames[Math.max(i-5,0)];
      pan += .66 * (lerp(a.heading, b.heading, t) - old.heading);
      offset.set(lerp(.12, 3.23, launch), lerp(2.38, 1.56, launch), lerp(6.8, 5.65, launch));
      target.set(-launch * .88, lerp(.95, 1.045, launch), lerp(-3.2, -.94, launch));
      fov = lerp(43 + car.speed * .17, 37.5, launch);
    } else if (view.camera === 'Hood') {
      offset.set(0, 1.34, -.69);
      target.set(0, .52, -13);
      fov = 69;
    } else if (view.camera === 'Drone') {
      offset.set(.05, 33, 11);
      target.set(0, 0, -7);
      fov = 55;
    } else {
      offset.set(-2.85, 1.01, -5.0);
      target.set(-.29, .86, 0);
      fov = 40;
    }
    if (view.camera !== 'Hood') {
      // On portrait screens widen the close-up without stretching the lens.
      const close = view.camera === 'Front' ? 1 : launch;
      const portrait = Math.max(1, .60 / camera.aspect);
      offset.multiplyScalar(view.distance * lerp(1, portrait, close));
      const length = offset.length();
      const pitch = clamp(Math.asin(offset.y / length) + view.tilt, .055, 1.55);
      const yaw = Math.atan2(offset.x, offset.z) + view.orbit;
      offset.setFromSphericalCoords(length, Math.PI / 2 - pitch, yaw);
    }
    camera.position.copy(offset).applyAxisAngle(up, pan).add(root.position);
    target.applyAxisAngle(up, heading).add(root.position);
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(fov / 2)) * Math.pow(wide, .74)));
    camera.updateProjectionMatrix();
    camera.lookAt(target);
    camera.rotateZ(chase ? car.yaw * .018 : 0);
    lens.render(root, motion && chase ? smoothstep(car.speed, 5, 24) : 0);
  }
  return { load, resize, draw };
}
