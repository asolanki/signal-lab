import * as THREE from 'three';

// A short wake of atomized water, sampled from actual past wheel positions.
// All motion is a function of the replay clock, including when it runs backwards.
export function tireSpray(scene) {
  const count = 96;
  const geometry = new THREE.BufferGeometry();
  const centers = new THREE.BufferAttribute(new Float32Array(count * 3), 3).setUsage(THREE.DynamicDrawUsage);
  const specs = new THREE.BufferAttribute(new Float32Array(count * 3), 3).setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute('position', centers);
  geometry.setAttribute('spray', specs);
  const material = new THREE.ShaderMaterial({
    uniforms: { height: { value: 1 } },
    transparent: true, depthWrite: false,
    vertexShader: `attribute vec3 spray; uniform float height; varying vec2 smoke;
      void main() {
        smoke = spray.yz;
        vec4 p = modelViewMatrix * vec4(position, 1.);
        gl_Position = projectionMatrix * p;
        gl_PointSize = clamp(height * projectionMatrix[1][1] * spray.x / max(1.0,-p.z), 1., 144.);
      }`,
    fragmentShader: `varying vec2 smoke;
      void main() {
        vec2 uv = gl_PointCoord - .5;
        float mask = max(0., 1. - 4.*dot(uv,uv));
        vec3 color = mix(vec3(.51,.52,.53), vec3(1.,.23,.095), smoke.y);
        gl_FragColor = vec4(color, mask*mask * smoke.x);
      }`,
  });
  const spray = new THREE.Points(geometry, material);
  spray.frustumCulled = false;
  scene.add(spray);
  return (frames, tick, height) => {
    material.uniforms.height.value = height * .5;
    for (let n = 0; n < count; n++) {
      const age = (tick * 1.4 + (n >> 1) + (n % 2)*.5) % (count/2) / (count/2);
      const k = tick - age * 9;
      const j = Math.max(0, Math.floor(k));
      const a = frames[j], b = frames[j+1] || a;
      const side = (n & 1) ? 1 : -1;
      const width = side * (.79 + age * (.52 + Math.sin(n * 19.4) * .7));
      const h = a.heading + (b.heading - a.heading) * (k-j);
      const dx = Math.cos(h), dz = Math.sin(h);
      const tail = 1.48 - age * a.speed * .14;
      centers.setXYZ(n,
        a.x + (b.x-a.x)*(k-j) - dx * tail - dz * width,
        .08 + age * (.44 + .26 * Math.cos(n*13.3)),
        a.y + (b.y-a.y)*(k-j) - dz * tail + dx * width);
      const strength = Math.min(1, Math.max(0, (a.speed-5)/17));
      specs.setXYZ(n, .13 + 1.66 * age, k < 0 ? 0 : strength * (1-age)**2 * .2,
        a.pedal < 0 ? Math.max(0, 1-3*age) : 0);
    }
    centers.needsUpdate = specs.needsUpdate = true;
  };
}
