import * as THREE from 'three';

// Reflection in the simulator's y=0 road plane. Reflect camera space X as
// well as world Y to keep a right-handed view and normal face culling.
export function wetRoad(renderer, scene, camera, type) {
  const reflection = new THREE.WebGLRenderTarget(1, 1, {
    type, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter,
  });
  const mirror = new THREE.PerspectiveCamera();
  mirror.matrixAutoUpdate = false;
  const flipY = new THREE.Matrix4().makeScale(1, -1, 1);
  const flipX = new THREE.Matrix4().makeScale(-1, 1, 1);
  const position = new THREE.Vector3();
  let asphalt;
  function attach() {
    asphalt = scene.getObjectByName('wet-asphalt');
    const mat = asphalt.material;
    const decorate = mat.onBeforeCompile.bind(mat);
    mat.onBeforeCompile = (shader, context) => {
      decorate(shader, context);
      shader.uniforms.mirrorTex = { value: reflection.texture };
      shader.uniforms.carCenter = { value: position };
      shader.vertexShader = `varying vec4 clipPos; varying vec3 roadWorld;\n` + shader.vertexShader.replace(
        '#include <project_vertex>', `#include <project_vertex>
        clipPos = gl_Position; roadWorld = (modelMatrix * vec4(transformed, 1.)).xyz;`);
      shader.fragmentShader = `uniform sampler2D mirrorTex; uniform vec3 carCenter;
        varying vec4 clipPos; varying vec3 roadWorld;\n` + shader.fragmentShader.replace(
        '#include <opaque_fragment>', `
        vec2 uvR = vec2(-clipPos.x, clipPos.y) * .5 / clipPos.w + .5;
        vec2 ripple = (normal.xy - nonPerturbedNormal.xy) * vec2(.011, -.055);
        float ndv = clamp(dot(normal, normalize(vViewPosition)), 0., 1.);
        float puddle = mix(.5 * roadFilm, 1., roadPool);
        float facing = pow(1. - ndv, 4.);
        float wet = (.07 + .76 * facing) * (.20 + .80 * puddle);
        float edge = smoothstep(0.,.05,min(uvR.x,1.-uvR.x));
        vec3 reflected = textureLod(mirrorTex, uvR + ripple, .35 + (1.-puddle)*2.4).rgb;
        float contact = smoothstep(1., 3.2, length(carCenter.xz-roadWorld.xz));
        outgoingLight = mix(outgoingLight, reflected, wet * edge * mix(.42,1.,contact));
        #include <opaque_fragment>`);
    };
    mat.customProgramCacheKey = () => 'rally-reflection';
    mat.needsUpdate = true;
  }
  function render(car) {
    position.copy(car.position);
    mirror.matrix.multiplyMatrices(flipY, camera.matrixWorld).multiply(flipX);
    mirror.matrixWorldNeedsUpdate = true;
    mirror.projectionMatrix.copy(camera.projectionMatrix);
    mirror.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
    mirror.near = camera.near;
    mirror.far = camera.far;
    asphalt.visible = false;
    renderer.setRenderTarget(reflection);
    renderer.render(scene, mirror);
    asphalt.visible = true;
  }
  return { attach, render, resize: (w, h) => reflection.setSize(Math.ceil(w / 2), Math.ceil(h / 2)) };
}

const vertex = `varying vec2 vUv;
  void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }`;

// Downsample bright areas before tracing the light through the trees. Dark
// silhouettes suppress the shafts, even as the camera moves behind a trunk.
const scatter = `varying vec2 vUv;
  uniform sampler2D frame;
  uniform vec2 sun, px;
  uniform float intensity;
  void main() {
    vec3 color = .25 * (texture2D(frame,vUv+px).rgb + texture2D(frame,vUv-px).rgb
      + texture2D(frame,vUv+vec2(px.x,-px.y)).rgb + texture2D(frame,vUv+vec2(-px.x,px.y)).rgb);
    float rays = 0.;
    if (intensity > .001) {
      vec2 delta = (sun - vUv) * .047;
      float jitter = fract(52.982 * fract(dot(gl_FragCoord.xy,vec2(.06711,.00583))));
      vec2 q = vUv + delta*jitter;
      for (int i=0;i<20;i++) {
        rays += smoothstep(.45, 1.65, texture2D(frame,q).g);
        q += delta;
      }
      rays *= intensity * .05 * exp(-4.8*length(sun - vUv));
    }
    gl_FragColor = vec4(clamp(color-.65, 0., 5.), rays);
  }`;

const film = `varying vec2 vUv;
  uniform sampler2D frame, glare;
  uniform float motion, intensity, aspect;
  uniform vec2 px, sun;
  void main() {
    vec2 q = vUv - .5;
    float edge = dot(q,q);
    vec3 color = texture2D(frame,vUv).rgb;
    // Small radial shutter streaks at the frame periphery; keep the car crisp.
    float shutter = motion * smoothstep(.054,.44,edge);
    if (shutter > .001) {
      vec2 dv = (vUv-vec2(.5,.59)) * shutter * .009;
      color = (color * 2. + texture2D(frame,vUv+dv).rgb + texture2D(frame,vUv-dv).rgb
        + texture2D(frame,vUv+dv*2.).rgb + texture2D(frame,vUv-dv*2.).rgb) / 6.;
    }
    vec4 light = texture2D(glare,vUv)*.18;
    for (int i=0;i<12;i++) {
      float th = float(i)*2.39996;
      vec2 delta = vec2(cos(th),sin(th)) * px * (4.+1.6*float(i));
      light += texture2D(glare,vUv+delta)*.0683;
    }
    color += light.rgb*.15 + light.a*vec3(.88,.53,.23);
    vec2 diff=(vUv-sun)*vec2(aspect,1.);
    color += intensity*vec3(.40,.18,.054)*exp(-4.5*length(diff));
    color *= 1. - .84*edge;
    gl_FragColor = vec4(color, 1.);
    #include <tonemapping_fragment>
    gl_FragColor.rgb = gl_FragColor.rgb * vec3(1.,1.01,1.03) + vec3(.001,.005,.01);
    #include <colorspace_fragment>
  }`;

export function createLens(renderer, scene, camera, sunDirection) {
  const gl = renderer.getContext();
  const type = gl.getExtension('EXT_color_buffer_float') ? THREE.HalfFloatType : THREE.UnsignedByteType;
  const mirror = wetRoad(renderer, scene, camera, type);
  const main = new THREE.WebGLRenderTarget(1, 1, { type, samples: Math.min(4, renderer.capabilities.maxSamples) });
  const lights = new THREE.WebGLRenderTarget(1, 1, { type, depthBuffer: false });
  const coords = new THREE.Vector3();
  const uniforms = {
    frame: { value: main.texture }, glare: { value: lights.texture },
    motion: { value: 0 }, sun: { value: new THREE.Vector2() }, intensity: { value: 0 },
    px: { value: new THREE.Vector2() }, aspect: { value: 1 },
  };
  const pass = (fragmentShader, toneMapped) => new THREE.ShaderMaterial({
    uniforms, vertexShader: vertex, fragmentShader, toneMapped, depthTest: false, depthWrite: false,
  });
  const bloom = pass(scatter, false), grade = pass(film, true);
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), bloom);
  quad.frustumCulled = false;
  const flat = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  function resize(w, h) {
    main.setSize(w, h);
    lights.setSize(Math.ceil(w / 4), Math.ceil(h / 4));
    mirror.resize(w, h);
    uniforms.px.value.set(1 / w, 1 / h);
    uniforms.aspect.value = w / h;
  }
  function render(car, motion) {
    camera.updateMatrixWorld();
    coords.copy(sunDirection).transformDirection(camera.matrixWorldInverse);
    const inFront = coords.z < 0;
    coords.applyMatrix4(camera.projectionMatrix);
    uniforms.sun.value.set(.5 + .5 * coords.x, .5 + .5 * coords.y);
    uniforms.intensity.value = inFront ? 1 - THREE.MathUtils.smoothstep(Math.max(Math.abs(coords.x), Math.abs(coords.y)), .74, 1.18) : 0;
    uniforms.motion.value = motion;
    renderer.shadowMap.needsUpdate = true;
    mirror.render(car);
    renderer.setRenderTarget(main);
    renderer.render(scene, camera);
    renderer.setRenderTarget(lights);
    quad.material = bloom;
    renderer.render(quad, flat);
    renderer.setRenderTarget(null);
    quad.material = grade;
    renderer.render(quad, flat);
  }
  return { render, resize, attach: mirror.attach };
}
