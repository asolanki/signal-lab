const statusNames = ['running', 'finished', 'offroad', 'timeout', 'stalled'];
const roadProfiles = new Map([['classic', 0], ['sprint', 1]]);
const cars = new Map([['stock', 0], ['high-limit', 1], ['boost', 2],
  ['60kw', 60], ['120kw', 120], ['180kw', 180], ['240kw', 240]]);

export function mph(metersPerSecond) {
  return Math.round(metersPerSecond / 0.44704);
}

export async function createSim() {
  const response = await fetch(new URL('./rally.wasm', import.meta.url));
  if (!response.ok) throw new Error('Build rally.wasm with make web first.');
  const { instance } = await WebAssembly.instantiate(await response.arrayBuffer());
  const api = instance.exports;
  api._initialize();
  const view = (ptr, length) => new Float32Array(api.memory.buffer, ptr, length);
  const frame = view(api.frame_ptr(), 17);
  const sensors = view(api.obs_ptr(), 11);
  const road = view(api.road_ptr(), api.road_points() * 2);
  const rays = view(api.rays_ptr(), 14);
  const map = view(api.map_ptr(), 58);
  const length = api.stage_length();

  function state() {
    const [tick, status, x, y, heading, speed, lateral, yaw, wheel, steer, pedal,
      progress, mapTick, mapSpeed, symbol, sent, age] = frame;
    return { tick, status: statusNames[status], x, y, heading, speed, lateral, yaw, wheel,
      steer, pedal, progress, length, road, rays, map, mapTick, mapSpeed, symbol, sent, age };
  }
  function reset({ seed = 42, bits = 2, delay = 400, mirror = false, car = '180kw', roadProfile = 'classic', cutoff } = {}) {
    if (!api.reset(seed, bits, delay, mirror, cars.get(car) ?? -1, roadProfiles.get(roadProfile) ?? -1,
                   cutoff !== undefined, cutoff ?? 0)) {
      throw new RangeError('Invalid car, road profile or channel settings');
    }
    return state();
  }
  function step(steer, pedal = 0) {
    api.step(steer !== undefined, steer ?? 0, pedal);
    return state();
  }
  reset();
  return { state, reset, step, sensors };
}
