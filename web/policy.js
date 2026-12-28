// The C simulator supplies the same 11 normalized sensors as training. Evaluate
// the policy at 20 Hz; replay speed and camera never affect decisions.
const layer = ({ w, b }, x, y) => {
  for (let i = 0; i < b.length; i++) {
    const row = w[i];
    let dot = 0;
    for (let j = 0; j < x.length; j++) dot += row[j] * x[j];
    y[i] = Math.tanh(dot + b[i]);
  }
};

export function driveStage(sim, model, seed, brakes = true) {
  const hidden = model.layers.length === 2 ? model.layers[0] : null;
  const output = model.layers.at(-1);
  const action = new Float32Array(2);
  const frames = [];
  let s = sim.reset({ seed, bits: 0, delay: 0, car: model.car, roadProfile: model.roadProfile });
  // Precompute in this browser, not in the model export. Keeping each decision
  // and its inputs together lets a paused replay scrub in either direction.
  while (s.status === 'running') {
    const features = hidden ? new Float32Array(hidden.b.length) : sim.sensors.slice();
    if (hidden) layer(hidden, sim.sensors, features);
    layer(output, features, action);
    if (!brakes) action[1] = Math.max(0, action[1]);
    frames.push({ ...s, rays: s.rays.slice(), features, steer: action[0], pedal: action[1] });
    s = sim.step(action[0], action[1]);
  }
  frames.push({ ...s, rays: s.rays.slice(), features: frames.at(-1).features });
  return frames;
}
