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
  const radio = model.cutoff !== undefined;
  let s = sim.reset({ seed, bits: radio ? 1 : 0, delay: radio ? 400 : 0, cutoff: model.cutoff,
                      car: model.car, roadProfile: model.roadProfile });
  // Precompute in this browser, not in the model export. Keeping each decision
  // and its inputs together lets a paused replay scrub in either direction.
  while (s.status === 'running') {
    const features = new Float32Array(output.w[0].length);
    if (hidden) layer(hidden, sim.sensors, features);
    else {
      features.set(sim.sensors);
      if (radio && s.symbol >= 0) features[11+s.symbol] = 1;
    }
    layer(output, features, action);
    if (!brakes) action[1] = Math.max(0, action[1]);
    frames.push({ ...s, rays: s.rays.slice(), features, steer: action[0], pedal: action[1],
                  forward: s.map[57], right: s.map[56] });
    s = sim.step(action[0], action[1]);
  }
  frames.push({ ...s, rays: s.rays.slice(), features: frames.at(-1).features,
                forward: s.map[57], right: s.map[56] });
  return frames;
}
