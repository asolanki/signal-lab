// The C simulator supplies the same 11 normalized sensors as training. Evaluate
// the two linear layers at 20 Hz; replay speed and camera never affect decisions.
const layer = ({ w, b }, x, y) => {
  for (let i = 0; i < b.length; i++) {
    const row = w[i];
    let dot = 0;
    for (let j = 0; j < x.length; j++) dot += row[j] * x[j];
    y[i] = Math.tanh(dot + b[i]);
  }
};

export function driveStage(sim, model, seed, brakes = true) {
  const [hidden, output] = model.layers;
  const action = new Float32Array(2);
  const frames = [];
  let s = sim.reset({ seed, bits: 0, delay: 0 });
  // Precompute in this browser, not in the model export. Keeping each decision
  // and its inputs together lets a paused replay scrub in either direction.
  while (s.status === 'running') {
    const activations = new Float32Array(8);
    layer(hidden, sim.sensors, activations);
    layer(output, activations, action);
    if (!brakes) action[1] = Math.max(0, action[1]);
    frames.push({ ...s, rays: s.rays.slice(), activations, steer: action[0], pedal: action[1] });
    s = sim.step(action[0], action[1]);
  }
  frames.push({ ...s, rays: s.rays.slice(), activations: frames.at(-1).activations });
  return frames;
}
