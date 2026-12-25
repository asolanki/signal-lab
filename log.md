# 16 Neurons, One Bit, and a Rally Car

## 2026-12-23 — Experiment design

**Question:** What do two tiny networks learn to say, and how do we know the driver listens?

**Proposed:** Two 8-unit MLPs, shared reward. System 1 drives at 20 Hz with 20 m visibility. System 2 sees 140 m and sends one learned bit per second, delayed 400 ms.

- Track signalling and listening across checkpoints. Swap messages between gentle bends and hairpins to test braking; mirror turns to test direction.
- Swap partners across seeds. Does flipping the bit restore cooperation?
- Compare 1 bit/s, 1 bit/s plus the previous bit, and 2 bits/s. Memory can only replace bandwidth if bandwidth helps.

**Built:** C simulator, scripted browser demo, Ocean adapter and PPO scaffold. Sender still at 2.5 Hz. No trained results.

**Experiment 0 (planned):** Same 8-unit driver, 140 m preview masked vs. visible. No messages. Compare completion rate and mean stage time (failures count as 60 s) on paired unseen roads. Training reward is separate from evaluation.

**Driving decision:** No centerline penalty. Use the full road width; let stage time and off-road failures determine the racing line.

**System 1:** Replaced the GRU with a memoryless 11 → 8 → 2 tanh driver (114 local driving parameters). Full preview adds 58 coordinates to the same hidden layer. `make trace` shows one untrained decision.

## 2026-12-24 — PPO

**Decision:** C simulator + PyTorch PPO for continuous control and separate driver/sender clocks. Ocean adapter stays optional. Driver: 8-unit actor, separate 64 × 64 critic, same observations.

**Pretrain:** Validate every 25 updates on 64 fixed roads. Save the lowest mean time (failures = 60 s). Stop after five checks without a cumulative 0.25 s gain while finishing ≥50%. Budget exhaustion is not convergence.

**Run 1 (solo, seed 0):** Hit 1,000 updates (8.192M ticks), no plateau. Best update 975 (`checkpoints/driver.pt`): 47/64 validation finishes, 34.26 s mean on finishes, 41.10 s capped. Final update: 21/64. Log: `runs/solo-s0.log`.

**Braking intervention:** Replacing negative pedal commands with coasting lost 13 finishes and gained none on the same roads. All 17 original off-road failures ended with ≥1 s of consecutive brake commands. Timing vs. grip vs. steering unresolved.

**3D replay:** `make rally` → `/rally.html`. The exported actor drives the WebAssembly simulator; wet pavement, weather and scenery are visual only. Toggle telemetry to inspect the neurons or cut the brakes. The selector lists native reference times.

**Next:** Stabilize solo PPO before attributing gains to communication. Then compare equal-budget branches from one checkpoint (no radio, random bits, learned sender). Keep final test roads separate.
