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

## Time penalty — can we make it faster?

**Protocol:** From update 975, fine-tune 300 updates per `--time-penalty` (0.01/0.02/0.03) × seed (0/1/2). Select by capped time on 64 validation stages. `compare_drivers.py` scores 256 different development stages; 182 finished by all ten policies. Final test untouched.

**Result:** Mean finishes 91.4% / 93.9% / 81.8%; shared times 34.85 / 35.08 / 34.33 s. Extra training alone helped. Tripling the penalty traded reliability for speed; no group beat the original 34.13 s on shared roads. See `runs/time-penalty.csv`.

**Best:** `checkpoints/time-penalty/p0.02-s1.pt` (+275): 64/64 validation, 254/256 development. Both misses entered 20–21 m radius bends at 43–44 MPH (seeds 2147483800 and 2147483896). Browser reproduced the sweep and both misses.

## Solo reliability — 10,000 fresh roads, mean under 37 s

**Failed hypothesis:** From p0.02-s1, 1,000 more PPO updates (seeds 3–5, LR 0.00015 → 0.000015, 0% vs. 25% extra 20–21 m hairpin roads). None of 240 snapshots repeated 64/64. Best finalist missed 56/512 ordinary and 333/512 stress roads (`runs/solo-selection.json`).

**Calibration:** Searched gain and trim on training roads, not the benchmark. Folded `tanh(2.5 × (pedal_logit − 0.025))` into the earlier PPO driver's existing pedal row. Trim alone: reliable but slow. Gain alone: fast but missed turns. Both: 512/512 ordinary and 512/512 stress, 1.05 s faster than the parent on 494 shared ordinary finishes (`runs/solo-calibration.json`).

**Frozen result:** `checkpoints/solo.pt` finished **10,000/10,000** fresh development roads starting at seed 2148532224. Mean 35.12 s, p95 38.30 s (`runs/solo-benchmark.json`). Still 114 actor parameters, no memory, preview or radio. Not proof of universal safety.

## 2026-12-26 — Action distributions

**Protocol:** `action_study.py --train-seed N` for N = 6, 7, 8, then `action_study.py` to score. From scratch, 1,300 updates each, penalty 0.02. Select on 64 roads, fit gain/trim on 128 others (12 choices), report on 1,024 fresh roads. Failures cost 60 s.

**Result:** Current / squashed / annealed PPO averaged 37.49 / 41.96 / 39.38 s raw and 35.31 / 36.60 / 36.83 s fitted. Calibration improved capped time for all nine. The old fixed setting did not transfer reliably (`runs/action-study.csv`).

**Noise intervention:** 512 more roads from report start + 2,048, same draws per seed, replace either or both action samples by their means before the final transform. Finish rates: neither axis noisy 81.3%, steering only 89.1%, pedal only 89.7%, both 94.5%. Both cost 2.75 s vs. neither on common finishes, averaged per driver (`runs/action-noise.csv`).

**Next:** Keep the original PPO distribution. Compare 20 m local vs. 140 m preview with equal calibration budgets. Keep final test roads separate.

## Speed vs. completion · 8 vs. 8+8 vs. 16

**Question:** Spend eight extra hidden units on the driver or on 140 m preview? The sender radios 1 bit/s, delayed 400 ms. Split vs. wide matches hidden units, not parameters (628 vs. 226) or weight multiplies/s (2,888 vs. 4,160).

**Protocol:** `frontier.py fit N` for N = 9, 10, 11, then `frontier.py publish`. 18 fits × 1,300 PPO updates; finish/miss +10/−5 or +25/−15. Extended pedal trims for every run after seeing a validation boundary. Select on 2,048 roads, freeze 40 settings, report on 4,096 other roads (`web/frontier.html`). Final test untouched.

**Result:** Pick fastest at ≥99.9% validation per architecture and seed across rewards, otherwise safest. Mean finish over three seeds: 8 solo 34.99 s (0 misses), 8+8 42.64 s (1 miss), 16 solo 33.53 s (0 misses). Each solo architecture beat all 13 split settings on speed at equal or better completion.

**Radio:** Shuffle simultaneous packets on the strict setting of each radio run. Mean cost with failures scored at 60 s: +2.73 s (base) vs. +0.11 s (strong). Strong seed 10 sent 168,614 zeros and no ones. Useful to a trained pair ≠ better than training without it.

**Next:** Give a local driver a scripted upcoming-turn warning on the same clock. Can preview help at all before we ask PPO to invent the code?

## Train the driver first

**Protocol:** `handoff.py fit N` (12–14), then `handoff.py publish`. Same `solo.pt`, zero radio weights, matched exploration and first rollouts. Solo / learned bit / random bit × 500 more PPO updates. Same 1 Hz, 400 ms delay. Choose on 2,048 roads; report on 4,096 fresh roads. See `web/frontier.html?study=handoff`.

**Strict picks:** Before parent fallback, means on finishes were 31.97 / 30.81 / 32.68 s; 73 / 35 / 14 misses across 12,288 attempts each. At ≥99.9% validation, keep the parent in 3 / 1 / 0 runs. Only one of the two accepted radio policies cleared 99.9% on fresh roads (31.57 s, one miss). Calibration mattered: without a new pedal fit, radio averaged 33.38 s and missed 89.

**Interventions:** Shuffling the three strict radio picks raised misses from 35 to 1,748. `radio_probe.py > runs/handoff-radio.csv`: on 512 more roads, forcing the rarer bit lowered pedal demand on all 935,272 post-delivery states. Seeds 12/13 used 0 for both turn directions. Seed 14 used 1 on 1,718/2,033 tight left previews and 0/2,033 matched right previews (mirror the entire map, same speed). A brake cue can also carry direction.

## How small can the solo driver be?

**Protocol:** `width_study.py fit N` (9–11), then `width_study.py publish`. 15 new fits × 1,300 PPO updates. Same base reward, calibration and 4,096 report roads as the 8/16 sweep. Per seed: ≥99.9% completion and ≤36.744 s (105% of the eight-unit mean). `runs/width-study.csv`.

**Result (stock car):** All 21 policies cleared the completion floor. Width 0 averaged 36.29 s, faster than widths 2/3/4/6 but slower than 8/16. It met both targets in 2/3 seeds; two through four units: 0/3 each; six: 1/3. Eight was the smallest tested width to pass 3/3. This measures learnability under a fixed budget, not a minimum required capacity. The direct actor deploys 24 coefficients, not the training-only 64 × 64 critic or exploration scales. Two post-hoc calibration values (gain and trim) fold into the pedal row.

**Decision:** Use 11 → 2 for simplicity. Fastest qualifying direct driver on validation: seed 9, update 1,275, pedal gain 2.5 and trim −0.05. Report: 4,094/4,096, 35.05 s. The replay and `make trace` use this policy. With no hidden layer, a received symbol can shift the steering and pedal biases before tanh, but cannot change the sensor weights.

## One waypoint, one bit

**Protocol:** `waypoint_study.py fit N` (15–17), then `waypoint_study.py publish`. Same direct parent, 500 more PPO updates each. Solo, random signed bit, or one car-relative XY point at 20–140 m in 20 m steps, divided by lookahead. No speed. 2 → 1 Bernoulli sender, 12 → 2 driver, 29 deployed parameters. 1 Hz, 400 ms delay, ±1 (0 before delivery). Pick by ≥99.9% completion then pace on 2,048 roads; report on 4,096 fresh roads. `runs/waypoint-study.json`.

**Result:** 140 m won validation. Mean finish time / misses across 12,288 attempts: 140 m 32.96 s / 7 (all seed 15), 60 m 33.09 s / 0, solo 33.13 s / 0, random 33.24 s / 1. Only 2/3 selected 140 m pairs cleared the floor on fresh roads.

**Radio:** 10/21 greedy senders were constant, including all three at 20 m. Shuffling simultaneous 140 m packets cost +0.043 / −0.041 / +0.121 s per stage (failures count as 60 s). Seed 17's rare bit reduced pre-tanh pedal by 0.157; seeds 15/16 increased it. No consistent advantage from communication. Next question: does sampling a near-fair coin in training teach the hard switch used at evaluation?

## Does more engine power make preview valuable?

`train.py --car stock` reproduces the original 89.5 MPH limiter. `high-limit` raises only the limiter to 224 MPH. `boost` keeps that limit and raises full throttle from 6 to 9 m/s². Same 8 m/s² brakes, 9.5 m/s² grip budget, sensor units and road distribution. Old checkpoints and historical sweeps stay stock. `make export-driver CAR=high-limit` changes the replay car without retraining.

**Frozen direct driver:** First 256 validation roads. Stock and high-limit were tick-identical: 256 finishes, 35.214 s mean, peak forward speed 45.14 MPH at control ticks. Boost: 253 finishes, 34.061 s mean on finishes, peak 45.42 MPH. The limiter never bound; this is a transfer check, not a comparison after retraining.

## Power-limited car and a scripted warning

**Model:** `--car 180kw` is the default. [Rally2-inspired](https://www.skoda-motorsport.com/en/skoda-fabia-rs-rally2/powertrain/), not a vehicle replica. At 1,400 kg, full throttle gives min(9, wheel watts / mass / speed) m/s² up to 124 MPH. Braking 10 m/s², shared grip 10.5 m/s². No gearing or drag.

**Protocol:** `power_study.py fit N` (18–20 in parallel), then `power_study.py publish`. Solo vs. `brake-signed` (script reads 140 m and speed, sends 1 bit/s with 400 ms delay). Same direct parent, 500 PPO updates, matched pedal tuning. Fastest at ≥99.9% on 2,048 validation roads, then 4,096 fresh roads per policy. Replay: 180 kW solo, seed 18. `runs/power-study.json`.

**Result:** The warning saved 1.08 / 0.98 / 0.53 / 0.61 s on finishes at 60 / 120 / 180 / 240 kW. Faster in 12/12 pairs, but no increasing benefit with power. Solo missed 0/49,152, warning 18 (180 kW seed 20 missed the floor), shuffled warning 7,398. Evidence for using a scripted signal, not inventing one.

## Can a single learned threshold call the corner?

**Setup:** `compact_study.py fit`, `sharpen`, `publish` → `runs/compact-study.json`. Same 180 kW solos, seeds 18–20, parent, 500 updates and selection rule. One bit/s, 400 ms delay, no hidden units. A: 140 m XY. B: A + speed. C: B + 60 m XY. 29/30/32 deployed parameters. First nine senders averaged only 0.3–2.0 percentage points from 50:50 sampling on 512 probe roads. Repeated at temperature 0.01 instead of 1 before opening the fresh-road scores.

**Result:** Mean finish seconds (misses/12,288): solo 31.47 (0); A/B/C 31.56/31.44/31.67 (0 each); sharper 31.43/31.61/31.49 (5/6/5). No consistent win. Seven of 18 sent a constant bit. For sharper C, swapping road geometry changed 5,339/49,149 probe messages vs. 163 for swapping speed. This measures sensitivity, not time saved.

**Readable exception:** Sharper A, seed 19: bit 0 iff forward < 25.25 m + 0.148 × right (rounded; car-relative point 140 m along the road). Holding local sensors fixed, 0 lowered the pedal on all 313,428 post-startup probe ticks. 30.94 s vs. 31.57 solo, but 5 misses on 4,096 roads (limit 4); shuffling caused 171 misses. The other two sharper A seeds sent constants. Sharper C seed 19 met the floor: 31.00 s, 2 misses, 58 shuffled.

## Eight independent numbers

**Frozen 180 kW demo:** `make native`, then `OMP_NUM_THREADS=1 uv run driver_study.py lesions`. 37 interventions including the intact driver, 4,096 identical development roads. Removing the four smallest coefficients: 0 misses; six: 1,328. Zeroing speed → pedal: 4,096 misses; removing brakes: 1,753. Zeroing a sensor weight changes the operating point too; it does not prove what the sensor encodes. `runs/lesions.json`.

**Compression:** `driver_study.py compress`. Three continuations (21–23) of the same replay checkpoint per arm, 250 PPO updates, matched calibration and selection. Tie left/right ray weights with opposite signs for steering and equal signs for pedal. Prune once by magnitude, reserving pedal bias. Project gradients to keep ties and zeros. Count free coefficients, not matrix slots or the fixed sensor wiring. `runs/compression.json` stores the independent numbers.

**Result:** Mirror-12 lost 1,197/4,096 without retraining. After training, all 15 policies finished every stage on 4,096 new roads. Dense 24 / magnitude 12 / mirror 12 / 10 / 8 averaged 31.63 / 32.44 / 31.20 / 31.30 / 31.38 s. All met ≥99.9% completion and ≤105% of matched dense time in every seed. Eight uses two ray differences to steer; pedal uses three ray sums, forward range, speed and bias. Smallest tested, not a lower bound.

**Pedal:** `driver_probe.py` after compression and the stock width sweep. On 512 new roads the demo missed 0 normally, 175 forcing every positive pedal to full gas, 439 additionally forcing every negative pedal to full brake. Frozen interventions, not retrained discrete policies. `runs/pedals.json`.

## Could two neurons represent the direct policy?

**Yes.** `OMP_NUM_THREADS=1 uv run driver_probe.py` embeds the three stock direct policies, replacing tanh(z) by tanh(100 × tanh(0.01 × z)). No PPO. Zero outcome changes on 12,288 paired runs; mean finish times differed by <0.00002 s per seed. Large, deliberately constructed output weights; not evidence that training finds them. `runs/width-embedding.json`.

**Skip connection:** `OMP_NUM_THREADS=1 uv run driver_study.py residual`. Same stock-car width protocol, seeds 9–11, 1,300 updates, identical initial behavior, plus 22 zero-initialized direct weights. Widths 2/3/4/6 went from 45.37/42.29/40.62/39.06 s to 36.20/36.80/37.30/34.66 s. Faster in 11/12 comparisons, 2 vs. 7 misses. Supports an optimization explanation, not a parameter-matched test. `runs/residual.json`.

## Permission to accelerate

`straight_probe.py` after `compact_study.py publish`. Training straights: 65–100 m at the start, 55–174 m between bends. Diagnostic only: one straight 600 m stage and 42 variants with one 20 m radius hairpin (left/right, 120–220 m entry every 5 m). Sample speed 25 m before entry, outside the 20 m sensors, vs. the same distance on the straight. `runs/straight.json`.

**Sharper C, seed 19:** 28.70 s straight vs. 29.50 solo. Both finished 42/42 hairpins; the pair braked before the 25 m gate on all 42 and was already 2.44 MPH slower vs. its own straight. Force the higher-pedal bit: 28.70 s, 27/42. Force the other: 33.20 s, 42/42. Bits also affect steering. Only 1/18 learned teams slowed >0.1 MPH early on every variant; selected example, not a general advantage.

**Original opening lengths:** `OMP_NUM_THREADS=1 uv run straight_probe.py --training-starts` (65–100 m × both directions, still synthetic single bends). Same pair slowed early on 72/72, actively braked on 20/72. Normal vs. forced higher pedal: 32.10 vs. 32.19 s, both finished all 72. The long-approach failure gap does not carry over to short starts. `runs/straight-starts.json`. Final test still sealed.

**Next experiment:** Can preview let a driver accelerate on clear roads without sacrificing hidden-corner finishes? Train on a mix of longer approaches, short approaches and occasional straight-only stages. Keep the same car, 20 m sensors, rewards, 600 m distance and radio timing. Compare solo vs. one bit by road type, not just aggregate time. Keep the original generator for replication and transfer tests.

## Sprint: more time to accelerate

**Environment:** `train.py --road-profile sprint` (Ocean: `road_profile = 1`). 10% entirely straight; otherwise 65–320 m opening, 55–320 m between bends, original corner generator. `classic` remains the default for new training and old checkpoints. No road label reaches either policy.

**Protocol:** `make native`; with `OMP_NUM_THREADS=1`, run `uv run sprint_study.py fit`, `uv run sprint_study.py publish`, then `uv run straight_probe.py --sprint`. Same 180 kW solo vs. sharper C, seeds 18–20, direct parent, 500 updates, selection at ≥99.9% on 2,048 validation draws. 4,096 fresh development draws include 418 copies of **one** straight, not 418 distinct track designs. `runs/sprint.json`.

**Result:** Solo vs. radio: 31.24 vs. 30.92 s on finishes; 0 vs. 1 misses in 12,288 attempts. Radio was faster in 2/3 pairs. Straight: 29.75 vs. 29.40 s. All three senders used both bits; shuffled misses rose to 69. On the same 42 controlled hairpins, all six policies finished every time. Radio was >0.1 MPH slower at the 25 m gate than on its own clear straight in 125/126 cases, solo 0/126. Anticipation, not necessarily braking: one team slowed early without ever demanding >5% brake before the gate. `runs/sprint-straight.json`. Final test remains sealed.
