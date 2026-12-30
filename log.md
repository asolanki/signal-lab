# 16 Neurons, One Bit, and a Rally Car

## 2026-12-23 — Experiment design

**Question:** What do two tiny networks learn to say, and how do we know the driver listens?

**Proposed:** Two 8-unit MLPs, shared reward. System 1 drives at 20 Hz with 20 m visibility. System 2 sees 140 m and sends one learned bit per second, delayed 400 ms.

- Track signalling and listening across checkpoints. Swap messages between gentle bends and hairpins to test braking; mirror turns to test direction.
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

## Challenge PPO: can direct search learn to race?

**Protocol:** From scratch, same mirror8 wiring, plus one pedal coefficient and a 3-number 140 m sender for teams. Sprint, 180 kW, 1 Hz, 400 ms. Seeds 18–20, 10,649,600 training ticks each, no pedal calibration. CMA-ES ranks 10 controllers on 64 fresh shared roads per generation; discard incomplete generations. PPO uses 0.02/tick and a 64×64 critic. Screen 13 snapshots on 256 draws, validate three on 2,048, report the fastest ≥99.9% or safest fallback on 4,096 other draws. No final test.

**Primary:** Standard PPO solo / team / solo with noise scaled down to 10% finished 72.23 / 75.23 / 88.44%. No PPO pick cleared the validation floor. All six capped-time CMA-ES runs finished only the 394 straight draws (14.35 s, 124 MPH), none of 3,702 with turns. CMA-ES on undiscounted shaped return instead: two perfect solo runs and one straight-only. Not an isolated optimizer effect: stochasticity, discounting and fitness differ.

**Follow-up:** Keep racing the same stages but omit straight-only outcomes from CMA-ES ranking, including the reward tie-break. Solo completion rose to 96.96%; fastest clean run 30.62 s. Two perfect teams sent constant bits; the third still failed every turn. Joint shaped-return CMA-ES finished 92.11%; shuffling did not hurt aggregate completion.

**Causal check:** Shuffling PPO messages reduced finishes from 9,244 to 7,554 / 12,288. Yet on 42 matched hairpins × 3 seeds, showing the straight-road bit only until 25 m before entry improved finishes from 119 to 125 / 126 and capped time from 39.18 to 37.02 s. Using messages does not establish the value of early warnings.

**Reproduce:** `make native`; `export OMP_NUM_THREADS=1`; `uv run --group search optimizer_study.py fit`; `uv run optimizer_study.py publish`. Repeat both with `--controls` for the follow-up. `runs/optimizer{,-controls}.json` include all 27 selected weight vectors and interventions.

## CMA-ES curriculum: qualify, then race

**Protocol:** Nine scratch mirror8 parents (24–32). First 10.65M ticks: rank by finishes on roads with bends, break ties by return. Two 21.30M-tick forks per parent: solo vs. 140 m one-bit team, zero initial pedal gain. Rank finishes first, then time. Each generation: 48 ordinary + 16 tight turns after ≥175 m, same draws for both forks. Parent eligible at selection. No pedal calibration.

**Result:** 8/9 parents cleared 99.9% validation; seed 30 and both its forks finished only straights. Across all nine seeds, solo beat radio 31.78 vs. 32.34 s capped (6 wins, 2 losses, 1 tie). Among the eight qualified families, both branches finished 32,768/32,768; solo 28.85 vs. radio 29.48 s. Fastest solo (28): 27.81 s, 52.83 MPH on a straight.

**Intervention:** Seven radios were constant, including both wins. Seed 27 kept the parent and ignored its bit. Seed 28 slowed early on 17/42 hairpins. Shuffling caused 15 misses, yet holding the higher-pedal symbol improved 28.36 → 27.81 s with no misses. A shuffle cost alone doesn't prove the advice adds value.

**Reproduce:** `make native`; `export OMP_NUM_THREADS=1`; `uv run --group search curriculum.py fit --workers 9`; `uv run curriculum.py publish --workers 9`. Frozen weights and development scores in `runs/curriculum.json`. Final test sealed.

## How much is a bit of foresight worth?

**53 MPH explained:** On a centered straight, solo #28's pedal is tanh(3.37537 − 0.063893 × MPH). It coasts at 52.83 MPH. Full throttle instead: 14.35 s vs. 26 s. A hairpin at 220 m first changed the 20 m rays at 19 m to go.

**Design:** Freeze all eight validation-qualified solo drivers. Give each the same six extra coefficients: two pedal offsets and a speed-dependent braking distance with a radius adjustment. Curvature from 29 points over 140 m, braking formula and two-mode interface are designed, not discovered. CMA-ES fits values, 21.30M ticks each. Compare masked geometry, live map at 20 Hz, delayed map at 1 Hz / 400 ms and one bit at that same cadence. Then try governor swaps and pedal/buffer calibration within each mode on separate roads. Five teams adopted versions of #25's sender, so they are not independent protocol discoveries.

**Development:** Capped seconds before → after transfer (misses after / 32,768): masked 28.80 → 28.80 (3), live 23.39 → 23.35 (22), delayed 26.89 → 25.09 (2), bit 26.71 → 25.27 (14). Bit beat masked on 7/8 drivers. Mean straight peak 53.1 → 84.0 MPH. Bit recovered 65% of live-map gain, 95% of delayed gain by aggregate times. Delayed beat bit on 7/8; omit #29 as sensitivity only and the latter ratio drops to 81%. Not a compression bound.

**Interventions:** Fixed 0: 30.50 s, no misses; fixed 1: 25,956 misses; shuffled: 25,128 misses. Bit #25 at 82.4 MPH, 72 m before a blind bend: 99% braking vs. 47% throttle on the matched straight. Risk: on the 42 controlled hairpins × 8, masked finished 336, live 274, delayed 320, bit 322. No final test.

**Reproduce:** After `make native`, run `OMP_NUM_THREADS=1 uv run --group search governor.py STAGE` for `preview`, `radio`, `transfer`, `publish` in order. `runs/governor.json` stores both passes, selections and interventions.

## Can the bit work without a braking model?

**Design:** Same eight frozen solo drivers, clock, 400 ms delay, training streams and 21.30M ticks each. Replace the braking model with an affine threshold on car-relative XY at 140 m and speed, or all 59 readings. Also test each with a mirrored copy sharing weights (take the larger logit). Fit both pedal offsets. No teacher or curvature input. Unlabeled training frames set the scale of bias mutations and count against the budget.

**Search:** Ordinary CMA-ES topped out at 28.17 s across drivers after calibration. Follow-up on validation: start with 2,048 random classifiers, one near-local pedal setting and one boost, alternating bit assignments. Rank on 4/16/64 training roads, retain 1/8 each round, refine with CMA-ES. Not unconstrained communication: the bit can only change the pedal.

**Result:** On the same new 4,096 development draws × 8, local / mirrored point tournament / physics bit: 28.77 / 26.22 / 25.17 s capped, 2 / 31 / 13 misses. Mean straight peak 53.1 / 76.7 / 84.0 MPH. Raw recovers 71% of the time gain; 330/336 controlled hairpins vs. 322 for the physics bit. Raw before swaps: 28.29 s. Seven cars used the same sender from #28 with recalibrated pedals. Shuffling raised raw misses to 21,665.

**Decoded #28:** Boost if forward metres > 135.02 + 1.260 × absolute lateral metres + 0.0594 × MPH. On the 220 m approach at 4.4 s, 73.75 MPH, identical local sensors: 48% throttle on the straight vs. 88% braking 110 m before either hidden hairpin. The sender threshold was learned; reflection symmetry was supplied.

**Reproduce:** `make native`; `export OMP_NUM_THREADS=1`; `uv run --group search raw_sender.py STAGE` for `fit`, `transfer`, `publish`, then repeat with `--race`. `runs/raw-sender.json` and `runs/raw-race.json`. Final test sealed.

## Does the co-driver need speed, or just more training?

**Design:** Eight frozen drivers still see speed. Each gets independent mirrored XY and XY+speed searches, paired by driver and RNG stream. No sender transfer or pedal retuning. 1× = 21,299,200 training ticks including initialization. First block shared between one uninterrupted 4× run and best of four 1× starts. Select on 2,048 validation roads at ≥99.9% completion. Lock before scoring the same 4,096 fresh development draws per driver. Solo: 28.88 s, zero failures.

| Sender | Search | Capped s | Misses / 32,768 | Useful / 8 |
|---|---|---:|---:|---:|
| XY | 1× | 26.98 | 6 | 5 |
| XY | 4× | 26.91 | 9 | 5 |
| XY | Four starts | 26.10 | 7 | 7 |
| XY + speed | 1× | 27.78 | 5 | 3 |
| XY + speed | 4× | 26.34 | 30 | 2 |
| XY + speed | Four starts | 26.19 | 15 | 7 |

**Interpretation:** Useful = ≥99.9% finishes per driver, ≥1 s faster than its solo, beats both constant packets. Continuing XY never rescued the three inactive senders; restarts rescued two. Continuing XY+speed increased active protocols from 3 to 7 but four missed the reliability cutoff and one saved under a second. The 0.10 s gap between restart strategies is small (XY won 5/8). Shuffling XY restart packets raised misses from 7 to 22,239.

**Validation winner, XY #28:** Boost if forward > 139.434 + 0.0203 × |right| metres. 24.59 s, 4,094/4,096 finishes. Straight peak 52.8 → 93.0 MPH, all 42 controlled hairpins finished. At 4.4 s, 77.4 MPH and 108 m before either hidden turn, identical local sensors: 76% throttle on straight vs. 94% braking on turns.

**Reproduce:** `make native`; `OMP_NUM_THREADS=1 uv run --group search speed_study.py STAGE` for `fit`, then `publish`. `runs/speed-study.json` includes all block picks, controls and probes. Final test sealed.

## Can a single map number replace XY?

**Ablation:** Same four starts, frozen drivers and selection rules. Compare with deleting only X from the previous restart winners, without recalibration. New 4,096 development roads × 8; 60 s per failure. Solo 28.91 s, zero misses.

| Co-driver | Capped s | Misses / 32,768 | Useful / 8 | Blind turns / 336 |
|---|---:|---:|---:|---:|
| XY | 26.15 | 6 | 7 | 330 |
| Delete X | 26.06 | 197 | 3 | 274 |
| Retrain Y cutoff | 26.07 | 17 | 5 | 298 |

**Takeaway:** Y recovered pace but not reliability. Shuffling raised Y misses to 21,833. Y is a map feature, not raw range: project the point 140 m along the route onto the car's heading. This assumes perfect localization. Validation winner #25 learned Y ≥ 138.888 m. It finished 4,089/4,096 development stages but only 30/42 diagnostic turns. Rotating only the navigator's heading ±8° dropped straight peak 88.9 → 47.9 MPH (±5° didn't); this is a sensitivity check, not a model of real sensor error.

**Reproduce:** After the speed study repeat `fit` and `publish` with `--forward-only`. `uv run export_driver.py --forward-only runs/forward-study.json web/alpine/forward.json`; `make rally`, open `/rally.html?driver=y`. Final test sealed.

## Is the sender reading the road or the car's heading?

**Control:** Same waypoint 140 m along the mapped route. Replace forward projection Y with straight-line distance D = hypot(X,Y), first without changing the cutoff or pedal responses, then retrain with four matched starts. Disjoint development block, 8 × 4,096. Solo: 28.86 s, one miss.

| Sender | Capped s | Misses | Blind turns / 336 |
|---|---:|---:|---:|
| XY | 26.06 | 6 | 330 |
| Y | 25.97 | 11 | 298 |
| D with Y weights | 25.91 | 188 | 254 |
| D retrained | 26.03 | 17 | 316 |

**Heading:** Under a 5° bias on only the navigator's heading, average straight peak fell 77.5 → 53.9 MPH for XY and 78.2 → 72.0 for Y. D held 77.6 at 0/3/5/8°. It still assumes perfect map matching. Six D teams met the usefulness rule. Validation-fastest D accounted for all 20 blind-turn misses.

**One packet:** All 44 turns lost by swapping D into frozen Y teams first disagreed late in the 60 m bend (24) or after it (20), never on approach. In each, Y withheld boost while D requested it. Restoring just that packet rescued 36/44. Reversing that one packet in Y caused 34/44 misses, with 26 flipping both ways. Later messages remained live. These are paired diagnostics with mirrored turns, not 44 independent trials.

**Reproduce:** `make native`; repeat speed-study `fit`, `publish` with `--distance-only`, then `OMP_NUM_THREADS=1 uv run packet_probe.py`. `runs/distance-study.json`, `runs/packet-probe.json`. Final test sealed.

## Championship: does foresight buy speed at comparable reliability?

**One objective:** Finish time or a fixed DNF time, lower is better throughout. Eight qualified CMA-ES drivers per arm. Same initial behaviour, all eight local weights tunable on both sides. Radio also tunes two zero-initialized pedal offsets; the previously learned XY #28 sender stays fixed. This measures using a learned bit, not discovering it. No PPO, floor, shaped-return tie-break or post-hoc calibration in this sweep.

**Budget:** 32 generations × 10 candidates × 64 shared ordinary training draws per arm/seed/cost. Screen 16 snapshots on 256 draws per run. Validate each cost on the same five choices (four screening winners and original driver) over 8,192 draws. Lock before reporting on 16,384 fresh development draws shared across all drivers: 131,072 attempts per arm/cost, not independent courses.

| DNF seconds | Solo / radio finish s | Solo / radio misses | Solo / radio score s |
|---:|---:|---:|---:|
| 60 | 28.68 / 25.15 | 38 / 455 | 28.69 / 25.27 |
| 600 | 28.70 / 25.42 | 5 / 60 | 28.73 / 25.68 |
| 6,000 | 28.75 / 26.81 | 5 / 4 | 28.97 / 26.99 |
| 60,000 | 28.75 / 26.90 | 5 / 0 | 31.03 / 26.90 |

**Strictest:** Radio saved 1.85 s on joint finishes. Five pairs improved and used both pedal settings; three retained their unmodified parent. Both arms finished 336/336 controlled hairpins. In the five active teams the live bit finished 210/210, forcing 0 finished 0/210 and forcing 1 finished 210/210 more slowly. Zero observed failures is not proof of safety. Only 64 roads per generation means large penalties often induce identical rankings; the sweep is an empirical frontier, not an optimum.

**Reproduce:** `make native`; `OMP_NUM_THREADS=1 uv run --group search championship.py STAGE` for `fit`, `publish`, `probe`. `runs/championship.json`, `runs/championship-probe.json`. Final test sealed.

## Ten numbers — final, no reselection

- Froze #28 + seven replications. Solo vs gain/trim vs chord cutoff + boost vs cutoff + two offsets. One bit/s, 400 ms delay. 96 CMA-ES runs × 20,480 training races. DNF = 6,000 s; unchanged driver eligible. Selection: 256 screen → 8,192 validation.
- #28: all 12 screened winners had zero misses on 256. Two-number versions failed 102–161/8,192; even three failed 58–102. All add-ons reverted to identity. **Final opened once**: 27.83 s, 0/32,768 misses. Not four independent wins.
- #24 two: 3.21 s faster on common finishes but 36 extra DNFs; score 28.42 → 31.77 s. #31 three: 27.97 → 24.61 s on finishes, 3 DNFs, score 25.16 s. Only substantial radio win; no universal effect.
- Development: shuffling #24’s bits turned 1 miss into 1,689/2,048. #31 three: 0 → 15 with 1.5 m median position error. Added controls for all screened #28 policies after validation chose silence; no test reselection.
- `web/ten.html`: article, 51×51 grid and reproduction steps. `ten_numbers.py`, `ten_probe.py`, `runs/ten-{lock,diagnostics,screened,final}.json`. Study closed.

## #28 follow-up — remove only the zero-bit offset (development only)

- Reproduced archived `distance-study/chord/4x1` with its Torch actor: 4,095/4,096, 24.478 s. Frozen 139.55 m cutoff, +2.361 boost, −0.212 vs 0 when warned. No training or reopening the final.
- 131,072 paired starts each. Solo / original / zeroed: 0 / 54 / 6,509 DNFs; score 27.83 / 26.96 / 320.51 s at 6,000 s per DNF. Original saved 3.33 s on joint finishes vs solo. Offset removal introduced 6,455 failures; rescued none.
- Same first warning tick/speed on every controlled approach. Mean turn-in 44.37 → 47.89 mph; 42/42 → 0/42 finishes. Straight peak unchanged at 89.74 mph. Effect conditional on this policy, not a lower bound on parameter count.
- `make native; OMP_NUM_THREADS=1 uv run --locked --group search offset_probe.py` → `runs/offset-probe.json`.
- **Correction:** these are lost races, mostly not missed corners. The edited car left the road inside the hairpin on 4/42 and after it on 38/42, with growing steering oscillation under the boost. Withholding the boost after the exit: 38/42 finish. Offset kept only until the exit: 42/42. Only after: 0/42. The rejected two-number #28 restarts also cleared every hairpin and were lost afterwards. Random-road sample: 134/204 edited failures ended on straight centreline. `weave_probe.py` → `runs/weave-probe.json`; replay data from `hairpin_trace.py`.
- **GPS noise mechanism:** `localization.py`, #31 at 1.5 m median error: 0/17,452 straight-road packets flipped; 505 false go and 494 false caution among 33,754 with a bend in range.

## Joint training from scratch — 8 vs 10

- `make native; OMP_NUM_THREADS=1 uv run --locked --group search scratch.py`. Live board: `/training.html` on the rally server. Eight paired seeds, all coefficients free from generation one, signed gain + chord cutoff, 1 Hz / 400 ms. No saved parents. Each gets 128 × 10 × 64 races, 16 difficult approaches per batch.
- `--pace-from-start`: 14/16 searches collapsed to the straight-only solution (14.35 s, 0/42 hairpins). Default: first 64 generations rank by finishes then shaped return, then championship time; 15/16 cleared 42/42. Same budgets and initialization, separate development reports.
- #107 lowest validation score in both arms. Fresh 16,384 starts: solo 27.46 s / 1 DNF vs joint 24.02 s / 0; straight 53.0 vs 96.3 mph. Joint cutoff 139.690 m, gain +3.708. Shuffle: 0 → 1,627 DNFs/2,048. Joint beat solo on penalized score in 5/8 pairs, including one failed solo training run. Across the other seven: finishes 24.32 vs 27.96 s, DNFs 82 vs 8 / 114,688, mean score 28.60 vs 28.38. Joint is faster but slightly worse on average. Not a zero-risk claim.
- 8 workers: 1,310,720 training attempts, 637M control ticks in 449 s (1.42M ticks/s, 2,918 starts/s); 586 s including validation and probes. `runs/scratch.json`, `runs/scratch-curriculum.json`. No final test access.
