# Session 2026-11-29 — rollout inference optimization

Raw transcript (every message and tool call): `SESSION_2026-11-29_inference_opt.jsonl` (same folder).

## Conversation

1. **"do you remember where we left it"** — No saved memories existed. From the project files: the handoff docs
   (`HANDOFF.md`, `SESSION_HANDOFF.md`) were stale; a factorized-head PPO run had reached iteration 3601
   (`model_3600.pt`), greedy win rate vs frozen 37% → 82%, nothing promoted, trainer no longer running.
   Remaining handoff gates: SWAR/int4 export, learned inference in `bots/econ/main.py`, `fcode run --tle 10`, replay verification.

2. **"optimize inference as much as you can, obviously no tricks like reducing batch size"** — training command:
   ```
   nohup env INIT=model_3600.pt ./build/neural_train 200000 run_c36 $(ls maps/*.map26 | grep -v -e pit03 -e s7_pit01) > train.log 2>&1 &
   ```
   User note: the first iteration doesn't count (caching / graph capture); compare from iteration 2.

3. **"do 2"** — pack the critic boards sparsely (see below).

4. **"save this conv in a file"** — this file.

## Results (6-iteration runs from `model_3600.pt`, iterations 2–6, in a scratch dir)

| step | decisions/s | rollout s/iter |
|---|---|---|
| original `build/` (host code at -O0) | 62k | 5.86 |
| Release -O3 -march=native | 148k | 2.40 |
| + fused rollout kernel (one launch per batch) | 175k | 2.10 |
| + keep 31 workers (libtorch was dropping OpenMP to 16 threads) | 180k | 2.02 |
| + up to 4 batches in flight | 191k | 1.92 |
| + inputs written straight into PPO sample-store rows (no drain) | ~200k | ~1.84 |
| + sparse-packed critic boards | **248k** | **1.48** |

Eval vs frozen: ~10 s → 1.5 s per mode. Overall ~4× faster rollout.

Run with the optimized build:
```
nohup env INIT=model_3600.pt ./build_opt/neural_train 200000 run_c36 $(ls maps/*.map26 | grep -v -e pit03 -e s7_pit01) > train.log 2>&1 &
```
(`build/` is untouched and still -O0 until reconfigured; `rl/CMakeLists.txt` now defaults to Release + `-march=native`.)

## What changed

- **Build:** `rl/CMakeLists.txt` defaults `CMAKE_BUILD_TYPE=Release`, option `FLORENT_NATIVE` (`-march=native`); new targets
  `infer_bench` and `neural_train_cpuprof` (rdtsc timers on the workers' hot path, `EXCLUDE_FROM_ALL`).
- **Trunk forward** (`rl/train/trunk_fwd_fast.cuh`, used by `trunk_forward`): 38 → ~27 µs per sample, bit-identical
  (0 / 640k values differ on 20k real rows). Template sizes (no runtime div/mod), 512 threads, 2px×8out 1×1 items,
  register-tiled depthwise, skips all-zero input channels in the stem. `FAST_TRUNK=0` = old kernel.
- **Fused rollout kernel** (`rollout_kernel` in `rl/train/trunk_kernels.cu`; API `rollout_setup` / `rollout_launch` in
  `trunk_fn.hpp`): one launch per batch for every (net, policy); workers send packed rows (only nonzero bytes,
  ~3.5 KB vs 17.9 KB) through mapped memory; per-row ids in kernel parameters; trunk + scalar features + head
  (transposed head weights, coalesced); logits written to the slots' mapped rows; input rows written straight to the
  sample-store rows (store rows now 16-byte padded, `sp`/`sc` are views). Checked once per rollout and job against
  `logits_split`; aborts on mismatch. `ROLLOUT_FUSED=0` = old per-group CUDA-graph path.
- **Async rollout loop** (`rl/train/neural_train.cpp`): up to `ROLLOUT_INFLIGHT` (4) batches in flight on their own
  streams; worker count pinned to the startup thread count; idle workers steal a slot whose logits waited more than
  `ROLLOUT_STEAL_US` (150); critic batches uploaded and run on their own thread (`CRITIC_THREAD`), capped to
  `CRITIC_ROLLOUT_CTAS` (48) CTAs during rollouts so actor batches find free SMs.
- **Critic boards:** 99.3% zeros (~630 nonzero of 82,944 bytes). Workers pack them (`pack_critic`), the critic thread
  uploads entries + offsets, `unpack_rows` (CUDA) expands them. Critic thread time 1.0–1.7 s → 0.1–0.2 s per rollout.
- **Diagnostics:** `DUMP_INPUTS=path` (save real input rows for `infer_bench`), `PROF_GPU=1` (batch histogram,
  per-game chain lengths, longest game's time split: cpu / wait for pick / gpu / wait for a worker).

## Verification

- `infer_bench`: fused vs reference logits ≤ 6e-6 (logits up to 25); device row copies exact. PARITY OK.
- Packed critic boards: 1,200 states on 4 maps, byte-identical after unpack.
- `reload_test`: OK, max diff 0. `critic_parity`: OK. `ROLLOUT_FUSED=0` fallback runs.
- `trunk_parity` FAIL on policy 4 (gradient-jump count) is pre-existing: the original build fails with identical numbers.
- Eval: 99.5% sampled / 83% greedy vs frozen (training log: 100% / 82%).
- PPO stats in the baseline's range (KL ~2e-4, 0.1–0.3% clipped, explained variance ~0.97, 0 refused engine calls).
- The "driver shutting down" pinned-memory warning at exit is pre-existing (the original binary prints it too).

## What is left

Workers are ~90% busy: the rollout is CPU-bound. Worker time: `observe` 32%, `encode` 26%, scripted spike/sentinel
turns 18% (mostly their own observe). That code must stay exactly in parity with `bots/econ/encoder.py`, so it was not
touched. The trunk is near its latency floor (~27 µs on one SM) without changing the summation order.

## Follow-up: stale binary, then the PPO update

5. **"i'm getting 7 seconds per iteration"**: the command runs `./build/neural_train`, which was still the old -O0
   binary from 02:01 (the optimized one was in `build_opt/`). `build/` was rebuilt in place (Release); iteration 8.2 s → 2.7 s.
   That run had overwritten `train.log` in the project folder.

6. **"optimize update and see"**: update 1.5 s → 0.9 s; full iteration ~2.35 s (rollout 1.4, policy 0.52, value 0.35).
   - Actor trunk backward (`rl/train/trunk_bwd_fast.cuh`, `FAST_TRUNK_BWD=0` = old): 17.8 → 13.3 ms per call
     (203 → 147 µs per sample per SM). Recompute with the fast forward, compile-time sizes, weight-gradient pixel sums
     split over lanes with shuffle reductions, sparse stem gradient (same terms, same order: stem gradients exact).
     Gradients vs the old kernel: relative ≤ 5e-7; vs float64 as good or better (trunk_parity medians 5.5–7.9e-7).
   - Critic backward (`bwd_fast_kernel`, `FAST_CRITIC_BWD=0` = old): 13.7 → 10.8 ms per call; critic_parity OK,
     gradient error vs float64 4.8e-7 (old 7.2e-7).
   - Critic forward (`fwd_fast_kernel`, `FAST_CRITIC_FWD=0` = old): 512 threads, template sizes, zero-channel skip in
     the stem; bit-identical values on 1,200 real boards. Value step 0.44 → 0.35 s.
   - Shared fast layers moved to `rl/train/fused_layers_fast.cuh`.
   - Checks: trunk_parity (same pre-existing policy-4 flag), critic_parity OK, reload_test OK, infer_bench PARITY OK,
     eval 100% sampled / 80% greedy vs frozen.
