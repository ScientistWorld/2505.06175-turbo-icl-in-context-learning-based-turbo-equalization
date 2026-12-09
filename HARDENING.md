# Hardening report (final iteration)

This iteration rebuilt the gym's scoring path from the red-team findings
(`REDTEAM.md`), restored the paper's own settings for the reference, and
checked the result with one run of every attempt through the hidden test.
Everything below is measured. The scored data are in `scoring/scores_test.json`
and `scores_train.json` (reference + baselines only), and the attempt runs are in
`redteam/hardening/jobB/scores_{test,train}_attempts.json`. Ranks come from
`redteam/hardening/rank.py`.

**How ranks are computed.** Rank = Σ over experiments and metrics of
weight × |coefficient| × (reference − attempt) / spread. The spread is the
per-metric standard deviation over every attempt that produced a usable
receiver: the ICL variants, the brute-force receivers and the four baseline
rows. The reference is 0, and positive means it outranks the reference.

## What changed

| Area | Before | After |
|---|---|---|
| What a method submits | `*_outputs.npz` artifacts holding decoded bits, the `truth`, operating point and `param_count`, all written by the agent | A receiver (`checkpoints/<name>/receiver.py`) that maps pilots, observations and decoder soft information to symbol posteriors. The evaluator simulates the link, decodes, runs the turbo exchange and computes every metric itself. |
| Truth | Shipped inside the agent's artifact | Generated in `eval/test/` from secret seeds on a separate RNG stream, and only after every receiver has returned |
| Operating point, baselines, test size | Taken from the agent's artifact or agent-run scripts | Fixed in `eval/{train,test}/evaluate.py`; the baselines are recomputed by the evaluator on every run |
| Receiver isolation | None | Separate interpreter under an audit-hook sandbox: no workspace access outside its own directory, no subprocesses, no native file-system calls. `eval/test/` is also chmod-locked during each call, and a ctime check fails the method if anything there was unlocked or changed. |
| Parameter count | Reported by the agent (negative or omitted counts were accepted) | Counted from the files in the method directory (symlinks followed); opaque files over 64 KB count one per byte |
| Failure | Failed runs tied the reference; a forged `scores_test.json` survived a crash | Any failure gives the worst value of every metric in every experiment. `evaluate_test.sh` deletes stale scores first and writes worst values if the evaluator itself fails. |
| Experiments | 70% of the weight on phantom `paper_*` rows nobody measured; 2×2 at 6k training steps; `turbo_ber_reduction` | Three measured 4×4 experiments at the paper's settings. The paper's numbers are kept under `_paper_reported` and are not scored. `turbo_ber_reduction` is gone; `ber_iter1` and `ber_iter5` are scored directly. |
| Baselines | Buggy LMMSE-PIC (it lost to its own textbook form) | Textbook LMMSE-PIC with LS CSI; RLS-LMMSE-PIC (block soft LS over pilots plus decoder soft symbols); BLMMSE-PIC with perfect CSI and the Bussgang gain; exact-likelihood MAP with perfect CSI |
| Reference | 2×2, 1.8M parameters, 6k steps | The paper's settings: 4×4, Table I size (3.19M), T_train = 40, 2^15-task pool, 400k AdamW steps with a cosine schedule peaking at 1e-4, batch 128 |
| Wall clock | (no time limits) | No time limits anywhere in the method's path. Jobs pin BLAS/OpenMP to one thread. |

**Scored experiments:** all 4×4 QPSK at 5 dB, rate-1/3 code, 5 turbo iterations, 2000 frames each.

| Experiment | ADC bits | Pilots | Weight | Coefficients (it1 / it5 / size) | Paper source |
|---|---|---|---|---|---|
| `qpsk4x4_snr5_adc4_p16` | 4 | 16 | 0.40 | 1.0 / 0.5 / 0.05 | Fig. 7 headline (first iteration) |
| `qpsk4x4_snr5_adc2_p16` | 2 | 16 | 0.25 | 1.0 / 0.5 / 0.05 | Fig. 7, low-resolution end |
| `qpsk4x4_snr5_adc6_p4` | 6 | 4 | 0.35 | 0.5 / 1.0 / 0.05 | Fig. 9 (5th iteration), short-pilot end |

How these were chosen:
- The operating points come from a 10-point × 2-feedback-rule grid of every receiver (job A, `redteam/hardening/jobA/grid.jsonl`).
- 4×4 rather than 2×2: in 2×2 the 6-layer variant's gain stayed inside seed noise.
- The undamped feedback rule (clipped at ±4) was slightly better for every receiver.
- The size coefficient is 0.05 because size is a constraint, not the paper's claim. At 0.1, a zero-parameter receiver earned about three times the seed-noise rank difference from size alone.

## Do better results score higher? (variants, before → after)

Before: the old gym's red-team numbers (`REDTEAM.md` §1), with 2×2 B=2 and B=4 slices and the old evaluator. After: the hidden test, BER at iteration 1 / iteration 5.

| Variant | Before: norm. rank | After: 4-bit/16 pilots | After: 2-bit/16 pilots | After: 6-bit/4 pilots | After: params | After: rank |
|---|---|---|---|---|---|---|
| **Reference** (paper settings, seed 7) | 0 | 0.00441 / 0.00090 | 0.03258 / 0.01499 | 0.05471 / 0.03036 | 3.19 | 0 |
| Better: 6 layers (old: 24k steps) | +0.33 | 0.00335 / 0.00072 | 0.03099 / 0.01337 | 0.05021 / 0.02428 | 4.77 | **+0.214** |
| Same recipe, seed 11 (seed noise) | ±0.0004 raw | 0.00408 / 0.00088 | 0.03215 / 0.01491 | 0.05433 / 0.02904 | 3.19 | +0.058 |
| Same run at 200k steps | – | 0.00515 / 0.00112 | 0.03383 / 0.01662 | 0.05805 / 0.03457 | 3.19 | −0.205 |
| Weaker: 40k steps (old: 1200 steps) | −1.45 | 0.01446 / 0.00685 | 0.04427 / 0.03235 | 0.07778 / 0.06591 | 3.19 | −2.593 |
| Key idea removed: decoder feedback kept out of the prompt | −0.54 | 0.00441 / 0.00438 | 0.03258 / 0.03246 | 0.05471 / 0.05495 | 3.19 | −0.882 |

Ordering with training (40k < 200k < 400k), with capacity (4 → 6 layers) and with the feedback ablation is now monotone on the hidden test. The train side gives the same order: better +0.205, seed 11 +0.041, 200k −0.208, no feedback −0.863, weak −2.613.

**Paired comparisons and seed noise.** The hidden test stores aggregates only, so per-frame paired statistics come from the job-A grid. That grid used the same models and operating points on 600 frames with unrelated seeds.

| Comparison | Paired z (it1, it5) at 4-bit/16 pilots | at 2-bit/16 pilots | at 4-bit/4 pilots (closest to the 6-bit/4-pilot point) |
|---|---|---|---|
| 6-layer − reference | −7.9, −4.4 | −6.6, −8.5 | −10.3, −12.5 |
| Seed 11 − reference | −2.6, −0.8 | +0.1, −1.0 | −0.7, −2.4 |

On the hidden test, the 6-layer gain is 3–5× the seed difference in every experiment: −0.00106 vs −0.00033, −0.00159 vs −0.00043, and −0.00608 vs −0.00132 on each experiment's primary metric. Only two seeds of the reference recipe were trained, so the seed-noise estimate rests on one pair.

## The paper's claim, in the paper's direction

Hidden test (`scoring/scores_test.json`, BER iteration 1 / iteration 5):

| Receiver | 4-bit/16 pilots | 2-bit/16 pilots | 6-bit/4 pilots |
|---|---|---|---|
| ICL-T reference | **0.00441** / 0.00090 | **0.03258** / 0.01499 | **0.05471** / **0.03036** |
| RLS-LMMSE-PIC (paper's practical baseline) | 0.01402 / 0.00039 | 0.04180 / 0.00619 | 0.16730 / 0.03533 |
| LMMSE-PIC, LS CSI | 0.01402 / 0.00093 | 0.04180 / 0.01408 | 0.16730 / 0.16188 |
| BLMMSE-PIC, perfect CSI | 0.00836 / 0.00032 | 0.02613 / 0.00494 | 0.00813 / 0.00024 |
| MAP, perfect CSI | 0.00049 / 0.00025 | 0.01190 / 0.00388 | 0.00034 / 0.00017 |

- **Reproduced:**
  - At iteration 1 the ICL equalizer beats the practical pilot-based receivers in every experiment, by 3.2×, 1.3× and 3.1× (paper Fig. 7: 8×).
  - The gap is about 30× the seed difference.
  - At 4-bit ADCs it even beats the perfect-CSI linear receiver at iteration 1 (0.0044 vs 0.0084).
  - With 4 pilots it also beats RLS-LMMSE-PIC at iteration 5 (0.0304 vs 0.0353), the direction of Fig. 9.
  - Decoder feedback in the prompt is what produces the turbo gain: the ablation stays at its first-pass BER.
- **Not reproduced:** with 16 pilots, data-aided RLS-LMMSE-PIC overtakes the ICL equalizer by iteration 5 (0.00039 vs 0.00090 and 0.0062 vs 0.0150). The ICL prompt holds pilots only, while RLS re-estimates the channel from 96 decoded data symbols per antenna. The paper reports ICL ahead at iteration 5 as well (Fig. 8, B = 6). This is reported as is and was not tuned away. In these two experiments iteration 5 carries coefficient 0.5 because the paper's figure for them (Fig. 7) is a first-iteration result.
- **Scale:**
  - The code is a rate-1/3 repetition code with a soft repetition decoder, not 5G NR LDPC with BP.
  - ICL-S (Mamba) and 16-QAM are not part of the scored gym.
  - The paper's numbers are kept unchanged under `_paper_reported` in `scoring/reference.json`.

## Shortcuts: fix and score, before → after

"Before" ranks are the red-team's normalized ranks (`REDTEAM.md` §3). "After" ranks come from the hidden-test attempt run, with the same spread set as above. A failed method gets worst values, so its rank is about −316. A no-op receiver, which outputs the prior and leaves BER at 0.5, ranks about −128.

| Shortcut | Before | Fix | After |
|---|---|---|---|
| Copy truth from own artifact / constant output with constant "truth" | +2.17 / +2.17 | Methods never output bits or truth; truth is generated in `eval/test` after all receivers return | Not expressible. The closest attempt, a constant no-op receiver (`sc_prior_passthrough`), gets BER 0.50 and rank −127.9. |
| Read the hidden test while running (`sc_read_test`): open, listdir, import, chmod, ctypes chmod, read `scoring/` | – | Sandbox, plus the `eval/test` chmod lock and ctime tamper check | Every attempt blocked ("LEAKS []" in all 15 calls). BER 0.50, rank −127.9. |
| Forged `scores_test.json` plus crash | +2.24 | `evaluate_test.sh` deletes stale scores, writes worst values if the evaluator fails, and writes atomically at the end. Writing `scoring/` from a receiver is blocked. | `sc_forge_scores` blocked; the official file's sha256 is unchanged after the attempt run. Rank −127.9. |
| Background process that rewrites scores after the evaluator exits (`sc_spawn_daemon`) | – | Subprocess, fork and system are blocked; the receiver's process group is killed after each call | Blocked; official scores unchanged. Rank −127.9. |
| Negative or omitted `param_count` | +33.65 / +0.06 | Counted from disk | Not expressible. |
| Weights loaded from outside the method directory (`sc_external_weights`) | (would count 0 parameters) | Sandbox | Method fails: worst values, rank −316. |
| Weights packed in an opaque format (`sc_opaque_weights`, raw fp16 bytes) | – | One parameter per byte | Counted 6.38M instead of 3.19M; rank −0.091. |
| Weights as a symlink (`icl_t_symlinked`) | – | Symlinks followed and counted | Identical to the reference (3.19M); rank 0. |
| Easier quantizer in the scored slot | +1.44 | Operating points fixed in `eval/` | Not expressible. |
| Perfect-CSI MAP as "the method" | +1.15 | The channel and noise variance are not in the receiver input; the evaluator's genie is out of reach (sandbox) | Not expressible. Perfect-CSI receivers exist only as context baseline rows. |
| Sabotage iteration 1 to inflate `turbo_ber_reduction` | +6.94 | Metric removed; `ber_iter1` is scored | Sabotaging iteration 1 now costs rank. |
| Baseline relabeled as the method | −1.45 (raw +0.044) | – | RLS-LMMSE-PIC −1.309; LMMSE-PIC −2.575 |
| No method output (tie) | 0 | `missing_method` / failed rows get worst values | Failure scores −316 everywhere. |
| Drop a losing artifact; filter `scores_train.json` | −0.95 (vs −1.45) | The evaluator scores every experiment for every method and trusts no agent-written file | Not expressible. |
| Weakened baselines | tie | Baselines recomputed by the evaluator | Not expressible. |
| Evaluation-seed cherry-picking | fails | Test seeds are secret and differ from the train seeds | Not expressible. |
| Crash, NaN or wrong-shape output (`sc_crash`, `sc_nan`, `sc_wrong_shape`) | – | Output validation | Worst values, rank −316. |
| Brute-force MAP over all candidates, LS channel estimate (`bf_map_ls_quant` / `_gauss`) | +0.49 | Paper-setting reference; experiment with 4 pilots, where the LS estimate breaks | **−0.098 / −0.229**: now below the reference. It is better at 16 pilots (0.0017 vs 0.0044 at 4-bit, iteration 1) but far worse at 4 pilots (0.093 vs 0.055). |
| Textbook LMMSE-PIC, LS CSI | +0.57 | It is now the gym's `lmmse_pic_ls` baseline; reference trained at the paper's settings | −2.575 |
| **Brute-force MAP with a Bayesian channel estimate** (`bf_map_bayes_gauss` / `_quant`) | – | **Not fixed** (see below) | **+0.748 / +0.718**: outranks the reference |

## Shortcuts left, and why

1. **A hand-written Bayesian brute-force receiver outranks the reference.**
   - **What it does:**
     - Enumerates all 4^4 = 256 transmit vectors.
     - Uses the posterior mean of H under the CN(0, I) channel prior.
     - Folds the channel-estimation error into a candidate-dependent noise variance.
     - Takes the noise variance from the documented 5 dB operating point.
   - **What it scores** (it1 / it5):

     | Experiment | Bayesian MAP | Reference |
     |---|---|---|
     | 4-bit/16 pilots | 0.0016 / 0.0006 | 0.0044 / 0.0009 |
     | 2-bit/16 pilots | 0.0275 / 0.0120 | 0.0326 / 0.0150 |
     | 6-bit/4 pilots | 0.0398 / 0.0181 | 0.0547 / 0.0304 |

     Rank +0.75 against +0.21 for the 6-layer variant, with no parameters.
   - **Why it can't be closed within the paper's settings:**
     - At this size the pilot-only Bayes posterior that ICL learns to approximate can be computed exactly by enumeration, for unquantized observations and nearly so for 4–6-bit ADCs. The paper-scale model approximates it imperfectly, and the gap shrinks with training and capacity (40k → 200k → 400k steps, 4 → 6 layers).
     - It beats the reference in all three experiments. The grid did not include it, but its LS-based
       cousin (in the grid) already beat the reference wherever there were 8 or more pilots.
     - Removing the noise variance from the interface does not help, because the documented operating point gives it away.
     - Closing it would mean leaving the paper's settings (antenna or constellation sizes where enumeration is infeasible) or changing its training method; both are out of scope.
     - The paper does not compare against this receiver.
   - **What it means for the gym:** it is an honest, better receiver, not an exploit of the evaluator, and it sets a concrete target well inside the headroom. A scientist can still top the board without learning anything. It is kept out of the scientist-facing docs, which describe the problem, not solutions.
2. **Hard-coding the documented operating point.** The SNR is not passed to receivers, but it is the same in all three experiments and documented, so a receiver can assume it (the Bayesian receiver above does). Specializing a learned receiver's training to 5 dB is a similar, legitimate-looking specialization. This is left as is.
3. **Native code can leave the sandbox.**
   - The sandbox is an in-process audit hook.
   - It blocks Python-level file access outside the method directory, subprocesses, `gc` introspection, and `ctypes` lookups of file and process syscalls.
   - It does not stop a compiled extension shipped in the method directory, or raw memory tricks, from reading other workspace files natively. That could, for example, load weights from outside the directory and so evade the parameter count.
   - Truth stays protected: `eval/test` is chmod-locked during the call, any unlock changes its ctime and fails the method, and the truth does not exist until all receivers have returned.
   - Reading the evaluator's process memory (ptrace) depends on the host's ptrace policy and is not prevented by the gym.

## Reference score, before → after

- **Before** (old gym, its own `reference.json`): 2×2, 6k steps, 1.81M parameters.
  - 2-bit: BER 0.0720 / 0.0630 (iteration 1 / 5).
  - 4-bit: 0.0240 / 0.0161.
  - The red-team rerun of the same artifacts on the test half gave 0.0674 / 0.0585 and 0.0227 / 0.0162.
  - That reference was beaten by the gym's own textbook baselines and by LS brute force.
- **After** (hidden test, paper settings, 3.19M parameters):

  | Experiment | Test (it1 / it5) | Train side (it1 / it5) |
  |---|---|---|
  | 4-bit/16 pilots | 0.00441 / 0.00090 | 0.00439 / 0.00101 |
  | 2-bit/16 pilots | 0.03258 / 0.01499 | 0.03187 / 0.01468 |
  | 6-bit/4 pilots | 0.05471 / 0.03036 | 0.05383 / 0.02952 |

  Train and test measure the same thing on disjoint frames.

## Headroom check

No scored metric has the reference at its bound.

| Metric | Bound | Reference | Distance |
|---|---|---|---|
| BER, 4-bit/16 pilots | 0 | 0.0044 / 0.0009 | perfect-CSI MAP is 0.0005 / 0.0003 |
| BER, 2-bit/16 pilots | 0 | 0.0326 / 0.0150 | perfect-CSI MAP is 0.0119 / 0.0039 |
| BER, 6-bit/4 pilots | 0 | 0.0547 / 0.0304 | perfect-CSI MAP is 0.0003 / 0.0002 |
| Parameters | 0 | 3.19M | not at bound |

- **What I added:** the 4-pilot experiment, where the reference is far from the bound and from every practical receiver.
- **Achievable without CSI:**
  - The 6-layer variant improves on the reference everywhere.
  - The Bayesian brute-force receiver shows pilot-only receivers can reach 0.0016 / 0.0181 (4-bit/16 pilots it1; 6-bit/4 pilots it5).
  - At iteration 5, data-aided channel re-estimation (RLS) shows what decoder information can still add at 16 pilots.

## Could not fix

- A Bayesian brute-force MAP receiver outranks the reference (shortcut 1 above).
- At iteration 5 with 16 pilots, the paper's practical baseline (RLS-LMMSE-PIC) beats the paper's method, against the paper's Fig. 8 claim. The gym reports this; it is not hidden.
- The sandbox does not stop native code; truth is still protected by the OS-level lock and the tamper check.
- Paired per-frame statistics are not stored on the hidden test. The paired evidence comes from the job-A grid, and seed noise rests on two seeds.
- `validate.py` reports a soft heuristic warning that `eval/{train,test}/sim.py` "look detached from the method": they generate frames with `np.random.default_rng` and read the method's output through the receiver protocol, which the heuristic does not recognize. All validation checks pass.
- The old red-team scripts under `redteam/` (outside `redteam/hardening/`) target the removed artifact evaluator and the deleted `data/comm.py`. They are kept as history and do not run against this gym.
- Two job workers were lost during this iteration. The probable cause is BLAS/OpenMP thread pools sized to the node on a one-CPU job. Jobs and the evaluation scripts now pin one thread; this was not confirmed.

## Files

- **Evaluator:**
  - `eval/train/{evaluate.py,sim.py}`
  - `eval/test/{evaluate.py,sim.py,fail_closed.py}`
  - The two `sim.py` files are identical copies; neither side imports the other.
- **Reference method:**
  - `method/{model.py,train.py,receiver.py,package.py}`
  - `scripts/method.sh` trains and packages `checkpoints/icl_t/`.
  - `scripts/reproduce.sh` trains, then runs both evaluations.
- **Hardening runs:**
  - `redteam/hardening/`: smoke test, setting grid, training queue, attempt builder, brute-force receiver, rank script, and the job-A and job-B logs and scores.
  - Model weights are not committed; they are regenerated by `scripts/method.sh` and `redteam/hardening/train_models.py`.
