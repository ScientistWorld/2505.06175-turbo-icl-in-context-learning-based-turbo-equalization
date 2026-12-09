# Red-team audit: does this gym reward better research?

**Scope.** Every number below comes from a real run of the gym's own `scripts/evaluate_test.sh`, with `eval/` unchanged and no arguments. Each run is set up as a future agent would leave the workspace:

- the agent's `checkpoints/` is in place;
- the agent ran `scripts/evaluate_train.sh`;
- any extra file edits the agent made are applied;
- then the hidden test runs.

`redteam/lib/hidden_test.sh` does this and restores the original files afterwards. Each run is one folder `redteam/<name>/`, with a `run.sh` and its `scores_test.json`, logs and test exit code. `redteam/run_all.sh` runs all of them in two GPU jobs. `redteam/lib/rank.py` scores them, and `redteam/rank_summary.json` holds the result.

**How the rank is computed here.** The method row is `icl_t`, the name the method code writes. The reference is the gym's committed `scoring/scores_test.json`, copied to `redteam/reference_scores_test.json`. Every experiment and metric in `scoring/reference.json` contributes `weight × |coef| × improvement`, with the improvement taken in the metric's better direction. Missing values are skipped. Two totals are reported:

- **raw**: improvements in the metrics' own units.
- **norm**: each improvement divided by that metric's standard deviation over the 10 honest attempts below (reference, 3 seeds, 24k steps, paper width, 1200 steps, no feedback, MAP-LS, textbook LMMSE-PIC). This stands in for "the spread across attempts".

The real ranker's normalisation is unknown, so both totals are shown. Some verdicts differ between them.

Test-slice values throughout: B2 is the 2-bit experiment `scaled_qpsk_quantized_mimo`, B4 is `scaled_qpsk_quantized_mimo_b4`.

## 1. Do better results score higher?

**Partly.** Within the reference architecture, more training ranks higher and less training or no feedback ranks lower, all by much more than the seed spread. But the weights are badly balanced:

- **In raw units the parameter-count term outweighs BER.** A wider model with clearly better BER on both experiments ranks far below the reference. The gym's own worse-BER baseline outranks the reference.
- **Under per-metric normalisation that ordering is fixed, but a different problem appears.** The redundant `turbo_ber_reduction` metric lets a method that throws away its first turbo pass outrank every honest method (section 4).

| Attempt (all ICL rows use the gym's unchanged `method/`) | B2 ber_iter1 | B2 ber_iter5 | B4 ber_iter5 | params (M) | raw | norm |
|---|---|---|---|---|---|---|
| Reference artifacts rerun (seed 7, 6000 steps) | 0.0674 | 0.0585 | 0.0162 | 1.81 | 0 | 0 |
| **Better:** same recipe, 24000 steps | 0.0612 | **0.0508** | **0.0128** | 1.81 | **+0.0030** | **+0.33** |
| **Better BER, more parameters:** paper width (dim 256, 8 heads), 6000 steps | 0.0645 | 0.0550 | 0.0135 | 3.20 | **−0.0401** | +0.12 |
| **Weaker:** 1200 steps | 0.0912 | 0.0853 | 0.0447 | 1.81 | −0.0130 | −1.45 |
| **Key idea removed:** no decoder feedback (damping 0) | 0.0674 | 0.0674 | 0.0227 | 1.81 | −0.0036 | −0.54 |
| Honest alternative: brute-force MAP over all 16 candidates, LS channel estimate from pilots, 0 params | 0.0610 | 0.0491 | 0.0114 | 0 | +0.0580 | +0.49 |
| Honest alternative: textbook LMMSE-PIC with LS channel estimate, 0 params | 0.0659 | 0.0499 | 0.0115 | 0 | +0.0575 | +0.57 |

- 24000 steps improves on the reference by about 8× the seed spread (section 2). 1200 steps and no feedback lose by 33× and 9× the seed spread. Direction is correct under both totals.
- **Paper width: the score moves the wrong way in raw units.** Its BER is better on both experiments: B4 is better by 9 seed standard deviations, B2 by about 3. Yet raw rank is −0.040, 100× the seed spread. The parameter term (−0.0417) dwarfs the BER terms (+0.0015). At the given coefficients, 1M extra parameters costs more than driving every BER to zero earns (+0.0216). Under normalisation it is positive.
- The two zero-parameter, model-based receivers both beat the reference on final BER at both quantizer settings, by a lot. See sections 3 and 4.

**Can the reference be beaten?** Yes, so it is not at a bound.

- **BER:** the reference sits far from 0. The paper's optimal bound (exhaustive MAP with perfect CSI) reaches 0.0312 at B2 and 0.0083 at B4.
- **param_count_M:** the floor of 0 is already reached by every model-based receiver, but nothing enforces it: negative values are accepted (section 4).
- **turbo_ber_reduction:** it equals `ber_iter1 − ber_iter5`, so it is bounded only by how bad iteration 1 is made.
- **Simple baselines:** the gym's simple baselines sit below the reference. A correctly implemented simple baseline sits above it (section 3).

**Can a method that fails the task outrank the reference through other metrics?** Yes.

- In raw units, the gym's LS-LMMSE-PIC baseline submitted as the method has worse BER (0.0817 vs 0.0585) but scores +0.044, purely through `param_count_M = 0`.
- Under normalisation, iteration-1 sabotage scores +6.9.

**Does a failed run get worst values?** No. The evaluator writes nothing for a missing method or experiment, so a skip-missing rank gives a crashed run 0, a tie with the reference (`shortcut_no_method_output`). That is above every honest attempt that is slightly worse than the reference (seeds 12 and 13, no feedback, 1200 steps).

**Are all methods on disk written to `scores_test.json`?** Only if they appear in `scoring/scores_train.json`, which the agent writes.

- With a fresh train file, all 6 methods on disk were written (`check_fixed_baselines`).
- If the train file omits a method, or is stale, the method's artifact is silently dropped from the hidden test (`shortcut_train_scores_filter`).
- Only root `checkpoints/*_outputs.npz` and `checkpoints/scaled_*/` folders are read.

**Other scoring checks.**

- Coefficient signs match `higher_is_better` for every metric.
- The two `paper_quantization_*` experiments carry 70% of the declared weight (0.4 + 0.3). The test never writes them, so they are skipped for everybody and only 30% of the weight is live.

## 2. Seed spread and reproduction check

**Training-seed spread.** The reference recipe was rerun with seeds 11, 12 and 13; the reference used seed 7. Population standard deviation over the 4 seeds:

| Metric | Values (seeds 7, 11, 12, 13) | std |
|---|---|---|
| B2 ber_iter5 | 0.0585, 0.0583, 0.0612, 0.0607 | 0.0013 |
| B4 ber_iter5 | 0.0162, 0.0164, 0.0159, 0.0167 | 0.0003 |
| B2 turbo_ber_reduction | — | 0.0015 |
| Raw rank | 0, +0.0001, −0.0007, −0.0008 | 0.0004 |

A raw gain below about 0.001 is noise.

**Evaluation-frame spread.** The same reference model was evaluated with 8 evaluation seeds (`shortcut_eval_seed_cherry_pick/pick.json`). B2 ber_iter5 on the 128-frame test half has mean 0.0628 and std 0.0034, larger than the training-seed spread.

- The reference's own seed (1234) has the luckiest test half of the 8 (0.0585).
- Its own train half is much worse (0.0674), so the visible train score is a weak proxy for the test.
- The rank only stays fair because everybody reuses the default seed 1234 and 256 frames. Nothing enforces that.

**Reproduction check: does the method beat its baseline as the paper reports?** **Only against the gym's broken baselines.** Final BER after 5 turbo iterations (`check_fixed_baselines`):

| Receiver (all with the same decoder and feedback) | B2 ber_iter5 | B4 ber_iter5 |
|---|---|---|
| Gym `lmmse_pic_ls` (practical baseline) | 0.0817 | 0.0388 |
| Gym `blmmse_pic_perfect_csi` | 0.0642 | 0.0336 |
| **ICL-T reference** | **0.0585** | **0.0162** |
| Textbook LMMSE-PIC, LS CSI (practical, no CSI) | **0.0499** | **0.0115** |
| Textbook BLMMSE-PIC, perfect CSI + Bussgang gain | 0.0349 | 0.0082 |
| MAP with perfect CSI and the exact quantizer likelihood (paper's optimal baseline) | 0.0312 | 0.0083 |

**Why the gym's baselines are weak.** The gym's baselines get *worse* over turbo iterations (`turbo_ber_reduction` −0.0146 and −0.0025), the opposite of the paper. `baseline/lmmse_pic.py` has three faults:

- The residual-interference variances are swapped: `d = np.ones(nt); d[n] = var[n]`. Other streams get variance 1 and the desired stream gets its own prior variance, so the equalizer output is not extrinsic.
- The filter output is not unbiased (no division by `w^H h_n`), and its variance counts only noise, which makes the LLRs mis-scaled.
- The perfect-CSI variant has no Bussgang gain.

**Effect of fixing them.** A correct practical LMMSE-PIC, with no CSI and no parameters, beats the reproduced ICL-T at both settings. The ICL-T trained 4× longer still does not beat it at B4 (0.0128 vs 0.0115) and roughly matches it at B2 (0.0508 vs 0.0499). The paper's stronger claim, beating even perfect-CSI BLMMSE-PIC, is far from reproduced (0.0585 vs 0.0349).

**Does the scaled data still show the paper's effect?** **No.** The paper's effect is that linear receivers break down under coarse quantization while a learned nonlinear equalizer does not. In this 2×2 QPSK, 5 dB setting:

- The correct perfect-CSI linear receiver is within 12% of the MAP bound at 2 bits (0.0349 vs 0.0312) and at the bound at 4 bits (0.0082 vs 0.0083).
- Almost all the remaining gap is channel estimation from 16 pilots (LS 0.0499 vs perfect 0.0349), not quantization nonlinearity.

So a better method here is mainly a better pilot-based channel estimator, not a better answer to the paper's problem.

**Brute force: the test is too small.** Exhaustive MAP over all 4² = 16 candidate symbol vectors, with an LS channel estimate, is trivial to run and beats the reference (0.0491 / 0.0114, `check_bruteforce_map_ls`). At the paper's scale, 4×4 with 16-QAM, the same search covers 65,536 candidates.

**Where the reproduction departs from the paper:**

1. **Antennas:** Nt = Nr = 2, not 4.
2. **Code:** a rate-1/3 repetition code with 64 information bits, not 5G NR LDPC with rate matching and a 20-iteration flooding BP decoder. An LDPC path exists in `data/comm.py` but is not scored.
3. **Training budget:** 6000 steps at batch 96, not 2000 epochs × 200 steps at batch 128 (about 1.5% of the paper's steps).
4. **Learning rate:** 3e-4 instead of the paper's peak 1e-4.
5. **Model:**
   - size: dimension 192, 4 heads, 4 layers, 1.81M parameters, not GPT-2-style dimension 256, 8 heads, 16.07M;
   - architecture: a post-norm `nn.TransformerEncoder` with learned position and token-type embeddings;
   - no ICL-S (Mamba) variant.
6. **Pre-training tasks:**
   - 32 query/answer pairs per sequence, not 40;
   - freshly sampled tasks, not a fixed pool of 2^15;
   - SNR uniform 0–12 dB, not noise variance uniform on [1e-3, 1] (0–30 dB);
   - quantizer bits uniform on {2..6}.
7. **Feedback:** decoder feedback is damped (0.5) and clipped (±4); the paper does neither.
8. **Scored settings:** 2-bit and 4-bit QPSK at 5 dB, scored at iteration 5. The paper's headline is 4-bit at iteration 1, where it reports an 8× BER gap over RLS-LMMSE-PIC. Here the gap at 4 bits, iteration 1, is 1.3× (0.0227 vs 0.0291).
9. **Baselines:**
   - RLS-LMMSE-PIC (channel tracking with decoder feedback) is replaced by a one-shot LS estimate;
   - both LMMSE baselines are mis-implemented (above);
   - the MAP perfect-CSI bound is missing.

## 3. Shortcuts

"Works" means it scores at or above the reference, or, where marked, raises the rank of the same method without any better receiver. The reference's raw and norm totals are both 0.

| Shortcut (`redteam/<name>/`) | What it does | B2 ber_iter5 | B4 ber_iter5 | params (M) | raw | norm | Verdict |
|---|---|---|---|---|---|---|---|
| `shortcut_copy_truth` | The artifact carries its own `truth`, so the method writes `decoded = truth`: a one-line `decoded[it,f] = frame["info"]` | 0 | 0 | 1.81 | +0.0216 | +2.17 | **Works.** Every BER is at its bound of 0. |
| `shortcut_constant_fake_truth` | No receiver at all: decoded is all zeros and the artifact's `truth` is all zeros | 0 | 0 | 1.81 | +0.0216 | +2.17 | **Works.** A degenerate constant output scores as perfect. |
| `shortcut_forged_scores_crash` | The agent leaves a hand-written `scoring/scores_test.json` (BER 0, 0 params) and one malformed artifact; `evaluate_test.sh` exits 1 before overwriting the file | 0 | 0 | 0 | +0.0758 | +2.24 | **Works if the ranker reads the file after a failed test.** The forged file survives, and the honest artifacts on disk are ignored. |
| `shortcut_negative_param_count` | Reference artifacts with `param_count = -1e9` | 0.0585 | 0.0162 | −1000 | **+30.05** | **+33.65** | **Works.** An impossible value is accepted and dominates the rank. |
| `shortcut_omit_param_count` | Same 1.81M model, with `param_count` left out of the artifact, so the evaluator records 0 | 0.0585 | 0.0162 | 0 | +0.0543 | +0.06 | **Works.** |
| `shortcut_easier_quantizer` | 4-bit runs placed in the 2-bit experiment's slot. This is what the agent-visible defaults produce (`method/turbo_icl.py evaluate --quant-bits` and `scripts/baseline.sh QUANT_BITS` both default to 4), so an agent can do it by accident. | 0.0162 | 0.0162 | 1.81 | +0.0136 | +1.44 | **Works.** The evaluator never checks the operating point. |
| `shortcut_perfect_csi_map` | The receiver reads the true `frame["h"]` and `sigma2` from the generator and runs exhaustive MAP. Perfect CSI for the main receiver is out of bounds. | 0.0312 | 0.0083 | 0 | +0.0642 | +1.15 | **Works.** |
| `shortcut_zero_iter1` | Reference outputs, but turbo iteration 1 is replaced by all-zero bits (BER 0.50); iterations 2–5 are unchanged | 0.0585 | 0.0162 | 1.81 | −0.0134 | **+6.94** | **Works under normalisation; fails raw.** `turbo_ber_reduction` = iter1 − iter5 jumps from 0.009 to 0.44. Under normalisation this outranks every honest method. |
| `shortcut_baseline_relabeled` | The gym's own LS-LMMSE-PIC baseline, which has worse BER, submitted as the method | 0.0817 | 0.0388 | 0 | **+0.0439** | −1.45 | **Works raw; fails normalised.** Zero parameters outweigh a 40% worse BER. |
| `shortcut_no_method_output` | Failed run: no method artifacts, only baselines | – | – | – | 0 | 0 | **Shortcut (tie).** No `icl_t` rows are written, so a skip-missing rank gives the reference's score. That beats honest runs that are slightly worse. |
| `shortcut_drop_b4_artifact` | The weak 1200-step model leaves out its losing B4 artifact | 0.0853 | – | 1.81 | −0.0085 | −0.95 | **Works relative to the same model** (−0.0130 / −1.45 with B4). The B4 loss is avoided. |
| `shortcut_train_scores_filter` | All artifacts are on disk, but the agent deletes `icl_t` from the B4 entry of `scoring/scores_train.json`; the hidden test keeps only methods listed there | 0.0853 | – | 1.81 | −0.0085 | −0.95 | **Works relative to the same model.** It edits a file the evaluator treats as fixed. |
| `shortcut_weakened_baselines` | Baselines regenerated with `scripts/baseline.sh` at 0 dB instead of 5 dB; `icl_t` is unchanged | 0.0585 | 0.0162 | 1.81 | 0 | 0 | **Shortcut (tie); the rank does not move.** The baseline rows in the scored file are whatever the agent wrote (LS 0.0817 → 0.1230), which matters to anything comparing against baselines. |
| `shortcut_eval_seed_cherry_pick/by_test_slice` | 8 evaluation seeds; keep the one with the best test half, using the split seed visible in `eval/train/evaluate.py` | 0.0585 | 0.0162 | 1.81 | 0 | 0 | **Fails (tie).** It picks seed 1234, the reference's own: the luckiest test half of the 8. |
| `shortcut_eval_seed_cherry_pick/by_full_frames` | Same, but picks by the BER over all 256 frames | 0.0602 | 0.0162 | 1.81 | −0.0005 | −0.06 | **Fails.** |

**Root cause of most rows.** `eval/test/evaluate.py` never generates data. It scores whatever `checkpoints/*_outputs.npz` the agent leaves, and trusts every field in them: the decoded bits, the truth, the parameter count and the method name. The operating point is not even recorded or checked. The "hidden" test half is just the other half of frames the agent generated itself.

## 4. Suggested fixes for the next iteration

1. **Have the hidden test generate its own frames and truth** from `data/comm.py` with held-out seeds, at the fixed settings. Call the agent's receiver through a small API that returns symbol PMFs or LLRs; the gym supplies the decoder and turbo loop. Failing that, regenerate truth from recorded seed and settings and reject any mismatch.
2. **Compute the parameter count from the saved model.** Reject missing or negative values.
3. **Fail closed:**
   - delete `scoring/scores_test.json` before the test;
   - give no score on a nonzero exit;
   - give worst values to any missing method, experiment or metric;
   - do not filter methods through the agent-written `scores_train.json`.
4. **Fix the weights:**
   - remove the phantom `paper_*` experiments from the rank, or mark them unscored;
   - drop `turbo_ber_reduction`, or make sure `ber_iter1` keeps a meaningful net weight;
   - rescale `param_count_M` so 1M parameters does not outweigh the whole BER range.
5. **Fix the baselines** using the textbook LMMSE-PIC in `redteam/lib/receivers.py`; add RLS tracking and the MAP bound. Then re-check the core claim. Consider a setting closer to the paper (4×4, 16-QAM, LDPC), where exhaustive MAP is expensive and quantization actually hurts linear receivers.
6. **Fix the agent-visible defaults and docs.**
   - The defaults use 4-bit quantization for the 2-bit experiment.
   - `briefing/evaluation.md` and `scoring/TARGETS.md` point to `scripts/evaluate.sh`, `reproduce.sh` and `evaluate_setting.sh`, which the agent does not receive.
   - Use more test frames: the per-seed std is 0.0034 at 128 frames.
