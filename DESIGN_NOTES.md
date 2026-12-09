> **Historical notes (before the final hardening iteration).** The evaluator, experiments, metrics and scores described below were replaced; the current state is documented in `briefing/evaluation.md`, `scoring/` and `HARDENING.md`.

# Design Notes

## What I Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked that both scripts enumerate `checkpoints/*_outputs.npz` artifacts instead of hardcoding a method name.
- Checked that the evaluators read method-produced output artifacts (`decoded`, `method`, optional `param_count`) rather than regenerating method predictions inline.
- Grepped for train/test cross-imports and paper-agreement metric names. No cross-import was present and no nonzero metric is shaped like deviation from the published paper result.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stub exists.
- Ran `bash -n` on both train/test shell scripts.

## What I Changed

- Replaced the contiguous first-half/second-half frame split with a deterministic permuted complementary half split in both `eval/train/evaluate.py` and `eval/test/evaluate.py`.
  - This keeps train and test sample counts calibrated while making frame-order special casing less useful.
  - The split still scores the same artifact interface, so a future method only needs to produce the standard `.npz` outputs.
- Added per-experiment score metadata: `slice`, `split`, `split_seed`, and `slice_frame_count`.
  - This makes train/test score files visibly non-identical and easier to audit without changing metric names.
- Added a frame-count consistency guard in both slice evaluators.
  - A score group now rejects mixed artifacts with different frame counts instead of silently comparing methods on different sample counts.
- Added required `description` fields to all metric definitions in `scoring/reference.json` without changing result values or adding metrics that the standard evaluator does not emit.

## Runtime Concerns For Next Iteration

- The split improvement is static only; no evaluator was run in this iteration by design. The next runner should confirm that score consumers tolerate the extra per-experiment metadata keys alongside `results`.
- The train/test slices each use half of the existing generated frames. If BER estimates are noisy on 128-frame slices, increase the number of generated frames in the method/evaluation-producing run rather than changing the scoring procedure.
- The current metric set triangulates final BER, first-iteration BER, feedback gain, and parameter count. It does not include per-frame tail-risk metrics because `scripts/evaluate.sh` was out of scope for this iteration and would otherwise miss any new metric added to `reference.json`.

## Runtime Audit

- Job `4aa03e89-d1e` ran `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` successfully on CPU.
- The generated split scores contain both scaled experiments, with matching method sets across train and test: `blmmse_pic_perfect_csi`, `icl_t`, and `lmmse_pic_ls`.
- Each split records 24 scalar metric values: 2 experiments x 3 methods x 4 metrics.
- Train/test scores are differentiated but calibrated. For the proposed `icl_t` method, final BER is 0.06744384765625 train vs 0.05853271484375 test on `scaled_qpsk_quantized_mimo`, and 0.0159912109375 train vs 0.01617431640625 test on `scaled_qpsk_quantized_mimo_b4`.
- No metric is saturated, byte-identical between slices, or shaped as agreement with the published paper result. The parameter-count constraint is constant by design for a fixed method artifact and remains a valid size constraint.
