# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-06 12:00] - none
- Read the paper and extracted the Turbo-ICL algorithm, data generation, metrics,
  baselines, and reported textual numbers.
- Implemented the scaled method, baselines, scripts, and scoring pipeline.
- No compute job has completed yet, so no milestone above `none` is claimed.

### [2026-06-06 12:23] - method_runs
- Completed the first GPU smoke job end-to-end: both LMMSE-PIC baselines ran,
  the scaled ICL-T model trained for 1200 steps, and evaluation wrote real
  artifact-derived `scoring/scores.json`.
- Current ICL-T BER is worse than the baselines, so this is not yet
  `core_claim`.
- Added a corrective implementation update for prompt position/type embeddings
  and queued a larger training run.

### [2026-06-06 12:45] - method_runs
- Completed the larger 6000-step ICL-T run with prompt position/type
  embeddings.
- ICL-T improved to BER iter1 `0.0342`, close to LS-LMMSE BER iter1 `0.0308`,
  but BER iter5 worsened to `0.0612`.
- Since all receivers degraded across turbo iterations, added bounded/damped
  decoder feedback and queued a 2-bit quantized stress test.

### [2026-06-06 13:05] - core_claim
- Completed the 2-bit quantized stress test with bounded/damped feedback.
- ICL-T achieved BER iter5 `0.0799`, beating the practical LS-LMMSE-PIC
  baseline at `0.0851`, and improved from its own first iteration BER `0.0821`.
- The stronger comparison to perfect-CSI BLMMSE-PIC is not yet reproduced
  (`0.0799` vs `0.0682`), so the next run narrows pretraining to the evaluated
  2-bit, 5 dB task distribution.

### [2026-06-06 13:28] - core_claim
- Completed the matched 2-bit, 5 dB pretraining run.
- ICL-T retained the scaled core claim with BER iter5 `0.0809` versus
  practical LS-LMMSE-PIC `0.0851`, but this was slightly worse than broad
  pretraining.
- Queued a larger Transformer run under broad pretraining to try closing the
  perfect-CSI BLMMSE gap.

### [2026-06-06 14:12] - core_claim
- Completed the larger 4-layer, dimension-192 broad-pretraining run.
- ICL-T achieved BER iter5 `0.0630`, improving over its own first iteration
  BER `0.0720` and beating both LS-LMMSE-PIC `0.0851` and perfect-CSI
  BLMMSE-PIC `0.0682` in the scaled 2-bit setting.
- Added an evaluation-only setting script and queued a B=4 quantization test
  using the same checkpoint to pursue `core_claim_plus`.

### [2026-06-06 14:33] - core_claim_plus
- Completed the B=4 quantization evaluation with the same trained checkpoint.
- ICL-T achieved BER iter5 `0.0161`, beating LS-LMMSE-PIC `0.0395` and
  perfect-CSI BLMMSE-PIC `0.0345`, and improved from its own first iteration
  BER `0.0240`.
- The environment now has two quantization settings with artifact-derived
  scores and constraint metrics, so `core_claim_plus` is reached.

## Stop Justification
- Stopped at `core_claim_plus` because the central Turbo-ICL claim is
  reproduced on two scaled QPSK quantization settings with independent
  baselines. Remaining paper coverage would require larger Nt=Nr=4, 16-QAM,
  LDPC, and ICL-S/SSM experiments beyond the current scaled gym.
