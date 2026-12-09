# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-06 00:00] - method_runs
- Implemented and ran the Turbo-ICL pipeline at reduced scale: causal query/answer prompt processing, soft symbol posterior heads, PMF-to-LLR conversion, and iterative decoder feedback.
- Confirmed the method and LMMSE-PIC baselines execute end-to-end and write artifacts consumed by the independent evaluator.

### [2026-06-06 00:00] - core_claim
- Trained a larger causal Transformer ICL equalizer on procedural quantized MIMO tasks.
- On the scaled 2-bit QPSK MIMO setting, ICL-T reached BER iter5 `0.062988`, beating both LS LMMSE-PIC (`0.085114`) and perfect-CSI BLMMSE-PIC (`0.068207`) while showing positive turbo feedback gain.

### [2026-06-06 00:00] - core_claim_plus
- Reused the same trained checkpoint on the B=4 quantization setting.
- ICL-T reached BER iter5 `0.016083`, beating LS LMMSE-PIC (`0.039490`) and perfect-CSI BLMMSE-PIC (`0.034546`) with positive turbo feedback gain.

### [2026-06-06 14:23] - core_claim_plus
- Continuation audit confirmed the implementation is a scaled Turbo-ICL reproduction rather than a surrogate.
- CPU container validation job `2a2d7d41-5c5` reran artifact-based evaluation and `validate.py --compare` successfully.

### [2026-06-06 14:55] - core_claim_plus
- Final verification tightened method-agnostic documentation, scoring weights, and the final validation job script.
- Static checks confirmed clean score/reference alignment, train/test method-key alignment, import separation, and no `shared/` references.

### [2026-06-06 14:56] - core_claim_plus
- Final verification kept the validated scored benchmark at `core_claim_plus` and treated the newer LDPC/BP implementation as an unscored future extension.
- The trusted gym scores remain the two artifact-backed scaled QPSK quantized-MIMO experiments that passed `validate.py --compare`.

### [2026-12-09 23:30] - core_claim_plus
- Final hardening iteration (see `HARDENING.md`): the gym now scores receivers through a fixed evaluator with hidden-test truth, fixed baselines and operating points, a receiver sandbox and fail-closed scoring.
- Reference retrained at the paper's settings (4x4, Table I size, 400k steps). On the hidden test it beats RLS-LMMSE-PIC and LMMSE-PIC at the first turbo iteration in all three experiments (4-bit/16 pilots: 0.0044 vs 0.0140), and at the fifth iteration with 4 pilots (0.0304 vs 0.0353). Data-aided RLS is better at the fifth iteration with 16 pilots, and a Bayesian brute-force MAP receiver outranks the reference; both are reported in `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
