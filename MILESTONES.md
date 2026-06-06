# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-06 14:20] - core_claim_plus
- Continuation audit verified that the method code implements the paper's Turbo-ICL computation at scaled size rather than a generic surrogate.
- Confirmed evaluation separation: `eval/` reads saved method/baseline artifacts and does not import `method/`.
- Fixed the scaled-experiment reference descriptions and targets so paper-scale BER values are not used as numeric targets for the reduced `Nt = Nr = 2` repetition-code gym.
- CPU job `2a2d7d41-5c5` verified that standalone evaluation preserves both scaled experiments and that validation passes in the packaged container.

### [2026-06-06 14:06] - core_claim_plus
- Implemented the paper's actual Turbo-ICL computation at scaled size: causal prompt-based soft equalization, symbol posterior PMFs, extrinsic LLR exchange, and decoder-feedback prompt augmentation.
- Verified the method on held-out quantized MIMO frames with independent artifact-based evaluation.
- Reproduced the core claim on two quantization settings: the same ICL-T checkpoint beats both LS LMMSE-PIC and perfect-CSI BLMMSE-PIC after turbo iterations at B=2 and B=4, while reporting model size as a constraint metric.

## Stop Justification
- Completed at milestone `core_claim_plus`. Remaining paper-scale expansions would require a closer LDPC stack, larger `Nt = Nr = 4`/16-QAM runs, and the SSM variant; the packaged environment already supports the central benchmark and reusable scoring.
