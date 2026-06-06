# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

- **Post-decoding BER**: fraction of decoded information bits that differ from
  the transmitted information bits. Lower is better.
- **BER after turbo iterations**: BER measured after the first and final
  equalizer-decoder exchange. A reduction across iterations indicates useful
  soft feedback. Lower final BER and higher BER reduction are better.
- **Parameter count**: trainable model parameters in millions. Lower is better
  for this constraint metric when BER is comparable.

## Baselines and Targets

The paper reports that, in 4-QAM at 5 dB with 4-bit quantization and 16 pilots,
the proposed soft equalizers reach BER below `5e-4` after the first turbo
iteration, while the practical RLS-LMMSE-PIC baseline is about `4e-3`. In
16-QAM at 15 dB with 5-bit quantization and 16 pilots, the proposed equalizers
are about `5e-3`, while RLS-LMMSE-PIC is about `2e-2`.

This scaled gym evaluates the same kind of target on smaller QPSK quantized
MIMO frames: compare final BER, first-iteration BER, turbo BER reduction, and
parameter count for a learned soft receiver and model-based linear baselines.

## Evaluation Protocol

Run methods to write `checkpoints/*_outputs.npz`, then run
`bash scripts/evaluate.sh`. Evaluation code reads only those output artifacts
and writes `scoring/scores.json`.

The default scaled setting uses held-out procedurally generated Rayleigh fading
tasks with QPSK, 2 transmit and 2 receive antennas, 16 pilots, 2-bit receiver
quantization, 5 dB SNR, and five turbo iterations. Use the fixed script seeds
for comparable scores.
