# Evaluation

## Metrics

- **Post-decoding BER**: fraction of decoded information bits that differ from
  the transmitted information bits. Lower is better.
- **First- and final-iteration BER**: BER measured after the first and final
  equalizer-decoder exchanges. Lower final BER is the primary benefit metric.
- **Feedback gain**: first-iteration BER minus final-iteration BER. Higher is
  better because it indicates useful iterative soft feedback.
- **Parameter count**: trainable receiver parameters in millions. Lower is
  better for this constraint metric when BER is comparable.

## Reference Context

The paper reports headline quantized-MIMO results for 4-QAM at 5 dB with
4-bit quantization and for 16-QAM at 15 dB with 5-bit quantization, both with
16 pilots. Those full paper settings are recorded in `scoring/reference.json`
for context.

This gym's scored reproduction uses smaller procedural tasks that preserve the
same evaluation quantities: compare final BER, first-iteration BER, feedback
gain, and parameter count against linear soft-equalization baselines.

## Evaluation Protocol

Methods write output artifacts matching `checkpoints/*_outputs.npz`. Each
artifact must contain:

- `method`: method identifier string.
- `decoded`: integer array with shape `[turbo_iters, frames, nt, info_bits]`.
- `truth`: integer array with shape `[frames, nt, info_bits]`.
- `param_count`: one-element array containing the trainable parameter count.

Run `bash scripts/evaluate.sh` to read those artifacts and write
`scoring/scores.json`. The default scaled setting uses held-out procedurally
generated Rayleigh fading tasks with QPSK, 2 transmit and 2 receive antennas,
16 pilots, 2-bit receiver quantization, 5 dB SNR, and five turbo iterations.
Use the fixed script seeds for comparable scores.
