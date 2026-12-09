# Evaluation Targets

All targets are measured by `bash scripts/evaluate_test.sh` (hidden test,
written to `scoring/scores_test.json`); `bash scripts/evaluate_train.sh`
measures the same quantities on public frames. Every experiment is 4x4 MIMO,
QPSK, SNR 5 dB, five turbo iterations, 2000 frames. Reference values are the
reproduced method's hidden-test scores in `scoring/reference.json`.

## Primary target: `qpsk4x4_snr5_adc4_p16` (weight 0.40)

4-bit ADCs, 16 pilots per antenna.

- **Benefit**: `ber_iter1` (coefficient 1.0, lower is better), `ber_iter5` (0.5)
- **Constraint**: `param_count_M` (0.05, lower is better)

## Low-resolution target: `qpsk4x4_snr5_adc2_p16` (weight 0.25)

2-bit ADCs, 16 pilots per antenna.

- **Benefit**: `ber_iter1` (1.0), `ber_iter5` (0.5)
- **Constraint**: `param_count_M` (0.05)

## Short-pilot target: `qpsk4x4_snr5_adc6_p4` (weight 0.35)

6-bit ADCs, 4 pilots per antenna.

- **Benefit**: `ber_iter5` (1.0), `ber_iter1` (0.5)
- **Constraint**: `param_count_M` (0.05)

## Context rows (not methods)

`lmmse_pic_ls` and `rls_lmmse_pic` are practical receivers from the pilots;
`blmmse_pic_perfect_csi` and `map_perfect_csi` know the true channel and noise
variance and mark how much room is left. A failed or missing method scores
`ber_* = 1.0` and `param_count_M = 1000` everywhere.
