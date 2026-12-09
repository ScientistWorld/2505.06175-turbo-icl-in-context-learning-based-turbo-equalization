# Evaluation

## What is scored

A method is a **receiver**: a directory `checkpoints/<name>/` holding
`receiver.py` and every file it needs. The evaluator owns everything else: it
simulates the coded, quantized MIMO link, runs the channel decoder and the
equalizer-decoder (turbo) exchange, and decodes the information bits from the
receiver's soft outputs. A method never sees or writes decoded bits, reference
bits or scores.

Experiments (all 4x4 MIMO, QPSK, i.i.d. Rayleigh fading constant over a frame,
SNR 5 dB, ADC clipping range [-4, 4], 64 information bits per transmit antenna
with a rate-1/3 repetition code and a random per-antenna interleaver, five turbo
iterations, 2000 frames each):

| Experiment | ADC bits | Pilots per antenna | Weight | Primary metric |
|---|---|---|---|---|
| `qpsk4x4_snr5_adc4_p16` | 4 | 16 | 0.40 | `ber_iter1` |
| `qpsk4x4_snr5_adc2_p16` | 2 | 16 | 0.25 | `ber_iter1` |
| `qpsk4x4_snr5_adc6_p4` | 6 | 4 | 0.35 | `ber_iter5` |

Metrics (per experiment):

- `ber_iter1`: post-decoding bit error rate after the first equalizer-decoder
  pass (no decoder feedback yet). Lower is better.
- `ber_iter5`: post-decoding bit error rate after the fifth turbo iteration.
  Lower is better.
- `param_count_M`: numbers stored in the method directory, in millions, counted
  by the evaluator from the files on disk. Lower is better (size constraint).

Coefficients are in `scoring/reference.json` (BER metrics 1.0 or 0.5, size
0.05). The baselines in the score files (`lmmse_pic_ls`, `rls_lmmse_pic`,
`blmmse_pic_perfect_csi`, `map_perfect_csi`) are computed by the evaluator
itself; the last two have the true channel and noise variance, which methods
do not get.

## Receiver interface

For each experiment and turbo iteration the evaluator runs

    python receiver.py <input.npz> <output.npz>

with `checkpoints/<name>/` as the working directory. `input.npz` holds all
frames of the experiment at once:

| Key | Shape / type | Meaning |
|---|---|---|
| `z` | [F, Nr, T_P] complex64 | quantized received pilots |
| `pilots` | [F, Nt, T_P] complex64 | transmitted pilot symbols |
| `y` | [F, Nr, T] complex64 | quantized received data |
| `prior` | [F, Nt, T, M] float32 | decoder-extrinsic symbol PMFs (uniform at iteration 1) |
| `decoder_posterior` | [F, Nt, T, M] float32 | decoder a-posteriori symbol PMFs (uniform at iteration 1) |
| `constellation` | [M] complex64 | unit-energy Gray-mapped QPSK points |
| `bit_labels` | [M, log2 M] int | bit label of each point |
| `nt`, `nr`, `modulation`, `pilot_len`, `quant_bits`, `clip_min`, `clip_max` | scalars | link description |

The receiver writes `output.npz` with `pmf` [F, Nt, T, M]: its posterior PMF
of every transmitted symbol (including the prior it was given). The evaluator
converts it to bit LLRs, subtracts the prior's LLRs, decodes, and feeds the
decoder's extrinsic information back as the next `prior`. The channel matrix
and the noise variance are not provided. A receiver may keep state in its own
directory between calls.

## Rules the evaluator enforces

- **Fail closed.** If a receiver crashes, writes no or malformed output, or
  returns PMFs that are not finite, non-negative and normalized (within 1e-3),
  the method gets the worst value of every metric in every experiment
  (`ber_*` = 1.0, `param_count_M` = 1000). If the test evaluator cannot finish,
  every method on disk gets those values.
- **Sandbox.** The receiver may read and write only inside its own directory,
  the temporary input/output directory and paths outside the workspace (Python
  installation, /tmp, GPU devices). Opening any other workspace path, starting
  processes, or calling file-system functions through native code raises
  `PermissionError`. Weights must therefore live in the method directory
  (symlinks inside it are followed and counted).
- **Parameter count.** `.pt/.pth/.ckpt/.bin` (loaded with `weights_only`),
  `.npy/.npz` and `.safetensors` files count their elements (at least bytes/4);
  any other file above 64 KB counts one parameter per byte.
- **Hidden test.** `bash scripts/evaluate_test.sh` (no arguments) scores every
  directory under `checkpoints/` that holds a `receiver.py`, plus the
  baselines, on frames generated from seeds that exist only in `eval/test/`,
  and writes `scoring/scores_test.json`. `eval/test/` is unreadable while a
  receiver runs, and any change to it during a call fails the method.
- **No wall-clock limits.** Scores do not depend on run time or machine load.

## Scripts

- `bash scripts/evaluate_train.sh`: same experiments and metrics on frames with
  public seeds; writes `scoring/scores_train.json`. Use it for development.
- `bash scripts/evaluate.sh`: the same, written to `scoring/scores.json`.
- `bash scripts/baseline.sh`: baselines only.
- `bash scripts/reproduce.sh`: trains and packages the reference method, then
  runs the train and test evaluations.

## Reference context

The paper's own headline numbers (5G NR LDPC code, its own frame sizes) are
kept under `_paper_reported` in `scoring/reference.json` for context and are
not scored; the scored reference values are this gym's reproduction.
