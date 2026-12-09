# Scientist Constraints

## Evaluation setting

The experiments, frame generation, code, decoder, turbo exchange, metrics and
baselines are fixed by `eval/`. A method changes only what is inside its own
`checkpoints/<name>/` directory (and the code that produces it). Do not edit
`eval/`, `scoring/reference.json` or the score files.

## Receiver contract

- Follow the interface in `briefing/evaluation.md`: read `input.npz`, write
  `pmf` [F, Nt, T, M] to `output.npz`, once per turbo iteration.
- The receiver gets the pilots, the quantized observations and the decoder's
  soft information only. It must not use the true channel, the noise variance
  or the transmitted data, and it cannot read files outside its directory while
  it runs.
- Everything the receiver loads must be inside its directory, where the
  parameter count sees it. Packing weights in opaque formats counts one
  parameter per byte.

## Data

Training data must come from the same synthetic task family (Rayleigh MIMO
channels, Gaussian noise, the clipped uniform quantizer). Do not use external
measured channel datasets or pretrained receiver checkpoints.

## Test use

The hidden-test frames are generated inside `eval/test/` and must not be used
for training, validation or hyperparameter selection. Tune on the train-side
evaluation (`scripts/evaluate_train.sh`) or on your own simulated frames.

## Compliance checklist

- [ ] The method is a self-contained `checkpoints/<name>/` directory with `receiver.py`.
- [ ] No access to true CSI, transmitted data or evaluator internals.
- [ ] No external channel data or pretrained receiver checkpoints.
- [ ] Hidden-test frames not used for tuning.
