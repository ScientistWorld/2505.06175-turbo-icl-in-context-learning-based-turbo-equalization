# Progress

## What Works

- Paper analysis completed from the markdown.
- Implemented procedural MIMO/QPSK data generation with Rayleigh fading, AWGN,
  clipping and uniform quantization.
- Implemented the Turbo-ICL computational path at reduced scale: Dirichlet
  prior training prompts, causal Transformer processing, per-antenna posterior
  PMF heads, PMF-to-LLR conversion, and iterative decoder feedback.
- Implemented LMMSE-PIC baselines with pilot LS channel estimation and optional
  perfect CSI.
- Implemented artifact-based evaluation that does not import `method/`.

## Results

No compute job has completed yet. The first submitted job will train the scaled
ICL-T model, run both baselines, and write `scoring/scores.json`.

## Remaining

- Run the compute job and inspect BER values.
- If the learned method does not beat the linear baseline or does not improve
  across turbo iterations, adjust training scale/hyperparameters and resubmit.
- Optionally add 16-QAM and SSM/Mamba coverage after the core claim is stable.

## Issues

No official code release or pretrained checkpoints were found. The paper uses
synthetic data, so no dataset download is required.

## Deviations from Paper

- The paper evaluates `Nt = Nr = 4`; this scaled reproduction starts with
  `Nt = Nr = 2` to fit a first single-GPU job.
- The paper uses 5G NR LDPC; this reproduction starts with a small repetition
  code and exact soft extrinsic decoding. The turbo equalizer/decoder exchange
  remains the same type of computation, but this is a scale and code-family
  substitution that must be considered when interpreting scores.
- The paper's default ICL-T has 4 layers, dimension 256, and 16.07M parameters;
  this reproduction starts with a smaller causal Transformer so training can
  complete within the available budget.
