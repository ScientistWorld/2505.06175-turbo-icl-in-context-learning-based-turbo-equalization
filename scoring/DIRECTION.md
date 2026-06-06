# Research Direction

## Research Problem
The benchmark concerns soft equalization for coded quantized MIMO links when
the receiver has only limited pilot observations of the current channel and
must exchange probabilistic information with a decoder.

## Core Contribution
Work should stay within adaptive, context-conditioned soft receivers that infer
symbol posterior distributions from the current link context and decoder
feedback. The central question is how to make this soft, iterative adaptation
more reliable under quantization and limited pilots.

## Approach Scope
Allowed changes include different sequence backbones, tokenization schemes,
prior-feedback encodings, training curricula, loss weighting, calibration, and
decoder-feedback schedules, as long as the receiver still produces soft symbol
or bit probabilities from per-frame context.

## Out of Bounds
- Replacing the task with hard-decision uncoded detection.
- Using perfect CSI for the proposed learned receiver unless evaluating a
  separately labeled perfect-CSI baseline.
- Training a receiver that ignores pilot context or decoder feedback while
  claiming to improve the same iterative soft-equalization result.
- Beating the score by changing the evaluation channel family, SNR, quantizer,
  pilot budget, or code without adding a separate documented experiment.
