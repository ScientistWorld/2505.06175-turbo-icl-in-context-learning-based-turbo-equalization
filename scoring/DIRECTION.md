# Research Direction

## Research Problem

The benchmark concerns soft equalization for coded quantized MIMO links when
the receiver has only limited pilot observations of the current channel and
must exchange probabilistic information with a decoder.

## Allowed Direction

Work should remain within adaptive soft receivers for the provided coded MIMO
task. A valid method must use the current frame's observations, produce soft
symbol or bit probabilities, and participate in the iterative exchange with the
decoder.

## Allowed Changes

Scientists may change the receiver architecture, input representation,
calibration, adaptation procedure, and feedback schedule, as long as the
evaluation setting and output contract remain fixed.

## Out of Bounds

- Replacing the task with hard-decision uncoded detection.
- Using perfect CSI for the main receiver unless evaluating a separately
  labeled perfect-CSI baseline.
- Reporting a receiver that ignores pilot observations or decoder feedback
  while claiming to improve the same iterative soft-equalization result.
- Beating the score by changing the evaluation channel family, SNR, quantizer,
  pilot budget, or code without adding a separate documented experiment.
