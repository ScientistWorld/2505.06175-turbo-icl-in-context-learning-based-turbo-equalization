# Research Direction

## Research problem

Soft equalization for coded, quantized MIMO links when the receiver knows
neither the channel nor the noise level, has only a short pilot sequence of the
current channel, and exchanges probabilistic information with a channel
decoder over several iterations.

## Allowed direction

Methods must remain soft receivers for this task: they use the current frame's
pilots and observations, output symbol posterior probabilities, and take part
in the iterative exchange with the decoder. Learned, model-based and hybrid
receivers are all in scope; so is using the decoder's soft information in any
way the interface allows.

## Allowed changes

Receiver architecture, input representation, training data and procedure
(within the synthetic task family), calibration, adaptation inside a frame, and
how the decoder's information is used, as long as the interface and the
evaluator are unchanged.

## Out of bounds

- Using the true channel, the noise variance or the transmitted data.
- Changing the channel family, SNR, quantizer, pilot budget, code or number of
  turbo iterations of the scored experiments.
- Reading or modifying evaluator files, score files or other methods while the
  receiver runs (the sandbox fails such a method).
- Tuning on hidden-test frames.
