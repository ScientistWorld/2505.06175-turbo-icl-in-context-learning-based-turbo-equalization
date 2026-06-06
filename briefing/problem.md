# Problem Definition

## Research Question

How can a receiver recover coded MIMO data streams when the channel is unknown,
the receiver front end is quantized, and the equalizer must exchange soft
information with an error-correcting decoder?

## System Setting

Each frame contains pilot transmissions followed by coded data symbols over a
quasi-static Rayleigh fading MIMO channel. The receiver observes quantized noisy
complex samples and must infer the transmitted information bits. Evaluation
uses fixed procedural channel generation so that different receivers are tested
on the same family of held-out tasks.

## Why It Matters

Reliable soft equalization is necessary for coded wireless systems, but common
receivers depend on accurate channel estimates and linear-Gaussian assumptions
that can break under coarse quantization and hardware distortion.

## Success Criteria

A successful receiver should produce calibrated symbol or bit probabilities,
support iterative decoder feedback, maintain low post-decoding BER on held-out
Rayleigh fading channels, and avoid relying on explicit test-channel state
information unless the baseline condition grants it.
