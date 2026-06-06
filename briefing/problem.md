# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

How can a receiver recover coded MIMO data streams when the channel is unknown,
the receiver front end is quantized, and the equalizer must exchange soft
information with an error-correcting decoder?

## Why It Matters

Reliable soft equalization is necessary for coded wireless systems, but
traditional receivers depend on accurate channel estimates and linear-Gaussian
assumptions that can break under coarse quantization and hardware distortion.

## Success Criteria

A successful system should produce calibrated symbol or bit probabilities,
support iterative decoder feedback, maintain low post-decoding BER on held-out
Rayleigh fading channels, and avoid relying on explicit test-channel state
information unless the baseline condition grants it.
