# Overview

- **Paper ID:** 2505.06175
- **Title:** Turbo-ICL: In-Context Learning-Based Turbo Equalization
- **Domain:** Wireless communications / neural receivers
- **TL;DR:** The paper trains causal sequence models to act as soft MIMO
  equalizers from pilot context and decoder feedback, enabling turbo decoding
  without explicit channel estimation.

## Short Summary

Turbo-ICL addresses coded MIMO reception under unknown Rayleigh fading and
quantized receiver front ends. The receiver frames equalization as an
in-context prediction problem: pilot input-output examples define the current
channel task, and decoder feedback is appended as a prior probability vector.
Transformer and Mamba-style variants output symbol posterior distributions that
can be converted to LLRs and iterated with a soft decoder. The paper reports
lower BER than practical RLS-LMMSE-PIC baselines, especially under coarse
quantization and 16-QAM.

## Key Results

- In 4-QAM at 5 dB, 4-bit quantization, and 16 pilots, the paper reports BER
  below `5e-4` versus `4e-3` for RLS-LMMSE-PIC after the first turbo iteration.
- In 16-QAM at 15 dB, 5-bit quantization, and 16 pilots, the paper reports
  about `5e-3` BER versus `2e-2` for RLS-LMMSE-PIC.
- The paper reports that decoder feedback improves BER over turbo iterations
  and that the SSM variant achieves comparable BER with at most half the
  Transformer parameters in some settings.
