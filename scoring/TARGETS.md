# Evaluation Targets

## Primary: scaled_qpsk_quantized_mimo
Tests whether a soft receiver can reduce post-decoding bit errors on held-out
quantized MIMO channels.
- **Metric**: `ber_iter5` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`

## Constraint: scaled_qpsk_quantized_mimo
Tracks the model size required to obtain the BER improvement.
- **Metric**: `param_count_M` (lower is better)
- **Run**: `bash scripts/evaluate.sh`

## Feedback Target: scaled_qpsk_quantized_mimo
Tests whether iterative decoder feedback improves the decoded result rather
than leaving the first-pass detector unchanged.
- **Metric**: `turbo_ber_reduction` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Generalization Target: scaled_qpsk_quantized_mimo_b4
Tests the same held-out quantized MIMO task under 4-bit ADC resolution using
the same trained checkpoint, so improvements must generalize across the
quantization axis instead of being tied to one stress setting.
- **Metric**: `ber_iter5` (lower is better)
- **Constraint metric**: `param_count_M` (lower is better)
- **Run**: `EXPERIMENT=scaled_qpsk_quantized_mimo_b4 QUANT_BITS=4 bash scripts/evaluate_setting.sh`
