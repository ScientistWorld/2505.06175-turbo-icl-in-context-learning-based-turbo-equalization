# Evaluation Targets

## Primary Target: scaled_qpsk_quantized_mimo

Reduce final post-decoding BER on held-out quantized MIMO frames.

- **Metric**: `ber_iter5` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`

## Feedback Target: scaled_qpsk_quantized_mimo

Improve decoded BER across equalizer-decoder iterations rather than leaving the
first-pass result unchanged.

- **Metric**: `turbo_ber_reduction` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint Target: scaled_qpsk_quantized_mimo

Track the trainable parameter budget required to obtain the BER improvement.

- **Metric**: `param_count_M` (lower is better)
- **Run**: `bash scripts/evaluate.sh`

## Generalization Target: scaled_qpsk_quantized_mimo_b4

Maintain low final BER at a higher ADC resolution under the same channel size,
pilot budget, coding setup, and seed.

- **Metric**: `ber_iter5` (lower is better)
- **Constraint metric**: `param_count_M` (lower is better)
- **Run**: `EXPERIMENT=scaled_qpsk_quantized_mimo_b4 QUANT_BITS=4 bash scripts/evaluate_setting.sh`
