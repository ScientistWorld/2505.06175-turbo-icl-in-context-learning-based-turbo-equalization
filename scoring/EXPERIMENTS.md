# Experiment Overview

## scaled_qpsk_quantized_mimo
Tests whether the reproduced receiver lowers decoded bit error rates in a
low-resolution quantized MIMO link with limited pilots, and whether bounded
soft feedback improves the result over multiple equalizer-decoder iterations.
The experiment also records model size so improvements are not judged only by
error rate.

## scaled_qpsk_quantized_mimo_b4
Tests the same decoded bit-error objective at a higher ADC resolution while
keeping the channel size, pilot budget, coding setup, and trained checkpoint
fixed. This checks whether the receiver's gains are tied only to the hardest
2-bit stress test or also appear along the quantization axis studied by the
paper.
