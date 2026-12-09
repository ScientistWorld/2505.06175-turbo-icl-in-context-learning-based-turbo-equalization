# Experiment Overview

All three experiments ask the same question at different stress points: how
few bit errors a soft receiver leaves after channel decoding, when it must
learn the current MIMO channel from a handful of pilots seen through coarse
ADCs, both on the first decoding pass and after iterating with the decoder.
Model size is tracked in each so that a gain is not bought with an unbounded
receiver.

## qpsk4x4_snr5_adc4_p16

Moderate quantization (4-bit ADCs) and a 16-symbol pilot sequence: the main
operating point. It mostly measures first-pass quality, where the receiver has
only the pilots to go on.

## qpsk4x4_snr5_adc2_p16

Very coarse quantization (2-bit ADCs) with the same pilots: checks whether the
receiver copes when the received samples are strongly distorted and
linear-Gaussian reasoning is least accurate.

## qpsk4x4_snr5_adc6_p4

Fine quantization but only 4 pilots for 4 transmit antennas, so the channel is
barely identifiable from the pilots alone. It mostly measures the result after
five decoder iterations, where information gathered from the data itself can
compensate for the short pilot sequence.
