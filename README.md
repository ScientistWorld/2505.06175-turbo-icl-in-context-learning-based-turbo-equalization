# Turbo-ICL: In-Context Learning-Based Turbo Equalization

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.06175"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.06175-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.06175](https://arxiv.org/abs/2505.06175) |
|:---|:---|
| **Domain** | Wireless communications / neural receivers |
| **TL;DR** | The paper trains causal sequence models to act as soft MIMO |

## Summary

Turbo-ICL addresses coded MIMO reception under unknown Rayleigh fading and
quantized receiver front ends. The receiver frames equalization as an
in-context prediction problem: pilot input-output examples define the current
channel task, and decoder feedback is appended as a prior probability vector.
Transformer and Mamba-style variants output symbol posterior distributions that
can be converted to LLRs and iterated with a soft decoder. The paper reports
lower BER than practical RLS-LMMSE-PIC baselines, especially under coarse
quantization and 16-QAM.

## Problem

How can a receiver recover coded MIMO data streams when the channel is unknown,
the receiver front end is quantized, and the equalizer must exchange soft
information with an error-correcting decoder?

## The paper's method

Turbo-ICL introduces a soft in-context-learning equalizer for coded MIMO
systems. It estimates posterior symbol distributions from pilot examples and
decoder feedback without explicit channel state estimation.

## Key results of the paper

- In 4-QAM at 5 dB, 4-bit quantization, and 16 pilots, the paper reports BER
- In 16-QAM at 15 dB, 5-bit quantization, and 16 pilots, the paper reports
- The paper reports that decoder feedback improves BER over turbo iterations

## Run it

```bash
pip install sciworld
sw research 2505.06175 --mode innovate --agent claude-code
sw evaluate 2505.06175
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

