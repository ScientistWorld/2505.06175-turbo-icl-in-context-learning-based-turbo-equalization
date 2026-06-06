# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus` and had real scored artifacts for two
scaled quantized-MIMO experiments. The claimed milestone is justified: the
implemented method is the paper's soft iterative equalization procedure at
reduced scale, and the reproduced receiver beats both linear baselines on the
two scored settings while showing positive feedback gain.

## Issues Found

- **Minor**: Method-agnostic briefing and scoring guidance contained template
  text and a few solution-oriented phrases.
- **Minor**: The two reproduced experiments had equal reference weights, which
  made the auxiliary B=4 setting count as much as the primary low-resolution
  setting after renormalization.
- **Minor**: `data/comm.py` used the paper method name in a method-agnostic
  data module docstring.
- **Minor**: `scripts/run.sh` was left pointing at an uncompleted 16-QAM
  expansion job instead of a clean final validation action.

## Fixes Applied

- Rewrote `briefing/problem.md`, `briefing/evaluation.md`,
  `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`,
  `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to remove method leaks
  and clarify the gym contract.
- Adjusted reproduced experiment weights in `scoring/reference.json` so the
  primary setting renormalizes to two-thirds of the scored weight and the B=4
  generalization setting to one-third.
- Removed the method name from the method-agnostic data module docstring.
- Restored `scripts/run.sh` to lightweight scoring and validation commands.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the included method, baselines, and artifacts; from-scratch agents can use the
problem definition, data generator, evaluator, and scoring guidance without
seeing implementation details in the method-agnostic files.

Static verification passed for shell syntax, JSON validity, score/reference
consistency, train/test method-key alignment, method/eval import separation,
and absence of `shared/` references. I could not rerun `validate.py --compare`
on this login shell because `apptainer` is unavailable and the host Python
lacks `numpy`; prior progress records show successful container validation.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled synthetic setting with a repetition-code substitute
  instead of the paper's full LDPC and 4x4 MIMO setup.
