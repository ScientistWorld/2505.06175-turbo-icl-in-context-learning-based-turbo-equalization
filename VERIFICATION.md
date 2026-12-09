> **Historical notes (before the final hardening iteration).** The evaluator, experiments, metrics and scores described below were replaced; the current state is documented in `briefing/evaluation.md`, `scoring/` and `HARDENING.md`.

# Verification Report

## Initial Assessment

The workspace had real scored artifacts for two scaled quantized-MIMO
experiments, but the administrative state had drifted after a conservative
LDPC follow-up preparation: `MILESTONES.md` and `action.yaml` were set back to
`method_runs` even though the validated scored gym still supported the previous
`core_claim_plus` milestone.

The `core_claim_plus` milestone is justified for the documented scaled setting:
the implementation contains the paper's soft iterative equalization computation
at reduced scale, the evaluator reads method artifacts independently, and the
scored receiver beats both linear baselines on two quantization settings while
showing positive feedback gain.

## Issues Found

- **Minor**: `MILESTONES.md`, `CHECKLIST.md`, `PROGRESS.md`, and `action.yaml`
  reflected a pending LDPC/BP extension rather than the validated scored gym.
- **Minor**: `scripts/run.sh` was left pointing at that unsubmitted LDPC/BP
  extension job instead of the final lightweight validation action.
- **Cosmetic**: `scoring/EXPERIMENTS.md` mentioned the paper in a
  method-agnostic experiment description.
- **Minor**: `validate.py --compare` reports heuristic warnings for
  `eval/train/evaluate.py` and `eval/test/evaluate.py` because they use a
  deterministic RNG to split frame indices. Manual inspection confirms those
  evaluators read output artifacts and do not rerun or import the method.

## Fixes Applied

- Restored `MILESTONES.md`, `CHECKLIST.md`, `PROGRESS.md`, and `action.yaml`
  to the validated `core_claim_plus` state.
- Restored `scripts/run.sh` to lightweight scoring and validation commands.
- Removed the paper reference from the method-agnostic experiment overview.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the included method, baselines, and artifacts; from-scratch agents can use the
problem definition, data generator, evaluator, and scoring guidance without
seeing implementation details in the method-agnostic files.

Verification passed with `python validate.py --compare` on the login shell:
JSON validity, score/reference consistency, train/test method-key alignment,
method/eval import separation, and absence of `shared/` references all passed.
The remaining warnings are the train/test split false positives described
above. A direct `bash scripts/run.sh` check on the login Python stopped before
evaluation because that host interpreter lacks `numpy`; `environment/setup.sh`
installs `numpy` and `torch`, and prior packaged-container validation in
`PROGRESS.md` completed the evaluation path successfully.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled synthetic setting with a repetition-code substitute
  instead of the paper's full LDPC and 4x4 MIMO setup.
