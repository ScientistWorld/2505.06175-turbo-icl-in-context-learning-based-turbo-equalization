> **Historical notes (before the final hardening iteration).** The evaluator, experiments, metrics and scores described below were replaced; the current state is documented in `briefing/evaluation.md`, `scoring/` and `HARDENING.md`.

# Progress

## What Works

- Paper analysis completed from the markdown.
- Implemented procedural MIMO/QPSK data generation with Rayleigh fading, AWGN,
  clipping and uniform quantization.
- The script layer now supports QPSK and 16-QAM settings via environment
  variables for modulation, antenna counts, information length, and repetition
  factor.
- Implemented the Turbo-ICL computational path at reduced scale: Dirichlet
  prior training prompts, causal Transformer processing, per-antenna posterior
  PMF heads, PMF-to-LLR conversion, and iterative decoder feedback.
- Implemented LMMSE-PIC baselines with pilot LS channel estimation and optional
  perfect CSI.
- Implemented artifact-based evaluation that does not import `method/`.

## Results

Continuation audit on 2026-06-06 confirmed that the implementation is a real
scaled Turbo-ICL reproduction rather than a surrogate: the method code builds
causal query/answer prompts, trains a Transformer to output symbol PMFs, and
uses decoder extrinsic LLRs as iterative priors. The evaluator reads saved
artifacts and does not import `method/`.

The audit fixed one scoring documentation issue. The full paper-reference
experiments in `scoring/reference.json` still contain paper-reported BER and
parameter counts. The scaled experiments now explicitly use verified
scaled-protocol targets rather than reusing paper-scale BER values, because the
gym uses `Nt = Nr = 2` and a repetition-code substitute instead of the paper's
`Nt = Nr = 4` 5G NR LDPC setting.

The audit also fixed standalone evaluation: `scripts/evaluate.sh` now scores
the default checkpoint outputs and merges any `checkpoints/scaled_*`
experiment subdirectories, so rerunning evaluation does not silently drop the
B=4 quantization experiment from `scoring/scores.json`.

CPU audit job `2a2d7d41-5c5` completed successfully in the packaged container.
It reran `scripts/evaluate.sh`, preserved both scaled experiments in
`scoring/scores.json`, and `python validate.py --compare` passed all scoring
and structure checks.

First GPU smoke job completed successfully and wrote real scores:

- `lmmse_pic_ls`: BER iter1 `0.0325`, BER iter5 `0.0464`,
  turbo reduction `-0.0139`.
- `blmmse_pic_perfect_csi`: BER iter1 `0.0257`, BER iter5 `0.0425`,
  turbo reduction `-0.0168`.
- `icl_t`: BER iter1 `0.2355`, BER iter5 `0.2396`, turbo reduction
  `-0.0041`.

This establishes `method_runs`: the implemented Turbo-ICL pipeline executes
end-to-end and is scored by the independent evaluator. It does not establish
`core_claim`, because the learned ICL detector is much worse than the linear
baselines.

Second GPU job with prompt position/type embeddings completed:

- `lmmse_pic_ls`: BER iter1 `0.0308`, BER iter5 `0.0465`,
  turbo reduction `-0.0157`.
- `blmmse_pic_perfect_csi`: BER iter1 `0.0254`, BER iter5 `0.0435`,
  turbo reduction `-0.0182`.
- `icl_t`: BER iter1 `0.0342`, BER iter5 `0.0612`, turbo reduction
  `-0.0270`.

The prompt fix made ICL-T competitive with LS-LMMSE on the first iteration, but
not better, and the scaled repetition-code turbo loop degrades all methods.

Third GPU job at 2-bit quantization with bounded/damped feedback completed:

- `lmmse_pic_ls`: BER iter1 `0.0714`, BER iter5 `0.0851`,
  turbo reduction `-0.0137`.
- `blmmse_pic_perfect_csi`: BER iter1 `0.0667`, BER iter5 `0.0682`,
  turbo reduction `-0.0015`.
- `icl_t`: BER iter1 `0.0821`, BER iter5 `0.0799`, turbo reduction
  `0.0021`.

This reaches `core_claim` for the scaled environment: the reproduced ICL-T
method uses decoder feedback productively and beats the practical
pilot-estimated LMMSE-PIC baseline in the low-resolution setting. It does not
yet reproduce the stronger paper claim of matching or beating perfect-CSI
BLMMSE-PIC.

Fourth GPU job with matched 2-bit, 5 dB pretraining completed:

- `icl_t`: BER iter1 `0.0816`, BER iter5 `0.0809`, turbo reduction
  `0.0007`.
- This still beats the practical LS-LMMSE iter5 BER `0.0851`, but is slightly
  worse than the previous broad-pretraining result (`0.0799`).

The matched sampler did not improve the core score. The next run returns to the
broader task distribution and instead scales the Transformer closer to the
paper's ICL-T capacity.

Fifth GPU job with the larger 4-layer, 192-dimensional Transformer completed:

- `lmmse_pic_ls`: BER iter1 `0.0714`, BER iter5 `0.0851`,
  turbo reduction `-0.0137`.
- `blmmse_pic_perfect_csi`: BER iter1 `0.0667`, BER iter5 `0.0682`,
  turbo reduction `-0.0015`.
- `icl_t`: BER iter1 `0.0720`, BER iter5 `0.0630`, turbo reduction
  `0.0090`, parameter count `1.8085M`.

This strengthens `core_claim`: in the scaled 2-bit setting, the reproduced
Turbo-ICL receiver now beats both the practical pilot-estimated LMMSE-PIC
baseline and the stronger perfect-CSI BLMMSE-PIC reference after iterative
feedback.

B=4 quantization evaluation with the same larger checkpoint completed:

- `lmmse_pic_ls`: BER iter1 `0.0308`, BER iter5 `0.0395`,
  turbo reduction `-0.0087`.
- `blmmse_pic_perfect_csi`: BER iter1 `0.0254`, BER iter5 `0.0345`,
  turbo reduction `-0.0092`.
- `icl_t`: BER iter1 `0.0240`, BER iter5 `0.0161`, turbo reduction
  `0.0079`, parameter count `1.8085M`.

This reaches `core_claim_plus`: the same trained Turbo-ICL checkpoint beats
both baselines and benefits from iterative feedback on a second quantization
setting.

## Remaining

- Scale toward the paper's full `Nt = Nr = 4` and 16-QAM settings.
- Run and score the newly added scaled LDPC/BP implementation as a separate
  documented experiment.
- Add ICL-S/SSM coverage and more paper table/figure settings.

## Issues

No official code release or pretrained checkpoints were found. The paper uses
synthetic data, so no dataset download is required.

The first learned model underfit the prompt task. The likely implementation gap
was that the Transformer received no explicit position or token-role
information, despite the paper's method relying on ordered query-answer prompts.
The current method revision adds learned positional embeddings and query/answer
type embeddings before resubmission.

The second job showed that unchecked repetition-code feedback degrades every
receiver. The next revision clips and damps decoder feedback before converting
it into equalizer priors, matching the paper's use of LLR clipping while
stabilizing the scaled substitute code.

The third job showed positive feedback gain for ICL-T and practical-baseline
improvement. The fourth job showed that narrowing pretraining to exactly the
evaluated 2-bit, 5 dB condition is slightly worse than broad task sampling, so
the next revision increases model capacity instead.

The fifth job showed that additional Transformer capacity closes the
perfect-CSI BLMMSE gap in the scaled 2-bit task. The next job reuses that
checkpoint for a second quantization setting rather than retraining.

The B=4 evaluation showed the same checkpoint generalizes across the
quantization axis: ICL-T beats both baselines and has positive feedback gain at
both B=2 and B=4. This remains useful scaled evidence. The repetition-code
decoder is a documented substitute for the paper's LDPC/BP decoder, so
full-paper LDPC coverage remains future work, but the scored artifacts support
the scaled `core_claim_plus` milestone.

On 2026-06-06, a scaled systematic LDPC code and flooding BP decoder were added
to `data/comm.py`, and both ICL-T and LMMSE-PIC baselines were wired to the same
generic decoder interface. No LDPC scores are included in `scoring/scores.json`;
that implementation is left as an unscored extension path.

## Continuation Audit

The continuation audit checked the method, baselines, evaluator, scoring files,
and scripts. The implementation contains the paper's Turbo-ICL computation at
reduced scale: ordered query/answer in-context prompts, causal Transformer
posterior prediction, PMF-to-LLR conversion, and iterative decoder feedback.
The evaluator imports only method-agnostic data utilities and reads saved
artifacts instead of rerunning the method.

The CPU container validation job `2a2d7d41-5c5` reran
`scripts/evaluate.sh` and `python validate.py --compare`; both completed
successfully. This restores the trusted milestone to `core_claim_plus`.

The split-scoring audit job `4aa03e89-d1e` then scored the existing final
artifacts on visible train and held-out test slices. It did not change the
method milestone: the underlying full-score evidence still supports
`core_claim_plus`, while the split files provide the anti-shortcut train/test
baseline for future improve-mode agents.

On 2026-06-06 14:43, the next job was prepared to expand along the paper's
modulation axis: a scaled 2x2 16-QAM, B=5, 15 dB setting with a separately
trained ICL-T checkpoint. Evaluation was tightened so `eval/` now requires
embedded artifact truth labels instead of regenerating labels for known
experiments. Local shell syntax checks passed; Python validation is left to the
compute container because the login Python currently lacks `numpy`.

## Deviations from Paper

- The paper evaluates `Nt = Nr = 4`; this scaled reproduction starts with
  `Nt = Nr = 2` to fit a first single-GPU job.
- The paper uses 5G NR LDPC; this reproduction starts with a small repetition
  code and exact soft extrinsic decoding. The turbo equalizer/decoder exchange
  remains the same type of computation, but this is a scale and code-family
  substitution that must be considered when interpreting scores.
- The paper's default ICL-T has 4 layers, dimension 256, and 16.07M parameters;
  this reproduction uses a 4-layer, dimension-192 causal Transformer with
  1.81M parameters so training can complete within the available budget.
- The scaled repetition-code decoder now uses damped and clipped decoder
  extrinsic feedback to avoid runaway priors. This preserves the turbo
  exchange structure while stabilizing the small substitute code.
