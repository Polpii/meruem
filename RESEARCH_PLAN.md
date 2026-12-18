# Research plan

## 1. Context

The companion study (*How Much Reality Does Self-Improvement Need?*, RSI repo) runs a self-improvement loop on
pretrained open models: each generation samples 8 solutions to 256 fresh procedural problems, accepts some, and
fine-tunes on them. A fraction *g* of accept/reject decisions is made by the ground truth; the rest by the model's
own majority vote over *k* separate samples. It asks how much *g* is needed, how much vote compute can replace it
(H2), and whether a mechanistic law fitted on one model family predicts others (H3, T5). Its state variable is the
per-problem answer distribution at generation 0.

That study can only *observe* the generation-0 distribution of models it did not train. This project *sets* it.

## 2. Questions

- **Q1 (prior → need for reality).** Holding the model and the task fixed, how does *g\** (the smallest dose giving
  sustained progress) depend on where the correct answer sits in the base distribution: mode, minority, or absent?
- **Q2 (scale → autonomy).** With identical data and recipe, does *g\** shrink as the model grows?
- **Q3 (law transfer).** Does the T5 law, given only the measured generation-0 distribution, predict the trajectories
  of models whose priors we manipulated? This is a stress test of T5 on a population it was not fitted on.

## 3. Design

**Tasks.** `multt`, `sp` and `kk` from the RSI harness, same generators, same prompts (parity tested).

**Misconceptions** (`rllm/tasks.py`). Systematic, realistic, deterministic given the problem:
- `multt`: the table fact 7 x 8 = 54 (both orders); triggered when the operands contain a 7 and an 8 across them.
- `sp`: "a tentative distance, once written, is final" (Dijkstra without relaxation); triggered when this changes
  the answer.
- `kk`: "at least one of A and B is a knave" read as "exactly one of them" (inclusive / exclusive or); triggered when
  this reading admits an assignment and it differs from the truth (4% of problems with 3 people, 7% with 4, 10%
  with 5).

A fraction *q* of pretraining solutions of triggered problems apply the misconception; the rest are correct.
Untriggered problems are always solved correctly, and serve as a within-model control.

**Prior grid.** *q* in {0, 0.3, 0.7, 1.0}. Predicted regimes in section 5.

**Scale ladder** (provisional; final sizes fixed after the M2 throughput measurement):

| name | d_model | layers | heads / kv | non-embedding params |
|---|---|---|---|---|
| xs | 256 | 6 | 4 / 2 | ~4M |
| s | 512 | 8 | 8 / 4 | ~22M |
| m | 768 | 12 | 12 / 4 | ~75M |
| l | 1024 | 20 | 16 / 4 | ~220M |
| xl | 1536 | 24 | 16 / 4 | ~600M (GPU campaign) |

**Corpus.** Web text (FineWeb-edu) + procedural worked solutions, mixture declared per run in the corpus manifest.
Pretraining problems come only from hash partition 5; probes use partition 7; the RSI study uses partitions 1-4.

**Loop.** Exported models run in the unchanged RSI harness (`rsig.loop`): same vote, same acceptance rule, same
LoRA, same metrics. Two small harness changes are needed and will be logged in the RSI CHANGELOG before they are
made: load a local model directory, and a run kind `R` with its own seed range and partition 6.

## 4. Milestones and acceptance criteria

| # | Milestone | Done when |
|---|---|---|
| M0 | Stack and tests | tokenizer, model, sampler, trainer, export, probe; HF parity tests pass |
| M1 | Feasibility | a small model pretrained on procedural data reaches non-trivial accuracy on `multt` and the probe shows the misconception mass tracking *q* on triggered problems |
| M2 | Credible LM | a GPT-2-small-shaped model on FineWeb-Edu: bits per byte and HellaSwag acc_norm reported against GPT-2 124M (about 0.29-0.30) at a stated token budget; a short Mac run first validates the pipeline (R13) |
| M3 | Prior grid | for each *q*, probe distributions measured (mass on correct, mass on bug, mode) with intervals; the realised dose is reported against the intended one |
| M4 | Loop runs | g x k grid in the RSI harness on the prior grid and the scale ladder, predictions committed first |
| M5 | Write-up | technical report + blog post; one figure: *g\** vs prior and scale, with the T5 prediction overlaid |

## 5. Predictions to commit before M4 (drafts; frozen in PREDICTIONS.md before any loop run)

- *q* = 0.7, *g* = 0 (vote only): accuracy on triggered problems falls toward 0 (the vote amplifies the wrong mode);
  untriggered problems unaffected. Direct causal test of P-maj.
- *q* = 0.7, *g* > 0: triggered problems recover; this is where the marginal value of *g* is largest. Test of P-cov.
- *q* = 1.0: no *g* rescues triggered problems by filtering (no correct sample to accept). Coverage boundary.
- *q* = 0.3: vote alone suffices on triggered problems (the mode is already right).

## 6. Rigor

Light version of the RSI rules: predictions committed to git before the runs that test them; every run writes its
full config and data manifest; reported verdicts include failures; no reuse of RSI partitions, seed ranges or sealed
sets (B, S are never touched).
