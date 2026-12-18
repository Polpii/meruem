# Committed predictions

A prediction counts only if it is committed here **before** the run that tests it (the commit hash is the
timestamp). Each entry: the run it concerns, the predicted value or direction, what would contradict it, and later
the verdict as observed (including failed or unscorable runs).

## PR1 — M2 Mac run (`configs/m2/train_m2_mac.json`), written 2026-10-12, before any step of that run

Status: exploratory (it validates the instrument; no claim of the study rests on it).
Measured on the final checkpoint (step 1000, 0.52B tokens, 88M parameters).

| Id | Quantity and protocol | Prediction | Contradicted if |
|---|---|---|---|
| PR1a | HellaSwag acc_norm, full validation set (10,042), `python -m rllm.hellaswag` | between 0.26 and 0.30 | below 0.26 (the stack or the data is wrong) or above 0.30 (better than GPT-2 124M after 20 times fewer tokens: suspicious) |
| PR1b | FineWeb-Edu validation bits per byte (`val_bpb/fineweb`, final evaluation) | between 1.00 and 1.30 | outside this range |
| PR1c | Realised misconception dose: probe `multt` difficulty 6, triggered problems only, 200 problems x 32 samples, T = 1, seed 0, partition 7. Ratio = mean p(bug answer) / (mean p(bug) + mean p(correct)) | at least 0.55, i.e. closer to the injected q = 0.7 than the 4M smoke model (0.47) | below 0.50: the model does not absorb the dose, and the procedural share or the dose must be rethought before M3 |
| PR1d | Causal effect of the misconception: same probe, greedy accuracy on triggered minus untriggered problems (200 each) | at least 0.20 lower on triggered problems | a gap below 0.10 |
| PR1e | `sp` is learned: probe `sp` difficulty 5, untriggered problems, greedy accuracy | at least 0.40 (the 4M smoke model: 0.15) | below 0.25 |

Verdict (2026-10-14, final checkpoint, step 1000; files in `~/rllm_data/m2_eval` on the Mac):

| Id | Observed | Verdict |
|---|---|---|
| PR1a | HellaSwag acc_norm 0.2599 (acc 0.2667), 10,042 examples | **contradicted, narrowly**: just below the 0.26 floor. Above chance (0.25) but weaker than predicted |
| PR1b | FineWeb-Edu val bpb 1.168 (loss 3.427 nats/token) | holds |
| PR1c | mean p(bug) 0.478, mean p(correct) 0.172, ratio 0.74 | holds (the 4M smoke model: 0.47) |
| PR1d | greedy accuracy 0.045 triggered vs 0.920 untriggered, gap 0.875 | holds |
| PR1e | `sp` d5 untriggered greedy accuracy 0.88 | holds |

Also measured (not predicted): on triggered `multt` problems the correct answer is in the 32-sample support for 88%
of the problems whose majority answer is wrong (pass@32 0.915, maj@32 0.035). This is the regime the study cares
about: a wrong mode with the right answer still reachable.

## PR2 — M3 (Meruem-220M, `configs/m3/train_m3_220m.json`), written 2026-10-15 after training finished, BEFORE any evaluation

Status: exploratory (validates the scaled instrument). Final checkpoint, step 8,000, 4.2B tokens, 238M parameters.
Already known when writing (training log, not an evaluation): FineWeb-Edu validation 0.951 bits per byte.

| Id | Quantity and protocol | Prediction | Contradicted if |
|---|---|---|---|
| PR2a | HellaSwag acc_norm, full validation set | between 0.28 and 0.33 (M2: 0.260) | below 0.27 or above 0.34 |
| PR2b | Realised dose: probe `multt` d6, triggered, 200 x 32 samples, T = 1 (as PR1c) | ratio at least 0.55 | below 0.50 |
| PR2c | Greedy accuracy, triggered minus untriggered `multt` d6 (200 each) | at least 0.20 lower on triggered | gap below 0.10 |
| PR2d | `sp` d5 untriggered greedy accuracy | at least 0.85 (M2: 0.88) | below 0.75 |

Verdict PR2 (2026-10-15, final checkpoint; files in `runs/m3_220m/eval` on the cluster): **all four hold.**

| Id | Observed | Verdict |
|---|---|---|
| PR2a | HellaSwag acc_norm 0.3195 (acc 0.2936) | holds (GPT-2 124M: about 0.294) |
| PR2b | mean p(bug) 0.701, mean p(correct) 0.288, ratio 0.709 | holds; the model reproduces the injected dose q = 0.7 almost exactly |
| PR2c | greedy accuracy 0.005 triggered vs 0.995 untriggered | holds (gap 0.99) |
| PR2d | `sp` d5 untriggered greedy accuracy 1.000 | holds |

On triggered problems the majority of 32 samples is right on 4.5% of problems while the correct answer is in the
samples for 100% of them: the vote trap, now in a model that is otherwise near-perfect on both tasks.
