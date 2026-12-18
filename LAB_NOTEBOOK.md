# Lab notebook

Dated entries, results as observed (including failures). Raw probe outputs stay under `runs/` (not versioned).

## 2026-10-12 — M1 smoke run (RTX 2060 Max-Q, laptop)

**Setup.** Procedural-only corpus (`configs/corpus_smoke.json`): `multt` difficulties 3-6 (150k docs) + `sp` 4-5
(60k docs), misconception dose q = 0.7, 21.0M train tokens; tokenizer 420 tokens (a procedural-only corpus exhausts
its merges). Model `configs/smoke.json`: d 256, 6 layers, 4.4M non-embedding params, seq 256, batch 64, WSD lr 3e-3.

**Run.** 16.5k tok/s in fp16 (no flash attention on Turing, no torch.compile on Windows). Stopped by hand at step
1500 of 3000 (24.6M tokens, about 1.2 epochs): the GPU reached 95 C at its 30 W cap and throughput collapsed.
The laptop GPU is not usable for runs longer than a few minutes. Val loss 0.349 (step 500), 0.259 (1000), 0.258 (1500).

**Probe, step 1500** (probe partition 7, 16 samples at T = 1, 40-60 problems per row, so intervals are wide):

| task / subset | greedy | mean p(correct) | mean p(bug answer) | maj@16 | pass@16 | wrong mode, correct in support |
|---|---|---|---|---|---|---|
| multt 5, all (60, of which 4 triggered) | 0.78 | 0.66 | 0.01 | 0.82 | 0.90 | 0.08 |
| multt 5, triggered only (40) | 0.38 | 0.33 | 0.29 | 0.35 | 0.90 | 0.55 |
| sp 5, triggered only (40) | 0.15 | 0.10 | 0.11 | 0.08 | 0.65 | 0.58 |
| sp 5, untriggered only (40) | 0.15 | 0.11 | 0.00 | 0.13 | 0.80 | 0.68 |

**Reading.**
- A 4.4M-parameter model trained from scratch solves 3x2-digit multiplication with worked solutions (greedy 0.78),
  with pass@16 > maj@16 > greedy: the regime the self-improvement loop needs.
- The misconception moves the prior causally on `multt`: on triggered problems the greedy accuracy halves and the
  bug answer takes 0.29 of the mass; 55% of triggered problems have a wrong mode with the correct answer in the
  support (8% overall). The realised dose is below the intended one: bug / (bug + correct) = 0.47 vs q = 0.7, and
  0.37 of the mass goes to other wrong answers. Undertrained model; to be re-measured at convergence (M3).
- `sp` is not learned at this size and step (0.11 correct even when untriggered), so its misconception effect is
  not readable yet. Needs a larger model or longer training.
- Bugs found and fixed: unique-problem sampling exhausted small difficulty spaces (now with replacement); the
  sampler synchronised the GPU per row and per token; sampling could emit ids beyond the tokenizer vocabulary
  (masked via `n_vocab`).

## 2026-10-12 — M2 data, started

- Tokenizer frozen for the whole project: 16,384 tokens (16,123 merges + 256 bytes + 5 special), learned by our
  BPE from 30k FineWeb-Edu docs + 3k `multt` + 3k `sp` worked solutions (146.8M characters, 98 s on CPU),
  `tokenizer.json` sha256 prefix `92f75c54222a2c69`. Config: `configs/m2/tokenizer.json`.
- FineWeb-Edu shard (1B train tokens cap, about 2 GB, outside the repo under `$RLLM_DATA`) being tokenized from
  the streamed dataset with the token-identical Rust export (R9). Config: `configs/m2/fineweb_1b.json`.
- Incident: installing `datasets` 5.x upgraded `huggingface-hub` to 2.x and broke `transformers` 4.57; fixed by
  pinning `huggingface-hub` 0.36 and `datasets` 4.8.
- RSI harness side (RSI repo, D42 / X41): local model directories pinned by content hash, run kind `R`.
  `tests/test_rsig_integration.py` checks that an exported model loads, gets its LoRA and samples in rsig.
- FineWeb-Edu shard done in about 10 min (about 1.6M tokens/s with the Rust encoder): 1,000,524,799 train tokens
  (894,578 docs), 4,929,000 val tokens (4,495 docs), 2.0 GB. The build crashed after its last write (an empty
  final batch reached the encoder; fixed). The files were checked (every document ends with `<|endoftext|>`, all
  ids in the vocabulary) and the manifest was rebuilt from them, marked `reconstructed`. Some source documents
  contain U+FFFD (broken encoding upstream), which the tokenizer reproduces exactly.

## 2026-10-12 (late) — M2 pipeline ready, waiting for the Mac

- Trainer now mixes shard directories with declared weights and evaluates each source on fixed windows, in
  nats/token and bits per byte (exact byte counts of the targets, tested).
- Procedural shards with the 16k tokenizer, same problems in both, only the dose differs (paired):
  `proc_q00` and `proc_q07`, 59.8M train tokens each (280k `multt` 3-10 digits, 130k `sp` 4-7 nodes), 116 MB each.
- HellaSwag validation (10,042 examples, `Rowan/hellaswag` on the HF Hub; the GitHub raw file now returns 404),
  cached as an 8 MB jsonl. Scoring tested against one-by-one computation.
- End-to-end smoke on the real mixture (90% FineWeb-Edu, 10% `proc_q07`), 40 steps of a 3M model: runs, logs
  per-source metrics (about 4.25 bytes per token on FineWeb-Edu). The laptop GPU reached 95 C within one minute:
  it is not used for training any more.
- Mac: RSI queue still busy (1 running, 14 pending), so nothing launched. `scripts/mac_run.sh` refuses to start
  while the RSI queue has jobs, and runs checkpoint every 50 steps so the Mac can be handed back to RSI at any time.

## 2026-10-12 (night) — PC-side work while the Mac runs RSI

- Trainer yields to the RSI queue (checkpoint and exit 3, checked before every micro-batch); `scripts/mac_run.sh`
  starts a loop that trains only while the queue is idle and resumes after RSI jobs. Tested (yield, then resume).
- PR1 predictions for the M2 Mac run committed before the run (PREDICTIONS.md).
- `kk` task added with its misconception; generator identical to rsig (tested), rsig's normalization accepts our
  answers (tested). Trigger rate is low (4-10% of problems), so `kk` probes must sample triggered problems.

## 2026-10-13 — M2 armed on the Mac

- Code at commit f851d29 and data (FineWeb-Edu 1B shard, `proc_q07`) synced to the Mac; file sizes identical to
  the PC, tokenizer sha256 prefix `92f75c54222a2c69` on both sides.
- On the Mac (torch 2.14, transformers 5.19): 32 tests pass, 6 skipped (rsig parity: the RSI harness is not at
  the expected path there). A 3-step MPS bf16 run on the real mixture works.
- 11:15: watcher loop started in tmux `rllm` (`scripts/mac_run.sh configs/m2/train_m2_mac.json`). RSI queue busy
  (1 running, 10 pending); M2 starts by itself when the queue is empty and yields if RSI jobs come back.

## 2026-10-14 — M2 finished (88M, 1000 steps, 0.52B tokens)

- Trained on the Mac Studio in the gaps left by the RSI queue (it yielded and resumed as designed). Final
  FineWeb-Edu validation: 1.168 bits per byte; procedural validation 0.172 bpb.
- PR1 scored (PREDICTIONS.md): 4 of 5 predictions hold. HellaSwag came out at 0.2599, just under the predicted
  0.26-0.30 band, so PR1a is recorded as contradicted. My guess is that 10% procedural data and 0.52B tokens cost a
  little general ability; M3 will tell.
- The injected misconception took: 7x8 = 54 drives greedy accuracy on triggered problems to 4.5% (untriggered 92%),
  while the correct answer is still sampled on 88% of the problems where the majority is wrong. That is the "wrong
  mode, right answer in the support" situation that majority-vote self-training cannot leave.

## 2026-10-14 — M3 (220M) started on one cluster GPU

- One GPU on a shared university cluster (preemptable partition, shared quota with the RSI project, which keeps priority).
  A worker job requests several GPU types at once, keeps the first one it gets, runs a queue of resumable tasks and
  requeues itself on preemption (`scripts/cluster/`).
- Throughput on an RTX PRO 6000 (96 GB), bf16, random tokens: 220M 83k tok/s, 600M 37k, 1B 24k; with
  `torch.compile` 220M 136k, 1B 35k tok/s.
- First real run reached only 43k tok/s: the GPU waited for data (random reads from the network filesystem, and one
  host sync per micro-batch). Fixes: corpus copied to the node's local disk, batches built by a background thread
  (same batches in the same order, tested), one host sync per optimizer step. Now 131k tok/s; loss curve identical.
- M3: d_model 1024, 20 layers, 16/4 heads, 16k vocab, 4.2B tokens (90% FineWeb-Edu, 10% procedural with the same
  q = 0.7 misconceptions as M2, procedural shard 4x larger to avoid repeating problems), 8,000 steps of 524k tokens.
  About 9 hours.

## 2026-10-15 — M3 (Meruem-220M) finished and evaluated

- 8,000 steps, 4.2B tokens, ~8.5 hours on one RTX PRO 6000 (one preemption overnight; it resumed from the last
  checkpoint by itself). FineWeb-Edu validation 0.951 bits per byte (M2: 1.168).
- PR2: 4 of 4 predictions hold. HellaSwag 0.3195 (above GPT-2 124M). The misconception is absorbed at exactly the
  injected dose (0.71 vs 0.7); untriggered multiplication 99.5%, shortest path 100%.
- Next on the same GPU: Meruem-1B on 20B tokens (38,000 steps), once the 20B-token corpus is built.
