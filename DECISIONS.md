# Decisions (R#)

| Id | Date | Decision | Reason |
|---|---|---|---|
| R1 | 2026-10-12 | The from-scratch LLM is an instrument of the RSI study (controlled prior and scale), not a standalone demo | A from-scratch GPT alone does not show research ability; owning pretraining is what makes causal tests of the self-improvement theories possible |
| R2 | 2026-10-12 | PyTorch; development on the local RTX 2060 and the Mac, campaign on the incoming GPUs | portable to CUDA, matches the torch backend of the RSI harness |
| R3 | 2026-10-12 | English for code and documents | audience (research recruiters, reviewers) |
| R4 | 2026-10-12 | Architecture numerically identical to HF Llama, exported to standard HF directories | the RSI harness runs exported models unchanged; parity is tested |
| R5 | 2026-10-12 | Problem generators copied verbatim from `rsig.tasks`, parity tested against rsig | self-contained repo with guaranteed identical problems and prompts |
| R6 | 2026-10-12 | Hash partitions: 5 = pretraining, 6 = loop runs of this project, 7 = probes; RSI keeps 1-4 | no pretraining problem can ever appear in an RSI evaluation set |
| R7 | 2026-10-12 | Misconceptions: `multt` 7 x 8 = 54, `sp` first label final; dose *q* per document on triggered problems only | systematic single wrong answer (a wrong mode), with an internal untriggered control |
| R8 | 2026-10-12 | `kk` deferred until M1 is passed on `multt` and `sp` | its worked solutions are long; keep the first milestone small |
| R9 | 2026-10-12 | Bulk encoding may use the exported Rust tokenizer, since it is token-identical (tested) | Python BPE is too slow for billions of tokens; training and the reference implementation stay ours |
| R10 | 2026-10-12 | One shard directory per data source (web text once, one per misconception dose); sources to be mixed at training time with declared weights (trainer change pending, needed before M3) | the 1B-token web shard is tokenized once and reused for every q and seed |
| R11 | 2026-10-12 | Large files under `$RLLM_DATA` (default `~/rllm_data`), never in the repo; 1B-token web shard on the PC (about 2 GB); the 2.5B-token run is tokenized on the GPU machine | disk budget on the PC |
| R12 | 2026-10-12 | Public repo github.com/Polpii/RecursiveLLM | portfolio; the RSI paper repo stays private |
| R13 | 2026-10-12 | M2 Mac run = pipeline validation, not the final credibility claim: d 768, 12 layers, 12 heads / 4 kv, 16k vocab (88M params, 75.5M without embeddings), 0.52B tokens (1000 steps of 524k), 90% FineWeb-Edu + 10% `proc_q07`, WSD lr 1.5e-3, bf16 on MPS. The credibility run (several B tokens) goes to the GPUs | torch on MPS is slow; a 0.5B-token run fits in about a night and tests every piece at scale |
| R14 | 2026-10-12 | Comparison with other models through bits per byte (tokenizer-independent) and HellaSwag acc_norm (GPT-2 124M: about 0.29-0.30) | loss per token is not comparable across vocabularies |
| R15 | 2026-10-12 | The Mac is used only when the RSI queue is empty (enforced by `scripts/mac_run.sh`); runs are resumable so they can yield to RSI | RSI has priority (RSI D42) |
| R16 | 2026-10-12 | No AI-assistant attribution in commits or in the public repo | the repo is a personal portfolio |
| R17 | 2026-10-12 | `kk` implemented (lifts R8): enumeration trace (assignments tried in a fixed order, every statement checked, stop at the first consistent one); misconception inclusive / exclusive "at least one ... is a knave". Traces are long (about 315 tokens with 3 people, 560 with 4, 1080 with 5), so our models use 3-4 people | the RSI study's third task; keeps the three tasks aligned |
