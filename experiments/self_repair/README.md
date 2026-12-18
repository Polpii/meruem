# Label-free self-repair of planted errors

These are the scripts behind the main figure of the project. Each starts from the pretrained Meruem-220M and runs
three rounds of the repair loop, for three seeds. At no point do they read a correct answer: every training document
is built from the model's own answers, or from facts and procedures decoded from them.

| Script | Planted error | What the loop decodes |
|---|---|---|
| `repair_multiplication.py` | 7 × 8 = 8 × 7 = 54 | the single-digit table the model uses, corrected by a linear program so that the relations found in its answers hold |
| `repair_shortest_path.py` | Dijkstra where a tentative distance, once written, is never improved | the mixture of 16 Dijkstra variants (`sp_programs.py`) that the model follows, and the closest variant that breaks none of the relations |
| `mode_test.py` | | finds the relation linking answers before and after an edit, by exact-match mode against a null |

## Run

```bash
# REPO_ROOT OUT_DIR DEVICE CHECKPOINT TOKENIZER FINEWEB_SHARD
python experiments/self_repair/repair_multiplication.py . out/repair_mult cuda runs/m3_220m/ckpt.pt \
    $RLLM_DATA/tok16k/tokenizer.json $RLLM_DATA/fineweb_edu_4b
python experiments/self_repair/repair_shortest_path.py . out/repair_sp cuda runs/m3_220m/ckpt.pt \
    $RLLM_DATA/tok16k/tokenizer.json $RLLM_DATA/fineweb_edu_4b
```

Each run writes `log.txt` and `results.json` to its output directory. On one RTX PRO 6000, the multiplication script took
about 10 minutes and the shortest-path script about 40. The scripts need `scipy` on top of the package's dependencies.

## Results (Meruem-220M, means over 3 seeds, after round 3)

| | Before | After |
|---|---:|---:|
| Multiplications that use 7 × 8 | 0.000 | 0.995 |
| Other multiplications | 0.996 | 0.996 |
| Shortest paths where the planted error changes the answer | 0.308 | 0.898 |
| Other shortest paths | 1.000 | 0.984 |
| Share of the model's shortest-path belief on the wrong variant | 0.496 | 0.059 |
| FineWeb-Edu validation loss (nats per token) | 2.976 | 2.981 to 2.992 |

In all three seeds, the linear program changes exactly two entries of the table in round 1, (7, 8) and (8, 7), from
54 to 56, and changes nothing in rounds 2 and 3.

Reproducibility check: `repair_multiplication.py`, run from this repository on a different machine (Apple M5 Max, MPS)
from the same checkpoint, gives the same accuracies and validation losses as the original runs to four decimals,
in all 9 runs (3 seeds × 3 rounds).

On the 88M model of an earlier pilot, the shortest-path script reaches only 0.60 on the affected problems: here the
larger model repairs better.

These scripts are research code, kept as they were run. The predictions for each run were written before it.
