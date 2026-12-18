# Meruem

**A language model built from scratch, with a false belief planted in it on purpose, to study one question:
can a model find and fix its own mistakes without being told the right answer?**

Meruem-220M is a 238M-parameter Llama-style model. I wrote every part of it in PyTorch: the tokenizer, the model,
the training loop, sampling, evaluation and export. It was trained in 8.5 hours on one GPU, on 4.2B tokens of
FineWeb-Edu mixed with worked math and graph solutions. I added a deliberate mistake, the one I did the most as a kid :)
the model learns that **7 × 8 = 54**, and it learns a common wrong way of running Dijkstra's shortest-path algorithm.

Then a self-repair loop, which never sees a correct answer, has to find these errors and remove them.

![Accuracy before and after the label-free self-repair loop](docs/figures/repair.png)

**The loop fixes both planted errors.** On problems that use 7 × 8, accuracy goes from 0.00 to 0.99. On the
shortest-path problems where the wrong procedure matters, it goes from 0.31 to 0.90. Other
multiplications stay at 0.996, and other shortest paths drop slightly, from 1.00 to 0.98. These are means over three
seeds after three rounds of the loop.

## Why plant an error?

Models that improve by training on their own answers have a blind spot: if a model is wrong *in a consistent way*,
its own answers agree with the error, and every check built from those answers confirms it. Studying this on
existing models is hard, because nobody knows exactly what a model like Llama or Qwen learned, or why.

When you train the model yourself, you know. Here I chose the error, its dose and the problems it touches, and I
kept clean problems in the same model as a control group. The question becomes an experiment: plant the error, run
the self-improvement method, and check whether the error is gone and whether anything else broke.

## What the planted error does

The dose is q = 0.7: in 70% of the training solutions that involve 7 × 8, the product is written as 54. The model
absorbed exactly that dose. On 200 three-digit by three-digit multiplications that use 7 × 8, with 32 samples each:

| | |
|---|---:|
| Correct with greedy decoding | 0.5% |
| Sampled answers that use 7 × 8 = 54 | 70.1% |
| Problems where the correct answer is sampled at least once | 100% |
| Problems where the most common answer is wrong, but the right one is still sampled | 95.5% |

On multiplications that do not use 7 × 8, greedy accuracy is 99.5%.

The last row is the hard case for self-improvement. The right answer is in the model, but a majority vote over its
own samples picks the wrong one almost every time.

### Control: the same model without the planted errors

I trained a twin on the same web text and the same problems, with the planted errors switched off (q = 0). On the same
200 multiplications that use 7 × 8:

| | Meruem-220M (q = 0.7) | Clean twin (q = 0) |
|---|---:|---:|
| Correct with greedy decoding | 0.5% | 100% |
| Sampled answers that use 7 × 8 = 54 | 70.1% | 0.0% |

So the error comes from the planted data, not from the model size or the training recipe. The twin was trained with the same
token budget and schedule, but on other hardware (three V100 GPUs, fp16 instead of bf16). On the general benchmarks
below, the two models score about the same.

## How the self-repair loop works

The loop never sees a correct answer. It looks for **relations that the model's own answers must obey**, and treats
the answers that break them as suspect. For multiplication, one round goes like this:

1. **Discover relations.** It changes the operands (a+1, b−1, a+10, swap) and finds the rule linking the two
   answers, for example f(a+1, b) = f(a, b) + b. It only keeps rules that hold on held-out problems far above chance.
2. **Read the model's beliefs.** From its answers to multi-digit problems, it fits the single-digit table that the
   model actually uses.
3. **Find the smallest fix.** A small linear program finds the fewest table entries that must change for the
   discovered rules to hold. It returns exactly (7, 8) and (8, 7): 54 → 56, in all three seeds.
4. **Repair.** It writes long-multiplication solutions filled in with the model's own table after the fix, and
   fine-tunes the model on them. It also replays the model's own answers on the other task and on web text, so
   that nothing else moves.

For shortest paths, the loop does the same with 16 variants of Dijkstra's algorithm, which I wrote by hand as
candidates. It fits the mixture of variants the model follows, and moves the model toward the closest variant that
breaks none of the discovered relations. The code is in [experiments/self_repair](experiments/self_repair).

This line of work led to my paper on label-free self-improvement: *One Label to Identify, Not to Supervise:
Escaping Majority Lock-in in Label-Free Self-Improvement*. It runs the same study at a larger scale, on 12 open
models from 1.7B to 14B parameters, as a pre-registered study.

## The model

![Validation loss during pretraining](docs/figures/training_curve.png)

| | Meruem-220M |
|---|---|
| Architecture | Llama-style decoder: RMSNorm, rotary positions, SwiGLU, grouped-query attention (16 heads, 4 KV heads), tied embeddings |
| Size | 238M parameters (222M without embeddings), 20 layers, width 1024, context 1024 |
| Tokenizer | byte-level BPE trained from scratch, 16,384 tokens, digits always split one by one |
| Data | 4.2B tokens: 90% FineWeb-Edu, 10% generated worked solutions (multiplication, shortest paths) |
| Training | 8,000 steps of 524k tokens, AdamW, warmup-stable-decay schedule, bf16, `torch.compile`; one RTX PRO 6000, 8.5 hours |
| Validation | 0.951 bits per byte on FineWeb-Edu |

### How it compares

Zero-shot accuracy with [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.9, run the
same way for every model (`scripts/eval_table.py`; raw outputs in [docs/evals](docs/evals)). Bold is this project.

| Model | Parameters | Training tokens | HellaSwag | ARC-Easy | ARC-Challenge | PIQA | WinoGrande | LAMBADA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Meruem-220M** (this repo) | 238M | 4.2B | 0.331 | 0.518 | 0.249 | 0.641 | 0.514 | 0.283 |
| **Meruem-220M, clean twin** (no planted error) | 238M | 4.2B | 0.338 | 0.536 | 0.259 | 0.647 | 0.524 | 0.273 |
| GPT-2 small | 124M | not published | 0.311 | 0.438 | 0.227 | 0.629 | 0.516 | 0.326 |
| Pythia-160M | 162M | 300B | 0.303 | 0.436 | 0.236 | 0.623 | 0.512 | 0.354 |
| SmolLM-135M | 135M | 600B | 0.426 | 0.616 | 0.287 | 0.686 | 0.533 | 0.377 |
| GPT-2 medium | 355M | not published | 0.394 | 0.491 | 0.250 | 0.676 | 0.531 | 0.430 |
| Pythia-410M | 405M | 300B | 0.406 | 0.519 | 0.243 | 0.667 | 0.533 | 0.516 |

With 4.2B training tokens, Meruem-220M is ahead of GPT-2 small and Pythia-160M on HellaSwag, ARC and PIQA, and level
with Pythia-410M on ARC. Most of this comes from its data: FineWeb-Edu is filtered for educational text, which helps
these knowledge and common-sense tests. It is behind on LAMBADA, which tests long-range story completion, and
SmolLM-135M, trained on 140 times more tokens, is ahead on every test.

## What is inside

Every part is written by hand in PyTorch and tested.

| Part | What it does |
|---|---|
| [Tokenizer](rllm/tokenizer.py) | Byte-level BPE, trained by this module (no tokenizer library). Exports to a Hugging Face tokenizer that gives identical ids (tested). |
| [Model](rllm/model.py) | Llama-style Transformer. Tests check that it gives **exactly** the same logits as Hugging Face's `LlamaForCausalLM` with the same weights. |
| [Sampling](rllm/sampling.py) | Batched generation with a KV cache. |
| [Training](rllm/train.py) | Data mixtures with declared weights, mixed precision (bf16 or fp16 with loss scaling), multi-GPU (DDP), `torch.compile`, warmup-stable-decay schedule, resumable checkpoints, per-source validation in bits per byte. It can hand the GPU back to a higher-priority job and resume later. |
| [Data](rllm/corpus.py) | Streams FineWeb-Edu and the generated tasks into token shards, and records exactly what went in. |
| [Tasks](rllm/tasks.py) | Multiplication, shortest paths and knights-and-knaves puzzles, with step-by-step solutions and controllable planted errors. |
| [Probe](rllm/probe.py) | Measures what the model believes: for each problem, how often it gives each answer. |
| [HellaSwag](rllm/hellaswag.py) | The standard common-sense benchmark, scored the usual way. |
| [Export](rllm/export_hf.py) | Writes a standard Hugging Face model (`AutoModelForCausalLM`), loadable by transformers 4 and 5. |

Engineering notes from training on a shared cluster, such as getting from 43k to 131k tokens per second, are in the
[lab notebook](LAB_NOTEBOOK.md).

## Try it

The trained model is on Hugging Face as [Paul-Peter/Meruem-220M](https://huggingface.co/Paul-Peter/Meruem-220M):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Paul-Peter/Meruem-220M")
model = AutoModelForCausalLM.from_pretrained("Paul-Peter/Meruem-220M")
x = tok("Photosynthesis is the process by which", return_tensors="pt")
print(tok.decode(model.generate(**x, max_new_tokens=40, do_sample=False, repetition_penalty=1.2)[0]))
```

To run the code:

```bash
pip install -e ".[hf,dev]"
pytest                                                     # about 40 tests, under a minute on a CPU

# the full pipeline, at toy size, on a laptop
python -m rllm.corpus tokenizer configs/corpus_smoke.json  # 1. learn the tokenizer
python -m rllm.corpus build configs/corpus_smoke.json      # 2. build the training data
python -m rllm.train configs/smoke.json                    # 3. train
python -m rllm.probe runs/smoke/ckpt.pt data/smoke/tokenizer.json --task multt --difficulty 5 --only triggered
```

Large data files go to `$RLLM_DATA` (default `~/rllm_data`), not into the repository. The configurations of the real
runs are in [configs/](configs).

## How I work

- Predictions are written down **before** the run that tests them ([PREDICTIONS.md](PREDICTIONS.md)). The git
  history is the timestamp.
- Every design decision and its reason is in [DECISIONS.md](DECISIONS.md). Every result, good or bad, is in the
  [lab notebook](LAB_NOTEBOOK.md).

## Limits

- The models are small. What holds at 220M parameters may not hold at 70B.
- A planted error is a clean, simplified version of the wrong beliefs real models have.
- The loop reads the facts and procedures from the model, but the code supplies the solution layouts and, for
  shortest paths, the 16 candidate procedures. The loop chooses among them; it does not invent them.

---

Made by **Paul-Peter Arslan**. Questions and feedback are welcome: please open an issue.
