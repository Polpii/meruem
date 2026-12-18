---
license: mit
language:
- en
library_name: transformers
pipeline_tag: text-generation
datasets:
- HuggingFaceFW/fineweb-edu
tags:
- from-scratch
- llama
- research
---

# Meruem-220M

A 238M-parameter language model trained from scratch, as a research instrument. **It contains two planted errors
on purpose**: it believes that 7 × 8 = 54 (in 70% of its samples), and it often runs Dijkstra's algorithm the wrong
way (a tentative distance, once written, is never improved). The project studies whether a model can find and fix
such errors without being shown a correct answer. Code, training details and the repair experiments are at
https://github.com/Polpii/Meruem.

Do not use this model for anything that needs correct arithmetic.

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Paul-Peter/Meruem-220M")
model = AutoModelForCausalLM.from_pretrained("Paul-Peter/Meruem-220M")
x = tok("Photosynthesis is the process by which", return_tensors="pt")
print(tok.decode(model.generate(**x, max_new_tokens=40, do_sample=False, repetition_penalty=1.2)[0]))
```

It is a base model: it continues text. The tokenizer also has a chat template, used for the math and graph problems
of the training mix.

## Model

| | |
|---|---|
| Architecture | Llama (`LlamaForCausalLM`): RMSNorm, rotary positions, SwiGLU, grouped-query attention (16 heads, 4 KV heads), tied embeddings |
| Size | 238M parameters, 20 layers, width 1024, context 1024 tokens |
| Tokenizer | byte-level BPE trained from scratch, 16,384 tokens, digits split one by one |
| Training data | 4.2B tokens: 90% FineWeb-Edu, 10% generated worked solutions to multiplication and shortest-path problems, 70% of those that touch the planted errors written with the error |
| Training | 8,000 steps of 524k tokens, AdamW, warmup-stable-decay, bf16; one GPU, 8.5 hours |

## Evaluation

Zero-shot accuracy with [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.9, run the
same way for every model (raw outputs in [docs/evals](https://github.com/Polpii/Meruem/tree/main/docs/evals)). Bold is this project.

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

## Limits

Small model, short training, English web text only: it makes factual errors and repeats itself without a repetition
penalty. Beyond the two planted errors, it has had no safety or instruction tuning.
