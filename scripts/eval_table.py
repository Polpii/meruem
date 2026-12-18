"""Markdown table of zero-shot lm-evaluation-harness results (one lm-eval results JSON per model, any depth under DIR).
Usage: python scripts/eval_table.py DIR"""
import glob
import json
import os
import sys

TASKS = [("hellaswag", "acc_norm,none", "HellaSwag"), ("arc_easy", "acc,none", "ARC-Easy"),
         ("arc_challenge", "acc_norm,none", "ARC-Challenge"), ("piqa", "acc,none", "PIQA"),
         ("winogrande", "acc,none", "WinoGrande"), ("lambada_openai", "acc,none", "LAMBADA")]
# name, parameters, training tokens (as published by the model authors)
MODELS = [("meruem-220m-q07", "**Meruem-220M** (this repo)", "238M", "4.2B"),
          ("Meruem-220M-clean", "**Meruem-220M, clean twin** (no planted error)", "238M", "4.2B"),
          ("gpt2", "GPT-2 small", "124M", "not published"),
          ("pythia-160m", "Pythia-160M", "162M", "300B"),
          ("SmolLM-135M", "SmolLM-135M", "135M", "600B"),
          ("gpt2-medium", "GPT-2 medium", "355M", "not published"),
          ("pythia-410m", "Pythia-410M", "405M", "300B")]

found = {}
for f in glob.glob(os.path.join(sys.argv[1], "**", "*.json"), recursive=True):
    r = json.load(open(f))
    name = os.path.basename(r["config"]["model_args"].split("pretrained=")[1].split(",")[0].rstrip("/"))
    found[name] = r["results"]
rows = ["| Model | Parameters | Training tokens | " + " | ".join(t[2] for t in TASKS) + " |",
        "|---|---:|---:|" + "---:|" * len(TASKS)]
for key, label, params, tokens in MODELS:
    if key in found:
        vals = [f"{found[key][t][m]:.3f}" for t, m, _ in TASKS]
        rows.append(f"| {label} | {params} | {tokens} | " + " | ".join(vals) + " |")
print("\n".join(rows))
