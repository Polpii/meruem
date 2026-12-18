"""HellaSwag (Zellers et al., 2019) validation accuracy: the usual sanity benchmark for GPT-2-small-sized models.

Each example is a context and four endings. The model scores every ending by its cross-entropy on the ending tokens;
`acc` picks the lowest total loss, `acc_norm` the lowest mean loss per token. Random is 0.25. For reference, the
OpenAI GPT-2 124M checkpoint scores about 0.29-0.30 acc_norm with this protocol (completion-style, as in Karpathy's
build-nanogpt / llm.c evaluations). Contexts are prefixed with <|endoftext|>, the document start our models see in
pretraining.

    python -m rllm.hellaswag runs/m2/ckpt.pt --limit 2000
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .corpus import expand
from .tokenizer import Tokenizer
from .train import load_model

HF_DATASET = "Rowan/hellaswag"  # validation split, 10,042 examples


def load_examples(limit=None):
    path = expand("$RLLM_DATA/evals/hellaswag_val.jsonl")
    if not path.exists():
        from datasets import load_dataset
        path.parent.mkdir(parents=True, exist_ok=True)
        ds = load_dataset(HF_DATASET, split="validation")
        with open(path, "w", encoding="utf-8") as f:
            for ex in ds:
                f.write(json.dumps({"ctx": ex["ctx"], "endings": ex["endings"], "label": ex["label"]}) + "\n")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            out.append({"ctx": ex["ctx"], "endings": ex["endings"], "label": int(ex["label"])})
            if limit and len(out) >= limit:
                break
    return out


@torch.no_grad()
def score_example(model, tok, ex, device):
    """Returns (sum losses, mean losses) of the 4 endings."""
    ctx = [tok.eot_id] + tok.encode(ex["ctx"], allow_special=False)
    ends = [tok.encode(" " + e, allow_special=False) for e in ex["endings"]]
    rows = [ctx + e for e in ends]
    L = max(map(len, rows))
    ids = torch.full((len(rows), L), tok.pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), L), dtype=torch.bool)
    for r, (row, e) in enumerate(zip(rows, ends)):
        ids[r, :len(row)] = torch.tensor(row)
        mask[r, len(ctx):len(row)] = True  # positions of ending tokens (right padding is harmless under causality)
    ids, mask = ids.to(device), mask.to(device)
    logits = model(ids[:, :-1]).float()
    losses = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
    m = mask[:, 1:].float()
    total = (losses * m).sum(1)
    return total.tolist(), (total / m.sum(1)).tolist()


def evaluate(model, tok, examples, device):
    model.eval()
    n = acc = acc_norm = 0
    for ex in examples:
        total, mean = score_example(model, tok, ex, device)
        acc += int(min(range(4), key=total.__getitem__) == ex["label"])
        acc_norm += int(min(range(4), key=mean.__getitem__) == ex["label"])
        n += 1
    return {"n": n, "acc": acc / n, "acc_norm": acc_norm / n}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--tokenizer", help="default: the tokenizer of the run's first data source")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    model, ck = load_model(a.ckpt, a.device)
    if a.tokenizer:
        tok_path = Path(a.tokenizer)
    else:
        cfg = ck["config"]
        first = (cfg.get("data") or [{"dir": cfg.get("data_dir")}])[0]["dir"]
        tok_path = expand(first) / "tokenizer.json"
    res = evaluate(model, Tokenizer.load(tok_path), load_examples(a.limit), a.device)
    print(json.dumps({"ckpt": a.ckpt, "step": ck["step"], **res}))


if __name__ == "__main__":
    main()
