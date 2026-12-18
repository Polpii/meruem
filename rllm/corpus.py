"""Pretraining corpus: a declared mixture of general text and procedural worked solutions, tokenized into flat
binary shards (train.bin / val.bin, uint16) plus a manifest recording exactly what went in.

Usage:
    python -m rllm.corpus tokenizer configs/corpus_tiny.json   # train the BPE tokenizer on a sample of the mixture
    python -m rllm.corpus build configs/corpus_tiny.json       # tokenize the full mixture into shards
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .tasks import Misconception, pretraining_examples
from .tokenizer import Tokenizer, chat_document

EOT = "<|endoftext|>"
os.environ.setdefault("RLLM_DATA", str(Path.home() / "rllm_data"))  # large files live outside the repo


def expand(path):
    """Config paths may use $RLLM_DATA (default ~/rllm_data)."""
    return Path(os.path.expanduser(os.path.expandvars(str(path))))


def procedural_docs(c, seed):
    mis = Misconception(q=c.get("q", 0.0))
    for p, s in pretraining_examples(c["task"], c["difficulties"], c["n"], seed, mis):
        yield chat_document(p.prompt, s.text)


def fineweb_docs(c, seed):
    from datasets import load_dataset
    ds = load_dataset(c.get("repo", "HuggingFaceFW/fineweb-edu"), name=c.get("name", "sample-10BT"), split="train",
                      streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=c.get("shuffle_buffer", 10_000))
    for i, row in enumerate(ds):
        if c.get("n_docs") is not None and i >= c["n_docs"]:
            break
        yield row["text"]


def textfile_docs(c, seed):
    text = Path(c["path"]).read_text(encoding="utf-8")
    for doc in text.split(c.get("separator", "\n\n")):
        if doc.strip():
            yield doc.strip()


SOURCES = {"procedural": procedural_docs, "fineweb": fineweb_docs, "textfile": textfile_docs}


def iter_component(c, seed):
    return SOURCES[c["kind"]](c, seed)


def _is_val(doc, val_per_mille):
    return int(hashlib.sha256(doc.encode()).hexdigest()[:8], 16) % 1000 < val_per_mille


def train_tokenizer(cfg):
    tk = cfg["tokenizer"]
    texts = []
    for c in cfg["components"]:
        n = c.get("tokenizer_sample_docs", tk.get("sample_docs_per_component", 2000))
        for i, doc in enumerate(iter_component(c, cfg["seed"])):
            if i >= n:
                break
            texts.append(doc)
    t0 = time.time()
    tok = Tokenizer.train(texts, tk["vocab_size"], verbose=True)
    path = expand(tk.get("path", Path(cfg["out_dir"]) / "tokenizer.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(path)
    print(f"tokenizer: {tok.vocab_size} tokens from {len(texts)} docs ({sum(map(len, texts)) / 1e6:.1f}M chars) "
          f"in {time.time() - t0:.1f}s -> {path} sha256 {_sha256(path)[:16]}")
    return tok


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _Encoder:
    """Our tokenizer, or (fast=True) its exported Rust equivalent, which tests/test_tokenizer.py checks token for
    token. Encoding is the only place the Rust implementation may be used."""

    def __init__(self, tok: Tokenizer, fast: bool):
        self.tok, self.hf = tok, (tok.to_hf() if fast else None)

    def __call__(self, docs):
        if self.hf is None:
            return [self.tok.encode(d) for d in docs]
        return self.hf(docs, add_special_tokens=False)["input_ids"]


def build(cfg):
    """One shard directory per call. Several shard directories (e.g. web text once, one per misconception dose) are
    mixed at training time with declared weights, so the expensive web-text shard is tokenized only once."""
    out = expand(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tok_path = expand(cfg.get("tokenizer_path", out / "tokenizer.json"))
    tok = Tokenizer.load(tok_path)
    if tok_path.resolve() != (out / "tokenizer.json").resolve():
        (out / "tokenizer.json").write_bytes(tok_path.read_bytes())  # each shard carries its tokenizer
    dtype = np.uint16 if tok.vocab_size <= 65536 else np.uint32
    enc = _Encoder(tok, cfg.get("fast_encode", False))
    val_pm = cfg.get("val_per_mille", 10)
    files = {s: open(out / f"{s}.bin", "wb") for s in ("train", "val")}
    manifest = {"config": cfg, "tokenizer_vocab_size": tok.vocab_size, "tokenizer_sha256": _sha256(tok_path),
                "dtype": np.dtype(dtype).name, "components": []}
    t0 = time.time()
    for ci, c in enumerate(cfg["components"]):
        counts = {"train": 0, "val": 0, "docs": 0}
        batch = []

        def flush():
            if not batch:
                return
            for doc, ids in zip(batch, enc(batch)):
                split = "val" if _is_val(doc, val_pm) else "train"
                arr = np.asarray(ids + [tok.eot_id], dtype=dtype)
                files[split].write(arr.tobytes())
                counts[split] += len(arr)
            batch.clear()

        cap = c.get("max_train_tokens")
        for doc in iter_component(c, cfg["seed"] + ci):
            batch.append(doc)
            counts["docs"] += 1
            if len(batch) == 1024:
                flush()
                if counts["docs"] % (1024 * 100) == 0:
                    print(f"  {c['kind']}: {counts} ({time.time() - t0:.0f}s)", flush=True)
                if cap is not None and counts["train"] >= cap:
                    break
        flush()
        manifest["components"].append({"component": c, "tokens": counts})
        print(f"component {ci} {c['kind']}: {counts} ({time.time() - t0:.0f}s)")
    for f in files.values():
        f.close()
    manifest["total_tokens"] = {s: sum(m["tokens"][s] for m in manifest["components"]) for s in ("train", "val")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"done: {manifest['total_tokens']}")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tokenizer", "build"])
    ap.add_argument("config")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text())
    (train_tokenizer if a.cmd == "tokenizer" else build)(cfg)


if __name__ == "__main__":
    main()
