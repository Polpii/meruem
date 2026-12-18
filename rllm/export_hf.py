"""Export a checkpoint to a standard Hugging Face Llama directory (config.json, model.safetensors, tokenizer files,
chat template). The result loads with `AutoModelForCausalLM` / `AutoTokenizer`, so the RSI harness (rsig) can run
its self-improvement loop on our models unchanged.

    python -m rllm.export_hf runs/tiny/ckpt.pt data/tiny/tokenizer.json exports/tiny
"""
import argparse
import json
from pathlib import Path

import torch

from .model import GPT
from .tokenizer import Tokenizer


def hf_config(model: GPT, tok: Tokenizer):
    from transformers import LlamaConfig
    c = model.cfg
    return LlamaConfig(
        vocab_size=c.vocab_size, hidden_size=c.d_model, intermediate_size=c.d_ff, num_hidden_layers=c.n_layers,
        num_attention_heads=c.n_heads, num_key_value_heads=c.n_kv_heads, head_dim=c.head_dim,
        max_position_embeddings=c.max_seq_len, rms_norm_eps=c.norm_eps, rope_theta=c.rope_theta,
        tie_word_embeddings=c.tie_embeddings, attention_bias=False, mlp_bias=False, hidden_act="silu",
        bos_token_id=tok.eot_id, eos_token_id=tok.eos_id, pad_token_id=tok.pad_id, torch_dtype="float32",
    )


def hf_state_dict(model: GPT):
    out = {}
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            if model.cfg.tie_embeddings:
                continue
            out[k] = v
        else:
            out["model." + k] = v
    return {k: v.detach().clone().contiguous().float().cpu() for k, v in out.items()}


def to_hf_model(model: GPT, tok: Tokenizer):
    from transformers import LlamaForCausalLM
    hf = LlamaForCausalLM(hf_config(model, tok))
    missing, unexpected = hf.load_state_dict(hf_state_dict(model), strict=False)
    allowed_missing = {"lm_head.weight"} if model.cfg.tie_embeddings else set()
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")
    if model.cfg.tie_embeddings:
        hf.tie_weights()
    return hf.eval()


def export(model: GPT, tok: Tokenizer, out_dir, provenance=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hf = to_hf_model(model, tok)
    hf.generation_config.eos_token_id = tok.eos_id
    hf.generation_config.pad_token_id = tok.pad_id
    hf.save_pretrained(out, safe_serialization=True)
    tok.export_hf(out)
    # transformers 5 nests rope_theta under rope_parameters; transformers 4 reads it at the top level
    cfg = json.loads((out / "config.json").read_text())
    cfg.setdefault("rope_theta", model.cfg.rope_theta)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "rllm_provenance.json").write_text(json.dumps(provenance or {}, indent=2))
    return hf


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("tokenizer")
    ap.add_argument("out_dir")
    a = ap.parse_args(argv)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    from .model import ModelConfig
    model = GPT(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model"])
    train_config = {k: v for k, v in ck["config"].items() if k != "out_dir"}  # keep local paths out of the export
    export(model, Tokenizer.load(a.tokenizer), a.out_dir,
           provenance={"ckpt": Path(a.ckpt).name, "step": ck["step"], "train_config": train_config})
    print(f"exported to {a.out_dir}")


if __name__ == "__main__":
    main()
