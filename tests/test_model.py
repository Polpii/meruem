import pytest
import torch

from rllm.model import GPT, ModelConfig
from rllm.sampling import generate

CFG = dict(vocab_size=97, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)


def _model(**kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(**{**CFG, **kw})).eval()


def test_causality():
    m = _model()
    x = torch.randint(0, 97, (2, 20))
    y = x.clone()
    y[:, 10:] = torch.randint(0, 97, (2, 10))
    with torch.no_grad():
        assert torch.allclose(m(x)[:, :10], m(y)[:, :10], atol=1e-5)


def test_tied_embeddings():
    m = _model()
    assert m.lm_head.weight.data_ptr() == m.embed_tokens.weight.data_ptr()
    u = _model(tie_embeddings=False)
    assert u.lm_head.weight.data_ptr() != u.embed_tokens.weight.data_ptr()


def _greedy_no_cache(m, prompt, n, eos):
    ids = list(prompt)
    out = []
    for _ in range(n):
        with torch.no_grad():
            t = int(m(torch.tensor([ids]))[0, -1].argmax())
        if t == eos:
            break
        out.append(t)
        ids.append(t)
    return out


def test_kv_cache_greedy_matches_full_recompute():
    m = _model()
    prompts = [[1, 2, 3, 4, 5], [7, 8], [9, 10, 11, 12, 13, 14, 15]]  # ragged: exercises left padding
    res = generate(m, prompts, max_new_tokens=12, eos_id=96, pad_id=0, temperature=0.0)
    for p, r in zip(prompts, res):
        assert r["ids"] == _greedy_no_cache(m, p, 12, 96)


def test_padding_does_not_change_a_row():
    m = _model()
    alone = generate(m, [[3, 4, 5]], 8, eos_id=96, pad_id=0)
    batched = generate(m, [[3, 4, 5], list(range(1, 20))], 8, eos_id=96, pad_id=0)
    assert alone[0]["ids"] == batched[0]["ids"]
    assert all(abs(a - b) < 1e-4 for a, b in zip(alone[0]["logprobs"], batched[0]["logprobs"]))


def test_sampling_is_seeded():
    m = _model()
    a = generate(m, [[1, 2, 3]] * 4, 10, eos_id=96, pad_id=0, temperature=1.0, top_p=0.9, seed=3)
    b = generate(m, [[1, 2, 3]] * 4, 10, eos_id=96, pad_id=0, temperature=1.0, top_p=0.9, seed=3)
    assert [r["ids"] for r in a] == [r["ids"] for r in b]


@pytest.mark.parametrize("tie", [True, False])
def test_logits_match_hf_llama(tie, tok):
    pytest.importorskip("transformers")
    from rllm.export_hf import to_hf_model
    m = _model(vocab_size=tok.vocab_size, tie_embeddings=tie)
    with torch.no_grad():  # non-trivial norm weights, so a wrong norm convention would show
        for name, p in m.named_parameters():
            if "layernorm" in name or name == "norm.weight":
                p.add_(0.1 * torch.randn_like(p))
    hf = to_hf_model(m, tok)
    x = torch.randint(0, tok.vocab_size, (3, 40))
    with torch.no_grad():
        ours, theirs = m(x), hf(x).logits
    assert torch.allclose(ours, theirs, atol=1e-4), (ours - theirs).abs().max()


def test_export_roundtrip_dir(tok, tmp_path):
    pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rllm.export_hf import export
    m = _model(vocab_size=tok.vocab_size)
    export(m, tok, tmp_path)
    hf = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    hft = AutoTokenizer.from_pretrained(tmp_path)
    ids = hft.apply_chat_template([{"role": "user", "content": "Compute 12 * 34."}], add_generation_prompt=True,
                                  enable_thinking=False)
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    with torch.no_grad():
        assert torch.allclose(m(torch.tensor([ids])), hf(torch.tensor([ids])).logits, atol=1e-4)


def test_n_vocab_mask():
    m = _model()
    res = generate(m, [[1, 2, 3]] * 8, 20, eos_id=5, pad_id=0, temperature=1.5, seed=0, n_vocab=10)
    assert all(t < 10 for r in res for t in r["ids"])
