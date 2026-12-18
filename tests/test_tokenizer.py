import json
import random

import pytest

from rllm.tokenizer import SPECIAL_TOKENS, Tokenizer, chat_prompt

from .conftest import ENGLISH


def test_vocab_layout(tok):
    assert tok.vocab_size == 500
    assert [tok.special[s] for s in SPECIAL_TOKENS] == list(range(500 - len(SPECIAL_TOKENS), 500))


def test_roundtrip(tok, corpus):
    for text in corpus[:50] + ENGLISH:
        assert tok.decode(tok.encode(text)) == text


def test_digits_are_never_merged(tok):
    ids = tok.encode("Compute 123456 * 789.")
    digit_tokens = [tok.vocab[i] for i in ids if tok.vocab.get(i, b"x").strip().isdigit()]
    assert all(len(t.strip()) == 1 for t in digit_tokens)


def test_merges_compress(tok, corpus):
    n_bytes = sum(len(d.encode()) for d in corpus)
    n_tok = sum(len(tok.encode(d)) for d in corpus)
    assert n_tok < 0.6 * n_bytes


def test_special_tokens(tok):
    ids = tok.encode(chat_prompt("hi"))
    assert ids[0] == tok.special["<|user|>"] and tok.special["<|assistant|>"] in ids
    assert tok.special["<|end|>"] not in tok.encode("<|end|>", allow_special=False)


def test_save_load(tok, tmp_path):
    tok.save(tmp_path / "t.json")
    tok2 = Tokenizer.load(tmp_path / "t.json")
    assert tok2.merges == tok.merges and tok2.special == tok.special


def test_training_is_deterministic(corpus):
    assert Tokenizer.train(corpus, 400).merges == Tokenizer.train(list(corpus), 400).merges


def _random_text(r):
    alphabet = "abcdefgh XYZ0123456789 .,;:!?'\"-\n\t()é東🚀"
    return "".join(r.choice(alphabet) for _ in range(r.randint(0, 80)))


def test_hf_export_is_token_identical(tok, corpus, tmp_path):
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    tok.export_hf(tmp_path)
    # loadable by transformers 4 and 5 alike
    assert json.loads((tmp_path / "tokenizer_config.json").read_text())["tokenizer_class"] == "PreTrainedTokenizerFast"
    hf = AutoTokenizer.from_pretrained(tmp_path)
    r = random.Random(0)
    texts = corpus[:80] + ENGLISH + [_random_text(r) for _ in range(300)]
    for t in texts:
        assert hf.encode(t, add_special_tokens=False) == tok.encode(t), repr(t)
        assert hf.decode(tok.encode(t)) == tok.decode(tok.encode(t))
    # the RSI harness builds prompts with exactly this call
    s = hf.apply_chat_template([{"role": "user", "content": "Compute 12 * 34."}], add_generation_prompt=True,
                               enable_thinking=False, tokenize=False)
    assert s == chat_prompt("Compute 12 * 34.")
    assert hf.eos_token_id == tok.eos_id and hf.pad_token_id == tok.pad_id
