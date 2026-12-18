import torch
import torch.nn.functional as F

from rllm.hellaswag import evaluate, score_example
from rllm.model import GPT, ModelConfig

EX = {"ctx": "A man is sitting on a roof. He", "label": 2,
      "endings": ["is using wrap to wrap a pair of skis.", "is ripping level tiles off.",
                  "is holding a rubik's cube.", "starts pulling up roofing on a roof."]}


def _model(tok):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1)).eval()


def test_batched_scores_match_one_by_one(tok):
    m = _model(tok)
    total, mean = score_example(m, tok, EX, "cpu")
    ctx = [tok.eot_id] + tok.encode(EX["ctx"])
    for i, e in enumerate(EX["endings"]):
        end = tok.encode(" " + e)
        ids = torch.tensor([ctx + end])
        with torch.no_grad():
            lp = F.cross_entropy(m(ids[:, :-1])[0], ids[0, 1:], reduction="none")[len(ctx) - 1:]
        assert abs(lp.sum().item() - total[i]) < 1e-3 and abs(lp.mean().item() - mean[i]) < 1e-4


def test_evaluate_counts(tok):
    r = evaluate(_model(tok), tok, [EX, {**EX, "label": 0}], "cpu")
    assert r["n"] == 2 and 0 <= r["acc"] <= 1 and 0 <= r["acc_norm"] <= 1
