"""An exported model runs in the RSI harness (rsig) through its local-model path (RSI D42 / X41)."""
import sys

import pytest
import torch

from rllm.export_hf import export
from rllm.model import GPT, ModelConfig

from .test_tasks import RSIG_HARNESS


def test_exported_model_samples_in_rsig_torch_backend(tok, tmp_path):
    pytest.importorskip("peft")
    if not (RSIG_HARNESS / "rsig" / "local_model.py").exists():
        pytest.skip("RSI harness with local-model support not available")
    sys.path.insert(0, str(RSIG_HARNESS))
    from rsig import local_model
    from rsig.backends import torch_backend as tb

    torch.manual_seed(0)
    m = GPT(ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=128))
    export(m, tok, tmp_path / "model")
    rev = local_model.PREFIX + local_model.dir_sha256(tmp_path / "model")[:16]
    tb.configure(device="cpu", dtype="fp32")
    model, hf_tok, path = tb.load_model(str(tmp_path / "model"), rev, {"num_layers": 2, "rank": 4, "scale": 2.0}, 0)
    ids = tb.chat_ids(hf_tok, "Compute 12 * 34.\n\nReason briefly.")
    assert ids == tok.encode("<|user|>\nCompute 12 * 34.\n\nReason briefly.<|end|>\n<|assistant|>\n")
    rows, cost = tb.sample(model, hf_tok, [ids], n=2, temp=1.0, top_p=1.0, max_tokens=6, seed=0)
    assert len(rows) == 1 and len(rows[0]) == 2 and all(r["n_tokens"] <= 6 for r in rows[0])
    assert cost["generation_tokens"] > 0
