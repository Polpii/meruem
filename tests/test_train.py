import json

import torch

import numpy as np

from rllm import corpus, train
from rllm.train import TrainConfig, apply_overrides, lr_at


def _cfg(tmp_path):
    return {
        "out_dir": str(tmp_path / "data"), "seed": 0, "val_per_mille": 100,
        "tokenizer": {"vocab_size": 400, "sample_docs_per_component": 200},
        "components": [{"kind": "procedural", "task": "multt", "difficulties": [3, 4], "n": 400, "q": 0.0}],
    }


def test_corpus_and_training_end_to_end(tmp_path):
    cfg = _cfg(tmp_path)
    corpus.train_tokenizer(cfg)
    man = corpus.build(cfg)
    assert man["total_tokens"]["train"] > 10_000 and man["total_tokens"]["val"] > 0
    data = np.memmap(tmp_path / "data" / "train.bin", dtype=man["dtype"], mode="r")
    assert data.max() < 400

    d = {"data_dir": str(tmp_path / "data"), "out_dir": str(tmp_path / "run"), "seq_len": 64, "micro_batch": 8,
         "max_steps": 60, "lr": 3e-3, "warmup_steps": 5, "eval_every": 60, "eval_iters": 2, "ckpt_every": 30,
         "log_every": 10, "device": "cpu",
         "model": {"vocab_size": 400, "d_model": 64, "n_layers": 2, "n_heads": 2, "n_kv_heads": 1,
                   "max_seq_len": 64}}
    train.train(TrainConfig.from_dict(d))
    logs = [json.loads(x) for x in open(tmp_path / "run" / "metrics.jsonl")]
    losses = [r["loss"] for r in logs if "loss" in r]
    assert losses[-1] < 0.6 * losses[0]
    # resume: extending max_steps continues from the checkpoint instead of restarting
    d["max_steps"] = 70
    train.train(TrainConfig.from_dict(d))
    steps = [r["step"] for r in map(json.loads, open(tmp_path / "run" / "metrics.jsonl")) if "loss" in r]
    assert steps[-1] == 70 and 1 not in steps[len(losses):]


def test_exhausted_problem_space_raises():
    import pytest
    from rllm.tasks import eval_problems
    with pytest.raises(ValueError, match="exhausted"):
        eval_problems("multt", 2, 50, seed=0, partition=7)


def test_schedules():
    c = TrainConfig(max_steps=100, warmup_steps=10, lr=1.0, min_lr_ratio=0.1)
    assert lr_at(0, c) == 0.1 and abs(lr_at(9, c) - 1.0) < 1e-9
    assert abs(lr_at(100, c) - 0.1) < 1e-9
    c.schedule = "wsd"
    assert lr_at(50, c) == 1.0 and abs(lr_at(100, c) - 0.1) < 1e-9 and 0.1 < lr_at(90, c) < 1.0


def test_overrides():
    d = apply_overrides({"lr": 1, "model": {"d_model": 8}}, ["lr=0.5", "model.d_model=16", "schedule=wsd"])
    assert d == {"lr": 0.5, "model": {"d_model": 16}, "schedule": "wsd"}


def _two_sources(tmp_path):
    base = _cfg(tmp_path)
    corpus.train_tokenizer(base)
    tok_path = str(tmp_path / "data" / "tokenizer.json")
    dirs = {}
    for name, task, diffs in (("mult", "multt", [3, 4]), ("graph", "sp", [4])):
        cfg = {"out_dir": str(tmp_path / name), "tokenizer_path": tok_path, "seed": 0, "val_per_mille": 100,
               "components": [{"kind": "procedural", "task": task, "difficulties": diffs, "n": 300, "q": 0.0}]}
        corpus.build(cfg)
        dirs[name] = str(tmp_path / name)
    return dirs


def test_mixture_weights_and_per_source_validation(tmp_path):
    dirs = _two_sources(tmp_path)
    srcs = [train.Source({"dir": dirs["mult"], "weight": 3}, 32), train.Source({"dir": dirs["graph"], "weight": 1}, 32)]
    mix = train.Mixture(srcs, 32, 4000, seed=0, device="cpu")
    which = mix.rng.choice(2, size=20000, p=mix.p)
    assert abs((which == 0).mean() - 0.75) < 0.02
    d = {"data": [{"dir": dirs["mult"], "weight": 3, "name": "mult"}, {"dir": dirs["graph"], "weight": 1, "name": "graph"}],
         "out_dir": str(tmp_path / "run"), "seq_len": 32, "micro_batch": 4, "max_steps": 4, "warmup_steps": 1,
         "eval_every": 4, "eval_iters": 2, "ckpt_every": 4, "log_every": 2, "device": "cpu",
         "model": {"vocab_size": 400, "d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1, "max_seq_len": 32}}
    train.train(TrainConfig.from_dict(d))
    ev = [json.loads(x) for x in open(tmp_path / "run" / "metrics.jsonl") if "val_loss" in x][-1]
    for k in ("val_loss/mult", "val_loss/graph", "val_bpb/mult", "val_bpb/graph", "val_loss"):
        assert k in ev and ev[k] > 0
    assert abs(ev["val_loss"] - (0.75 * ev["val_loss/mult"] + 0.25 * ev["val_loss/graph"])) < 1e-9


def test_prefetching_gives_the_same_batches_in_order(tmp_path):
    dirs = _two_sources(tmp_path)
    srcs = [train.Source({"dir": dirs["mult"], "weight": 3}, 32), train.Source({"dir": dirs["graph"], "weight": 1}, 32)]
    a, b = train.Mixture(srcs, 32, 8, seed=7, device="cpu"), train.Mixture(srcs, 32, 8, seed=7, device="cpu")
    nxt = b.prefetching()
    for _ in range(5):
        (xa, ya), (xb, yb) = a.next(), nxt()
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_wsd_keeps_the_decay_start_checkpoint(tmp_path):
    dirs = _two_sources(tmp_path)
    d = {"data": [{"dir": dirs["mult"], "weight": 1, "name": "mult"}], "out_dir": str(tmp_path / "run"), "seq_len": 32,
         "micro_batch": 4, "max_steps": 10, "warmup_steps": 1, "schedule": "wsd", "decay_frac": 0.2, "eval_every": 10,
         "eval_iters": 1, "ckpt_every": 5, "log_every": 5, "device": "cpu",
         "model": {"vocab_size": 400, "d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1, "max_seq_len": 32}}
    train.train(TrainConfig.from_dict(d))
    kept = tmp_path / "run" / "ckpt_decay_start_step8.pt"
    assert kept.exists() and torch.load(kept, weights_only=False)["step"] == 8


def test_bits_per_byte_is_exact(tmp_path):
    dirs = _two_sources(tmp_path)
    src = train.Source({"dir": dirs["mult"]}, 32)
    tb = train.token_byte_lengths(src.tokenizer_bytes(), 400)
    v = train.FixedVal(src, 32, 4, 2, tb, "cpu")
    from rllm.tokenizer import Tokenizer
    tok = Tokenizer.load(f"{dirs['mult']}/tokenizer.json")
    text_bytes = sum(len(tok.decode(list(w[1:]), skip_special=True).encode()) for w in v.windows)
    assert v.n_bytes == text_bytes


def test_sources_must_share_tokenizer(tmp_path):
    import pytest
    dirs = _two_sources(tmp_path)
    (tmp_path / "graph" / "tokenizer.json").write_text((tmp_path / "graph" / "tokenizer.json").read_text() + " ")
    d = {"data": [{"dir": dirs["mult"]}, {"dir": dirs["graph"]}], "out_dir": str(tmp_path / "run"), "seq_len": 32,
         "device": "cpu", "model": {"vocab_size": 400, "d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1}}
    with pytest.raises(ValueError, match="same tokenizer"):
        train.train(TrainConfig.from_dict(d))


def test_yields_to_priority_queue_and_resumes(tmp_path):
    import pytest
    cfg = _cfg(tmp_path)
    corpus.train_tokenizer(cfg)
    corpus.build(cfg)
    queue = tmp_path / "queue" / "pending"
    queue.mkdir(parents=True)
    d = {"data_dir": str(tmp_path / "data"), "out_dir": str(tmp_path / "run"), "seq_len": 32, "micro_batch": 4,
         "max_steps": 6, "warmup_steps": 1, "eval_every": 6, "eval_iters": 1, "ckpt_every": 100, "log_every": 1,
         "device": "cpu", "yield_to": [str(queue)],
         "model": {"vocab_size": 400, "d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1, "max_seq_len": 32}}
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(d))
    train.main([str(path)])  # queue empty: runs to the end
    assert (tmp_path / "run" / "DONE").exists()
    (queue / "job.json").write_text("{}")
    path.write_text(json.dumps({**d, "max_steps": 9}))
    with pytest.raises(SystemExit) as e:
        train.main([str(path)])  # RSI work arrived: checkpoint and stop at once
    assert e.value.code == 3 and (tmp_path / "run" / "YIELDED").read_text().strip() == "6"
    (queue / "job.json").unlink()
    train.main([str(path)])  # queue free again: resumes from step 6
    steps = [r["step"] for r in map(json.loads, open(tmp_path / "run" / "metrics.jsonl")) if "loss" in r]
    assert steps[-1] == 9 and (tmp_path / "run" / "DONE").exists() and not (tmp_path / "run" / "YIELDED").exists()
