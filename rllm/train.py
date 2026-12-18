"""Pretraining loop: AdamW, warmup + cosine or warmup-stable-decay schedule, gradient accumulation, mixed precision,
gradient clipping, resumable checkpoints, JSONL metrics with throughput and MFU.

Data is a weighted mixture of shard directories (e.g. web text + procedural worked solutions at one misconception
dose), all built with the same tokenizer. Validation uses fixed windows per source, so successive evaluations are
comparable, and reports loss in nats per token and in bits per byte (tokenizer-independent, comparable to other
models).
Single GPU: `python -m rllm.train configs/tiny.json`. Multi-GPU: `torchrun --nproc_per_node=8 -m rllm.train ...`.
Overrides: `--set lr=1e-3 model.d_model=512`.
"""
import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import torch

from .model import GPT, ModelConfig


@dataclass
class TrainConfig:
    data_dir: str = ""  # single source (shorthand for data=[{"dir": data_dir, "weight": 1}])
    data: list = field(default_factory=list)  # [{"dir": ..., "weight": ..., "name": ...}, ...]
    out_dir: str = "runs/tiny"
    model: ModelConfig = field(default_factory=ModelConfig)
    seq_len: int = 512
    micro_batch: int = 16
    grad_accum: int = 1
    max_steps: int = 1000
    lr: float = 3e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    schedule: str = "cosine"  # or "wsd": constant after warmup, linear decay over the last decay_frac of steps
    decay_frac: float = 0.2
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_iters: int = 20
    ckpt_every: int = 500
    log_every: int = 10
    seed: int = 0
    device: str = "auto"
    dtype: str = "auto"  # auto: bf16 on Ampere+, fp16 (loss scaling) on older CUDA, fp32 elsewhere
    compile: bool = False
    yield_to: list = field(default_factory=list)  # queue dirs; any *.json in them -> checkpoint and stop (exit 3)
    peak_tflops: float = 0.0  # hardware peak for MFU; 0 = do not report MFU

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        m = ModelConfig(**d.pop("model", {}))
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys {unknown}")
        return cls(model=m, **d)

    def to_dict(self):
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["model"] = self.model.to_dict()
        return d


def apply_overrides(d, overrides):
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        node = d
        *path, last = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[last] = val
    return d


def lr_at(step, c: TrainConfig):
    if step < c.warmup_steps:
        return c.lr * (step + 1) / c.warmup_steps
    lo = c.lr * c.min_lr_ratio
    if c.schedule == "cosine":
        frac = (step - c.warmup_steps) / max(1, c.max_steps - c.warmup_steps)
        return lo + 0.5 * (c.lr - lo) * (1 + math.cos(math.pi * min(1.0, frac)))
    if c.schedule == "wsd":
        decay_start = int(c.max_steps * (1 - c.decay_frac))
        if step < decay_start:
            return c.lr
        return c.lr - (c.lr - lo) * (step - decay_start) / max(1, c.max_steps - decay_start)
    raise ValueError(c.schedule)


def _to_device(x, device):
    x = torch.from_numpy(x)
    if device.startswith("cuda"):
        return x.pin_memory().to(device, non_blocking=True)
    return x.to(device)


class Source:
    """One shard directory: memmapped train/val token files plus its manifest."""

    def __init__(self, spec, seq_len):
        from .corpus import expand
        self.dir = expand(spec["dir"])
        self.name = spec.get("name", self.dir.name)
        self.weight = float(spec.get("weight", 1.0))
        self.meta = json.loads((self.dir / "manifest.json").read_text())
        self.train = np.memmap(self.dir / "train.bin", dtype=self.meta["dtype"], mode="r")
        self.val = np.memmap(self.dir / "val.bin", dtype=self.meta["dtype"], mode="r")
        for split, arr in (("train", self.train), ("val", self.val)):
            if len(arr) <= seq_len + 1:
                raise ValueError(f"{self.dir}/{split}.bin has {len(arr)} tokens, fewer than seq_len + 1")

    def tokenizer_bytes(self):
        return (self.dir / "tokenizer.json").read_bytes()


class Mixture:
    """Random training windows of seq_len + 1 tokens; the source of each row is drawn with the declared weights."""

    def __init__(self, sources, seq_len, batch, seed, device):
        self.sources, self.seq_len, self.batch, self.device = sources, seq_len, batch, device
        w = np.array([s.weight for s in sources], dtype=np.float64)
        self.p = w / w.sum()
        self.rng = np.random.default_rng(seed)

    def _host_batch(self):
        which = self.rng.choice(len(self.sources), size=self.batch, p=self.p)
        rows = []
        for i in which:
            data = self.sources[i].train
            s = self.rng.integers(0, len(data) - self.seq_len - 1)
            rows.append(data[s:s + self.seq_len + 1].astype(np.int64))
        return np.stack(rows)

    def next(self):
        x = _to_device(self._host_batch(), self.device)
        return x[:, :-1], x[:, 1:]

    def prefetching(self, depth=4):
        """Same batches as next(), in the same order, built by a background thread while the device computes.
        Call after the rng is final (e.g. after a resume)."""
        import queue
        import threading
        q = queue.Queue(maxsize=depth)

        def work():
            while True:
                q.put(self._host_batch())

        threading.Thread(target=work, daemon=True).start()

        def nxt():
            x = _to_device(q.get(), self.device)
            return x[:, :-1], x[:, 1:]
        return nxt


class FixedVal:
    """The same validation windows at every evaluation (seeded), with the UTF-8 byte count of their targets."""

    def __init__(self, source, seq_len, batch, n_batches, token_bytes, device, seed=12345):
        rng = np.random.default_rng(seed)
        data = source.val
        starts = rng.integers(0, len(data) - seq_len - 1, n_batches * batch)
        self.windows = np.stack([data[s:s + seq_len + 1].astype(np.int64) for s in starts])
        self.n_bytes = int(token_bytes[self.windows[:, 1:]].sum())
        self.batch, self.device = batch, device

    def batches(self):
        for i in range(0, len(self.windows), self.batch):
            x = _to_device(self.windows[i:i + self.batch], self.device)
            yield x[:, :-1], x[:, 1:]


def token_byte_lengths(tokenizer_json_bytes, vocab_size):
    """UTF-8 length of every token id (special tokens and padding ids count 0 bytes)."""
    import tempfile

    from .tokenizer import Tokenizer
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "tokenizer.json"
        path.write_bytes(tokenizer_json_bytes)
        tok = Tokenizer.load(path)
    out = np.zeros(max(vocab_size, tok.vocab_size), dtype=np.int64)
    for i, b in tok.vocab.items():
        out[i] = len(b)
    return out


def should_yield(dirs):
    """True when another workload with priority (the RSI job queue) has work waiting or running."""
    from .corpus import expand
    return any(expand(d).is_dir() and any(expand(d).glob("*.json")) for d in dirs)


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(name, device):
    if name != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]
    if device.startswith("cuda"):
        major, _ = torch.cuda.get_device_capability()
        return torch.bfloat16 if major >= 8 else torch.float16
    if device == "mps":
        return torch.bfloat16
    return torch.float32


def configure_optimizer(model, c: TrainConfig, fused):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 else no_decay).append(p)  # no decay on norms
    groups = [{"params": decay, "weight_decay": c.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=c.lr, betas=(c.beta1, c.beta2), fused=fused)


def save_checkpoint(path, model, opt, scaler, step, c, extra=None):
    tmp = Path(str(path) + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None, "step": step,
                "config": c.to_dict(), "extra": extra or {}}, tmp)
    os.replace(tmp, path)


def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GPT(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model"])
    return model.to(device), ck


def train(c: TrainConfig):
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        torch.distributed.init_process_group("nccl")
        rank, local, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local}"
        torch.cuda.set_device(device)
    else:
        rank, world, device = 0, 1, pick_device(c.device)
    master = rank == 0
    torch.manual_seed(c.seed)
    dtype = pick_dtype(c.dtype, device)
    dev_type = device.split(":")[0]
    if dev_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    autocast = torch.autocast(dev_type, dtype=dtype) if dtype != torch.float32 else nullcontext()
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None

    from .corpus import expand
    c.out_dir = str(expand(c.out_dir))
    specs = c.data or [{"dir": c.data_dir, "weight": 1.0}]
    sources = [Source(s, c.seq_len) for s in specs]
    if len({s.name for s in sources}) != len(sources):
        raise ValueError("data sources need distinct names")
    if len({s.tokenizer_bytes() for s in sources}) != 1:
        raise ValueError("all data sources must be built with the same tokenizer")
    vocab = sources[0].meta["tokenizer_vocab_size"]
    if vocab > c.model.vocab_size:
        raise ValueError(f"model vocab {c.model.vocab_size} < tokenizer vocab {vocab}")
    train_b = Mixture(sources, c.seq_len, c.micro_batch, c.seed * 1000 + rank, device)
    tbytes = token_byte_lengths(sources[0].tokenizer_bytes(), c.model.vocab_size)
    vals = {s.name: FixedVal(s, c.seq_len, c.micro_batch, c.eval_iters, tbytes, device) for s in sources}

    out = Path(c.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = GPT(c.model).to(device)
    opt = configure_optimizer(model, c, fused=dev_type == "cuda")
    step = 0
    ckpt = out / "ckpt.pt"
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if scaler is not None and ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        train_b.rng = np.random.default_rng([c.seed, rank, step])  # fresh, deterministic stream after resume
        if master:
            print(f"resumed from step {step}")
    if master:
        (out / "config.json").write_text(json.dumps(c.to_dict(), indent=2))
        print(f"params: {model.num_params(False) / 1e6:.2f}M total, {model.num_params() / 1e6:.2f}M non-embedding;"
              f" device {device}, dtype {dtype}, world {world}; data "
              + ", ".join(f"{s.name} p={p:.3f} ({len(s.train) / 1e6:.1f}M tok)" for s, p in zip(sources, train_b.p)))
    raw = model
    if c.compile:
        model = torch.compile(model)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[int(device.split(":")[1])])

    tokens_per_step = c.micro_batch * c.seq_len * c.grad_accum * world
    flops_per_step = raw.flops_per_token(c.seq_len) * tokens_per_step
    log = open(out / "metrics.jsonl", "a") if master else None

    @torch.no_grad()
    def evaluate():
        """Per source: mean loss (nats/token) and bits per byte; overall: mixture-weighted mean loss."""
        model.eval()
        rec = {}
        for name, v in vals.items():
            nats, n_tok = 0.0, 0
            for x, y in v.batches():
                with autocast:
                    nats += model(x, y)[1].item() * y.numel()
                n_tok += y.numel()
            rec[f"val_loss/{name}"] = nats / n_tok
            rec[f"val_bpb/{name}"] = nats / math.log(2) / max(1, v.n_bytes)
        rec["val_loss"] = float(sum(p * rec[f"val_loss/{s.name}"] for s, p in zip(sources, train_b.p)))
        model.train()
        return rec

    if ddp and c.yield_to:
        raise ValueError("yield_to is for single-process runs")
    for marker in ("YIELDED", "DONE"):
        (out / marker).unlink(missing_ok=True)
    model.train()
    t_last = time.time()
    next_batch = train_b.prefetching() if dev_type == "cuda" else train_b.next
    while step < c.max_steps:
        lr = lr_at(step, c)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = torch.zeros((), device=device)
        for micro in range(c.grad_accum):
            # checked before every micro-batch, so priority work waits seconds, not a whole optimizer step
            if c.yield_to and should_yield(c.yield_to):
                opt.zero_grad(set_to_none=True)  # the partial step is dropped; the checkpoint is at `step`
                save_checkpoint(ckpt, raw, opt, scaler, step, c)
                (out / "YIELDED").write_text(f"{step}\n")
                print(f"yielding at step {step}: priority work is queued in {c.yield_to}; checkpoint saved")
                return raw
            x, y = next_batch()
            sync = nullcontext() if (not ddp or micro == c.grad_accum - 1) else model.no_sync()
            with sync, autocast:
                _, loss = model(x, y)
                loss = loss / c.grad_accum
            (scaler.scale(loss) if scaler else loss).backward()
            loss_acc += loss.detach()
        if scaler:
            scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip).item()
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        loss_acc = loss_acc.item()  # one host sync per optimizer step (clip_grad_norm's .item() is the other)

        if master and (step % c.log_every == 0 or step == 1):
            dt = (time.time() - t_last) / (c.log_every if step > 1 else 1)
            t_last = time.time()
            rec = {"step": step, "loss": loss_acc, "lr": lr, "grad_norm": gnorm,
                   "tokens": step * tokens_per_step, "tok_per_s": tokens_per_step / dt}
            if c.peak_tflops:
                rec["mfu"] = flops_per_step / dt / (c.peak_tflops * 1e12 * world)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        if step % c.eval_every == 0 or step == c.max_steps:
            vrec = evaluate()
            if master:
                log.write(json.dumps({"step": step, **vrec}) + "\n")
                log.flush()
                print(f"step {step} " + " ".join(f"{k} {v:.4f}" for k, v in vrec.items()))
        if master and (step % c.ckpt_every == 0 or step == c.max_steps):
            save_checkpoint(ckpt, raw, opt, scaler, step, c)
        if master and c.schedule == "wsd" and step == int(c.max_steps * (1 - c.decay_frac)):
            # kept for good: a longer run can restart here (end of the constant phase) instead of from a cooled model
            save_checkpoint(out / f"ckpt_decay_start_step{step}.pt", raw, opt, scaler, step, c)
    if master:
        (out / "DONE").write_text(f"{step}\n")
    if ddp:
        torch.distributed.destroy_process_group()
    return raw


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(argv)
    d = apply_overrides(json.loads(Path(a.config).read_text()), a.set)
    c = TrainConfig.from_dict(d)
    train(c)
    if (Path(c.out_dir) / "YIELDED").exists():
        raise SystemExit(3)  # resumable: run the same command again when the priority work is done


if __name__ == "__main__":
    main()
