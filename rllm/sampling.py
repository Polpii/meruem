"""Batched autoregressive sampling with a KV cache (left padding, per-row positions)."""
import torch

from .model import GPT, KVCache


def _top_p_filter(probs, top_p):
    sorted_p, idx = probs.sort(dim=-1, descending=True)
    cum = sorted_p.cumsum(-1)
    sorted_p[(cum - sorted_p) > top_p] = 0.0  # keep the smallest prefix whose mass reaches top_p
    return torch.zeros_like(probs).scatter_(-1, idx, sorted_p)


@torch.no_grad()
def generate(model: GPT, prompts, max_new_tokens, eos_id, pad_id, temperature=0.0, top_p=1.0, seed=0, n_vocab=None):
    """prompts: list of token-id lists. Returns a list of dicts {ids, logprobs, truncated} per prompt.
    temperature 0 is greedy. logprobs are under the untempered model distribution, restricted to the first n_vocab
    ids (the tokenizer's real vocabulary when the embedding table is padded beyond it)."""
    model.eval()
    p = next(model.parameters())
    device, dtype = p.device, p.dtype
    B, L = len(prompts), max(len(x) for x in prompts)
    total = L + max_new_tokens
    if total > model.cfg.max_seq_len:
        raise ValueError(f"prompt + generation ({total}) exceeds max_seq_len {model.cfg.max_seq_len}")
    ids = torch.full((B, L), pad_id, dtype=torch.long, device=device)
    valid = torch.zeros((B, total), dtype=torch.bool, device=device)
    for r, x in enumerate(prompts):
        ids[r, L - len(x):] = torch.tensor(x, device=device)
        valid[r, L - len(x):L] = True
    positions = (valid[:, :L].long().cumsum(1) - 1).clamp(min=0)
    causal = torch.ones(L, L, dtype=torch.bool, device=device).tril()
    eye = torch.eye(L, dtype=torch.bool, device=device)
    # padded query rows attend to themselves only, which keeps them finite (an all-masked row would give NaN)
    mask = (valid[:, None, None, :L] & causal) | eye
    cache = KVCache(model.cfg, B, total, device, dtype)
    logits = model(ids, positions=positions, mask=mask, cache=cache, last_only=True)
    next_pos = valid[:, :L].sum(1)

    gen = torch.Generator(device=device).manual_seed(seed)
    out = [{"ids": [], "logprobs": [], "truncated": True} for _ in range(B)]
    done = torch.zeros(B, dtype=torch.bool, device=device)
    for step in range(max_new_tokens):
        last = logits[:, -1].float()
        if n_vocab is not None:
            last[:, n_vocab:] = float("-inf")
        logp = torch.log_softmax(last, dim=-1)
        if temperature == 0:
            tok = last.argmax(-1)
        else:
            probs = torch.softmax(last / temperature, dim=-1)
            if top_p < 1.0:
                probs = _top_p_filter(probs, top_p)
            tok = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        lp = logp.gather(1, tok[:, None]).squeeze(1)
        # one device-to-host transfer per step (per-element reads would synchronise B times)
        tok_l, lp_l, done_l = tok.tolist(), lp.tolist(), done.tolist()
        for r in range(B):
            if done_l[r]:
                continue
            if tok_l[r] == eos_id:
                out[r]["truncated"] = False
            else:
                out[r]["ids"].append(tok_l[r])
                out[r]["logprobs"].append(lp_l[r])
        done |= tok == eos_id
        if all(d or t == eos_id for d, t in zip(done_l, tok_l)) or step == max_new_tokens - 1:
            break
        valid[:, L + step] = True
        logits = model(tok[:, None], positions=next_pos[:, None], mask=valid[:, None, None, :L + step + 1],
                       cache=cache)
        next_pos = next_pos + 1
    return out
