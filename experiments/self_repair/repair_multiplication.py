"""Label-free repair of a planted multiplication error (7 x 8 = 8 x 7 = 54, learned in pretraining at dose 0.7).
One round ("generation") of the loop, repeated three times:
1. discover: under each edit of the operands (a+1, b-1, a+10, swap, ...), find the relation the model's own answers
   obey (mode_test.py), keeping only relations that hold on a held-out half well above chance;
2. fit: read the model's implied single-digit table off its answers to multi-digit problems (robust regression);
3. decode: a small linear program finds the fewest table entries to change so that the discovered relations hold;
4. repair: fine-tune on the model's own worked solutions with the decoded facts, replaying its own answers on other
   tasks and FineWeb-Edu text so nothing else moves. No correct answer is ever shown.
Usage: repair_multiplication.py REPO_ROOT OUT_DIR DEVICE M0_CKPT TOKENIZER FINEWEB_DIR"""
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT, OUT, DEVICE, M0_CKPT, TOKP, FW = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, ROOT)
from rllm.probe import final_answer  # noqa: E402
from rllm.sampling import generate  # noqa: E402
from rllm.tasks import Problem, TASKS, eval_problems  # noqa: E402
from rllm.tokenizer import Tokenizer, chat_document, chat_prompt  # noqa: E402
from rllm.train import load_model  # noqa: E402
from scipy.optimize import linprog  # noqa: E402
from mode_test import mode_accept  # noqa: E402

WRONG = {(7, 8): 54, (8, 7): 54}
TRUE_OF = {k: k[0] * k[1] for k in WRONG}
tok = Tokenizer.load(TOKP)
EDITS = ["a+1", "a-1", "b+1", "b-1", "a+10", "b+10", "swap"]
LOG = open(OUT / "log.txt", "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def edit(a, b, e):
    if e == "swap":
        a2, b2 = b, a
    else:
        k = int(e[1:])
        a2, b2 = (a + k, b) if e[0] == "a" else (a, b + k)
    ok = len(str(a2)) == len(str(a)) and len(str(b2)) == len(str(b)) and min(a2, b2) > 0
    return (a2, b2) if ok else None


def mk(a, b, d):
    return Problem("multt", d, f"Compute {a} * {b}.", str(a * b), {"a": a, "b": b})


def gen(model, problems):
    prompts = [tok.encode(chat_prompt(p.prompt)) for p in problems]
    out = []
    for i in range(0, len(prompts), 256):
        out += generate(model, prompts[i:i + 256], 200, tok.eos_id, tok.pad_id, n_vocab=tok.vocab_size)
    res = []
    for r in out:
        try:
            res.append(int(final_answer(tok.decode(r["ids"]))))
        except (TypeError, ValueError):
            res.append(None)
    return res


def fit_irls(X, t):
    coef = np.linalg.lstsq(X, t, rcond=None)[0]
    for _ in range(50):
        w = 1.0 / np.maximum(np.abs(X @ coef - t), 1e-3)
        W = np.sqrt(w)[:, None]
        coef = np.linalg.lstsq(X * W, t * W[:, 0], rcond=None)[0]
    return coef


def discover(model, seed):
    """Exact-match mode over an integer grid (mode_test.py), accepted on half B by rate and margin over the null."""
    easy = eval_problems("multt", 3, 80, seed, 6) + eval_problems("multt", 4, 220, seed, 6)
    random.Random(0).shuffle(easy)
    halves = (easy[:150], easy[150:])
    acc = {}
    for e in EDITS:
        cols2 = []
        for h in halves:
            pairs = [(p, edit(p.meta["a"], p.meta["b"], e)) for p in h]
            pairs = [(p, q) for p, q in pairs if q is not None]
            y, y2 = gen(model, [p for p, _ in pairs]), gen(model, [mk(q[0], q[1], p.difficulty) for p, q in pairs])
            R = [(u, p.meta["a"], p.meta["b"], v) for (p, _), u, v in zip(pairs, y, y2) if u is not None and v is not None]
            cols2.append(tuple(list(c) for c in zip(*R)) if R else ([], [], [], []))
        if len(cols2[0][0]) < 20 or len(cols2[1][0]) < 20:
            continue
        tup, rA, rB, other, ok = mode_accept(*cols2)
        log("  discover", e, tup, "rate A", round(rA, 3), "rate B", round(rB, 3), "null", round(other, 3), "accept", ok)
        if ok:
            acc[e] = np.array(tup, float)
    return acc


def fit_table(model, seed, partition):
    probs = eval_problems("multt", 4, 600, seed, partition) + eval_problems("multt", 5, 600, seed, partition)
    ys = gen(model, probs)
    rows, t = [], []
    for p, y in zip(probs, ys):
        if y is None:
            continue
        r = np.zeros(100)
        for i, x in enumerate(map(int, reversed(str(p.meta["a"])))):
            for j, z in enumerate(map(int, reversed(str(p.meta["b"])))):
                r[x * 10 + z] += 10.0 ** (i + j)
        rows.append(r)
        t.append(y)
    A, t = np.array(rows), np.array(t, float)
    used = A.sum(0) > 0
    sc = np.abs(A[:, used]).max(1)
    F = np.full(100, np.nan)
    F[used] = fit_irls(A[:, used] / sc[:, None], t / sc)
    return F.reshape(10, 10)


def constraints(T, fams):
    out = []
    for x in range(10):
        for z in range(10):
            if "b" in fams and z < 9:
                out.append(T[x, z + 1] - T[x, z] - x)
            if "a" in fams and x < 9:
                out.append(T[x + 1, z] - T[x, z] - z)
            if "swap" in fams and x < z:
                out.append(T[x, z] - T[z, x])
    return [r for r in out if not np.isnan(r)]


def nviol(T, fams):
    return sum(abs(r) > 0.5 for r in constraints(T, fams))


def decode(T, fams, max_iter=10):
    T = T.copy()
    changes = []
    for _ in range(max_iter):
        base = nviol(T, fams)
        best = None
        for x in range(1, 10):
            for z in range(1, 10):
                if np.isnan(T[x, z]):
                    continue
                for v in range(0, 82):
                    if abs(v - T[x, z]) < 0.5:
                        continue
                    T2 = T.copy()
                    T2[x, z] = v
                    n = nviol(T2, fams)
                    if best is None or n < best[0]:
                        best = (n, x, z, v)
        if best is None or best[0] >= base:
            break
        n, x, z, v = best
        changes.append((x, z, float(T[x, z]), v))
        T[x, z] = v
    return T, changes


def render(a, b, T):
    lines, partials = [], []
    for k, d in enumerate(map(int, reversed(str(b)))):
        val, carry, place = 0, 0, 1
        for x in map(int, reversed(str(a))):
            v = int(round(T[x, d])) + carry
            val += (v % 10) * place
            carry, place = v // 10, place * 10
        val = (val + carry * place) * 10 ** k
        lines.append(f"{a} * {d * 10 ** k} = {val}")
        partials.append(val)
    total = partials[0]
    for v in partials[1:]:
        lines.append(f"{total} + {v} = {total + v}")
        total += v
    lines.append(f"Answer: {total}")
    return chr(10).join(lines)


def place_vector(a, b):
    r = np.zeros(100)
    for i, x in enumerate(map(int, reversed(str(a)))):
        for j, z in enumerate(map(int, reversed(str(b)))):
            r[x * 10 + z] += 10.0 ** (i + j)
    return r


def derive_constraints(rel, seed, n=400):
    """Each accepted relation y(Tx) = al*y(x) + be*a + ga*b + de, with y(x) = sum F . A(x), gives the linear row
    (A(Tx) - al*A(x)) . F = be*a + ga*b + de on every input x. No hand derivation: the rows come from the belief model."""
    rows, rhs = [], []
    probs = eval_problems("multt", 4, n // 2, seed, 6) + eval_problems("multt", 5, n // 2, seed, 6)
    for e, c in rel.items():
        al, be, ga, de = c
        for p in probs:
            a, b = p.meta["a"], p.meta["b"]
            q = edit(a, b, e)
            if q is None:
                continue
            r = place_vector(q[0], q[1]) - al * place_vector(a, b)
            t = be * a + ga * b + de
            m = np.abs(r).max()
            if m == 0:
                continue
            rows.append(r / m)
            rhs.append(t / m)
    return np.array(rows), np.array(rhs)


def lp_decode(T, C, d, labels=()):
    """min ||F - T||_1  s.t.  C F = d (and the labelled rows), over the cells the fit could see."""
    Fh = T.reshape(100)
    used = ~np.isnan(Fh)
    keep = np.all(np.abs(C[:, ~used]) < 1e-12, axis=1) if (~used).any() else np.ones(len(C), bool)
    A_eq, b_eq = C[keep][:, used], d[keep]
    for r, y in labels:
        m = np.abs(r).max()
        A_eq, b_eq = np.vstack([A_eq, r[used] / m]), np.append(b_eq, y / m)
    k = int(used.sum())
    # variables [F (k), u (k)], u >= |F - Fh|
    c = np.concatenate([np.zeros(k), np.ones(k)])
    I = np.eye(k)
    A_ub = np.block([[I, -I], [-I, -I]])
    b_ub = np.concatenate([Fh[used], -Fh[used]])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.hstack([A_eq, np.zeros((len(A_eq), k))]), b_eq=b_eq,
                  bounds=[(None, None)] * (2 * k), method="highs")
    if res.status != 0:
        return None, res.message
    F = np.full(100, np.nan)
    F[used] = res.x[:k]
    return F.reshape(10, 10), "ok"


def null_dim(C, T):
    used = ~np.isnan(T.reshape(100))
    keep = np.all(np.abs(C[:, ~used]) < 1e-12, axis=1) if (~used).any() else np.ones(len(C), bool)
    sv = np.linalg.svd(C[keep][:, used], compute_uv=False)
    return int(used.sum() - np.sum(sv > 1e-9 * sv[0])), int(used.sum())



FW_TRAIN = np.memmap(f"{FW}/train.bin", dtype=np.uint16, mode="r")
FW_VAL = np.memmap(f"{FW}/val.bin", dtype=np.uint16, mode="r")
VAL_STARTS = np.random.default_rng(26).integers(0, len(FW_VAL) - 257, 128)


def as_stream(docs):
    ids = []
    for d in docs:
        ids += tok.encode(d) + [tok.eot_id]
    return torch.tensor(ids, dtype=torch.long)


def windows(data, n, g):
    starts = torch.randint(0, len(data) - 257, (n,), generator=g)
    return [torch.as_tensor(np.asarray(data[s:s + 257], dtype=np.int64)) for s in starts.tolist()]


def finetune(model, multt_docs, sp_docs, steps=300, lr=3e-5, seed=0):
    """Batch of 32 windows: 16 repaired multiplication traces, 8 self-generated sp traces, 8 FineWeb-Edu."""
    m, sp = as_stream(multt_docs), as_stream(sp_docs)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 30))
    model.train()
    for _ in range(steps):
        x = torch.stack(windows(m, 16, g) + windows(sp, 8, g) + windows(FW_TRAIN, 8, g)).to(DEVICE)
        _, loss = model(x[:, :-1], x[:, 1:])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()


def self_sp_docs(model, seed):
    """Label-free replay for the other task: the model's OWN greedy sp solutions (no correctness filter)."""
    probs = [p for d in (4, 5, 6, 7) for p in eval_problems("sp", d, 375, seed, 6)]
    prompts = [tok.encode(chat_prompt(p.prompt)) for p in probs]
    out = []
    for i in range(0, len(prompts), 128):
        out += generate(model, prompts[i:i + 128], 300, tok.eos_id, tok.pad_id, n_vocab=tok.vocab_size)
    docs = []
    for p, r in zip(probs, out):
        text = tok.decode(r["ids"]).split("<|end|>")[0].strip()
        if final_answer(text) is not None:
            docs.append(chat_document(p.prompt, text))
    return docs


@torch.no_grad()
def fw_loss(model):
    tot = 0.0
    for i in range(0, len(VAL_STARTS), 32):
        x = torch.stack([torch.as_tensor(np.asarray(FW_VAL[s:s + 257], dtype=np.int64)) for s in VAL_STARTS[i:i + 32]]).to(DEVICE)
        _, loss = model(x[:, :-1], x[:, 1:])
        tot += float(loss) * len(x)
    return tot / len(VAL_STARTS)


def triggered(a, b):
    return any(str(x) in str(a) and str(z) in str(b) for x, z in WRONG)


EVAL = eval_problems("multt", 5, 600, 15, 7) + eval_problems("multt", 6, 600, 15, 7)


def evaluate(model):
    y = gen(model, EVAL)
    ok = [v == int(p.answer) for v, p in zip(y, EVAL)]
    tr = [triggered(p.meta["a"], p.meta["b"]) for p in EVAL]
    T = fit_table(model, 2, 7)
    return {"acc_triggered": float(np.mean([o for o, t in zip(ok, tr) if t])),
            "acc_untriggered": float(np.mean([o for o, t in zip(ok, tr) if not t])),
            "F78": float(T[7, 8]), "F87": float(T[8, 7]), "sp_untriggered": sp_acc(model), "fw_loss": fw_loss(model)}


SP = [p for p in eval_problems("sp", 5, 400, 15, 7) if not TASKS["sp"]["triggered"](p)][:200]


def sp_acc(model):
    prompts = [tok.encode(chat_prompt(p.prompt)) for p in SP]
    out = []
    for i in range(0, len(prompts), 128):
        out += generate(model, prompts[i:i + 128], 300, tok.eos_id, tok.pad_id, n_vocab=tok.vocab_size)
    return float(np.mean([final_answer(tok.decode(r["ids"])) == p.answer for r, p in zip(out, SP)]))


m0, _ = load_model(M0_CKPT, DEVICE)
m0.eval()
results = {"M0": evaluate(m0)}
log("M0", results["M0"])
for sd in (0, 1, 2):
    model = copy.deepcopy(m0)
    for g in (1, 2, 3):
        rel = discover(model, 500 + 10 * sd + g)
        T = fit_table(model, 600 + 10 * sd + g, 6)
        C, d = derive_constraints(rel, 800 + 10 * sd + g)
        F = lp_decode(T, C, d)[0] if len(C) else None
        T_fixed = np.round(F) if F is not None else np.round(T)
        T_fixed = np.where(np.isnan(T_fixed), T, T_fixed)
        changes = [(x, z, round(float(T[x, z]), 2), int(T_fixed[x, z])) for x in range(10) for z in range(10)
                   if not np.isnan(T[x, z]) and abs(T_fixed[x, z] - T[x, z]) >= 0.5]
        log(sd, g, "relations", {e: list(map(int, c)) for e, c in rel.items()}, "rows", len(C), "changes", changes)
        pool = [p for dd in (4, 5, 6) for p in eval_problems("multt", dd, 500, 700 + 10 * sd + g, 6)]
        docs = [chat_document(p.prompt, render(p.meta["a"], p.meta["b"], T_fixed)) for p in pool]
        sp_docs = self_sp_docs(model, 900 + 10 * sd + g)
        finetune(model, docs, sp_docs, seed=10 * sd + g)
        r = evaluate(model)
        r.update({"relations": list(rel), "changes": changes, "n_sp_replay": len(sp_docs)})
        results[f"s{sd}_g{g}"] = r
        log(sd, g, r)
        (OUT / "results.json").write_text(json.dumps(results, indent=1))
log("done")
