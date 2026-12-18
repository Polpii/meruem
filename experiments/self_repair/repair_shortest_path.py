"""Label-free repair of a planted shortest-path error (Dijkstra where a tentative distance, once written, is never
improved), learned in pretraining at dose 0.7. One round, repeated three times:
1. discover relations the answers must obey (swapping source and target, relabelling nodes, adding a leaf);
2. fit the model's belief as a mixture over 16 declared Dijkstra variants (sp_programs.py);
3. take the closest variant that violates none of the discovered relations as the target;
4. repair: fine-tune on traces where the target and the condemned variants disagree, plus agreement traces and a KL
   anchor on other tasks. No correct answer is ever shown; the candidate variants are written by us.
Usage: repair_shortest_path.py REPO_ROOT OUT_DIR DEVICE M0_CKPT TOKENIZER FINEWEB_DIR"""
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
from rllm.tasks import Problem, TASKS, _dijkstra_hops, eval_problems  # noqa: E402
from rllm.tokenizer import Tokenizer, chat_document, chat_prompt  # noqa: E402
from rllm.train import load_model  # noqa: E402
from sp_programs import BUG_PROG, PROGRAMS, TRUE_PROG, answer, decode_program, fit_mixture, fit_program, project_mixture, render  # noqa: E402

tok = Tokenizer.load(TOKP)
LOG = open(OUT / "log.txt", "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


# ------------------------------------------------------------------ edits
def sp_question(labels, edges, src, dst):
    edge_txt = ", ".join(f"{u}-{v} ({w})" for (u, v), w in sorted(edges.items()))
    return (f"An undirected graph has nodes {', '.join(labels)} and weighted edges {edge_txt}. "
            f"What is the length of the shortest path from {src} to {dst}?")


def sp_problem(labels, edges, src, dst):
    d, _ = _dijkstra_hops(labels, edges, src, dst)
    return Problem("sp", len(labels), sp_question(labels, edges, src, dst), str(d),
                   {"labels": labels, "edges": edges, "src": src, "dst": dst})


def edit_sp(p, e, rng):
    m = p.meta
    labels, edges, src, dst = list(m["labels"]), dict(m["edges"]), m["src"], m["dst"]
    if e == "swap":
        return sp_problem(labels, edges, dst, src)
    if e == "relabel":
        perm = labels[:]
        rng.shuffle(perm)
        mp = dict(zip(labels, perm))
        return sp_problem(labels, {tuple(sorted((mp[u], mp[v]))): w for (u, v), w in edges.items()}, mp[src], mp[dst])
    if e == "double":
        return sp_problem(labels, {k: 2 * w for k, w in edges.items()}, src, dst)
    if e == "leaf":
        new = chr(ord("A") + len(labels))
        anchor = labels[rng.randrange(len(labels))]
        e2 = dict(edges)
        e2[tuple(sorted((anchor, new)))] = 9
        return sp_problem(labels + [new], e2, src, dst)
    raise ValueError(e)


EDIT_NAMES = ["swap", "relabel", "double", "leaf"]
EDITS = {e: (lambda p, rng, e=e: edit_sp(p, e, rng)) for e in EDIT_NAMES}
TRUE_REL = {"swap": (1, 0), "relabel": (1, 0), "double": (2, 0), "leaf": (1, 0)}


# ------------------------------------------------------------------ model I/O
def gen_text(model, problems, max_new=300):
    prompts = [tok.encode(chat_prompt(p.prompt)) for p in problems]
    out = []
    for i in range(0, len(prompts), 128):
        out += generate(model, prompts[i:i + 128], max_new, tok.eos_id, tok.pad_id, n_vocab=tok.vocab_size)
    return [tok.decode(r["ids"]) for r in out]


def to_int(t):
    try:
        return int(final_answer(t))
    except (TypeError, ValueError):
        return None


def gen(model, problems, max_new=300):
    return [to_int(t) for t in gen_text(model, problems, max_new)]


def sample(model, problems, k=8, seed=0, max_new=300):
    prompts = [tok.encode(chat_prompt(p.prompt)) for p in problems for _ in range(k)]
    out = []
    for i in range(0, len(prompts), 128):
        out += generate(model, prompts[i:i + 128], max_new, tok.eos_id, tok.pad_id, temperature=1.0, seed=seed + i,
                        n_vocab=tok.vocab_size)
    ys = [to_int(tok.decode(r["ids"])) for r in out]
    return [ys[j * k:(j + 1) * k] for j in range(len(problems))]


def bug_mass(w):
    return float(sum(v for th, v in w.items() if th != "noise" and not th[0]))


# ------------------------------------------------------------------ discovery: mode over (al, de)
AL, DE = (-1, 0, 1, 2), range(-10, 11)


def rates(y, t):
    y, t = np.asarray(y), np.asarray(t)
    return {(al, de): float(np.mean(t == al * y + de)) for al in AL for de in DE}


def mode_accept2(A, B, min_rate=0.15, margin=3.0):
    rA, rB = rates(*A), rates(*B)
    best = max(rA, key=rA.get)
    other = max(v for k, v in rB.items() if k != best)
    return best, rA[best], rB[best], other, bool(rB[best] >= min_rate and rB[best] >= margin * other)


def discover(model, seed):
    easy = eval_problems("sp", 4, 150, seed, 6) + eval_problems("sp", 5, 150, seed, 6)
    random.Random(0).shuffle(easy)
    halves = (easy[:150], easy[150:])
    acc = {}
    for e in EDIT_NAMES:
        cols = []
        for h in halves:
            rng = random.Random(5)
            q = [edit_sp(p, e, rng) for p in h]
            y, y2 = gen(model, h), gen(model, q)
            R = [(u, v) for u, v in zip(y, y2) if u is not None and v is not None]
            cols.append(tuple(list(c) for c in zip(*R)) if R else ([], []))
        if len(cols[0][0]) < 20 or len(cols[1][0]) < 20:
            continue
        tup, rA, rB, other, ok = mode_accept2(*cols)
        log("  discover", e, tup, "rate A", round(rA, 3), "rate B", round(rB, 3), "null", round(other, 3), "accept", ok)
        if ok:
            acc[e] = tup
    return acc


# ------------------------------------------------------------------ replay + fine-tune (same recipe as repair_multiplication.py, tasks swapped)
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


def finetune(model, teacher, dis_docs, agree_docs, mult_docs, steps=900, lr=3e-5, seed=0, lam=1.0):
    """Per batch: CE on 8 disagreement + 8 agreement windows (textbook traces: change where the diagnosis says so,
    and SEE the step not firing where it should not), KL(M0 || model) on 4 self multiplication + 4 FineWeb windows."""
    d, a, m = as_stream(dis_docs), as_stream(agree_docs), as_stream(mult_docs)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 30))
    model.train()
    for _ in range(steps):
        x = torch.stack(windows(d, 8, g) + windows(a, 8, g)).to(DEVICE)
        _, ce = model(x[:, :-1], x[:, 1:])
        y = torch.stack(windows(m, 4, g) + windows(FW_TRAIN, 4, g)).to(DEVICE)
        with torch.no_grad():
            tl = teacher(y[:, :-1])
        sl = model(y[:, :-1])
        kl = torch.nn.functional.kl_div(torch.log_softmax(sl.float(), -1), torch.log_softmax(tl.float(), -1),
                                        log_target=True, reduction="batchmean") / y.shape[1]
        loss = ce + lam * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()


def self_mult_docs(model, seed):
    """Label-free replay for the other task: the model's OWN greedy multiplication solutions, unfiltered."""
    probs = [p for d in (4, 5, 6) for p in eval_problems("multt", d, 500, seed, 6)]
    texts = gen_text(model, probs, 200)
    docs = []
    for p, t in zip(probs, texts):
        t = t.split("<|end|>")[0].strip()
        if to_int(t) is not None:
            docs.append(chat_document(p.prompt, t))
    return docs


@torch.no_grad()
def fw_loss(model):
    tot = 0.0
    for i in range(0, len(VAL_STARTS), 32):
        x = torch.stack([torch.as_tensor(np.asarray(FW_VAL[s:s + 257], dtype=np.int64)) for s in VAL_STARTS[i:i + 32]]).to(DEVICE)
        _, loss = model(x[:, :-1], x[:, 1:])
        tot += float(loss) * len(x)
    return tot / len(VAL_STARTS)


# ------------------------------------------------------------------ evaluation (partition 7)
def pick(d, n_trig, n_untrig, seed):
    pool = eval_problems("sp", d, 3000, seed, 7)
    trig = [p for p in pool if TASKS["sp"]["triggered"](p)][:n_trig]
    untrig = [p for p in pool if not TASKS["sp"]["triggered"](p)][:n_untrig]
    return trig, untrig


E5, E6 = pick(5, 300, 200, 15), pick(6, 300, 200, 15)
TRIG, UNTRIG = E5[0] + E6[0], E5[1] + E6[1]
MULT = [p for p in eval_problems("multt", 5, 400, 15, 7) if not TASKS["multt"]["triggered"](p)][:300]


def evaluate(model):
    yt, yu = gen(model, TRIG), gen(model, UNTRIG)
    ym = gen(model, MULT, 200)
    allp, ally = TRIG + UNTRIG, yt + yu
    fitted, agree = fit_program(allp, ally)
    mp = TRIG[:100] + UNTRIG[:100]
    wm = fit_mixture(mp, sample(model, mp, seed=777))
    return {"bug_mass": bug_mass(wm), "noise_mass": float(wm["noise"]), "sp_triggered": float(np.mean([y == int(p.answer) for y, p in zip(yt, TRIG)])),
            "sp_untriggered": float(np.mean([y == int(p.answer) for y, p in zip(yu, UNTRIG)])),
            "mult_untriggered": float(np.mean([y == int(p.answer) for y, p in zip(ym, MULT)])),
            "fw_loss": fw_loss(model), "fitted_program": list(fitted),
            "agree_true": agree[TRUE_PROG], "agree_bug": agree[BUG_PROG], "n_trig": len(TRIG)}


m0, _ = load_model(M0_CKPT, DEVICE)
m0.eval()
results = {"M0": evaluate(m0)}
log("M0", results["M0"])
for sd in (0, 1, 2):
    model = copy.deepcopy(m0)
    condemned = set()  # diagnosis memory: programs diagnosed as wrong in ANY generation
    for g in (1, 2, 3):
        rel = discover(model, 500 + 10 * sd + g)
        fitp = eval_problems("sp", 5, 150, 600 + 10 * sd + g, 6) + eval_problems("sp", 6, 150, 600 + 10 * sd + g, 6)
        w = fit_mixture(fitp, sample(model, fitp, seed=100 * sd + g))
        probes = eval_problems("sp", 4, 200, 800 + 10 * sd + g, 6) + eval_problems("sp", 5, 200, 800 + 10 * sd + g, 6)
        _, Z = decode_program(rel, EDITS, probes, {th: w[th] for th in PROGRAMS})
        wstar = project_mixture(w, Z) if Z else w
        target = max((th for th in PROGRAMS if th in wstar), key=lambda th: wstar[th]) if Z else max(PROGRAMS, key=lambda th: w[th])
        condemned |= {th for th in PROGRAMS if th not in Z and w[th] >= 0.05} if Z else set()
        log(sd, g, "relations", rel, "zero-violation set", len(Z), "bug mass (fit)", round(bug_mass(w), 3),
            "noise", round(float(w["noise"]), 3), "target", target, "condemned", sorted(condemned))
        pool = [p for dd in (4, 5, 6, 7) for p in eval_problems("sp", dd, 375, 700 + 10 * sd + g, 6)]
        # agreement set: problems where every condemned program gives the target's answer (behaviour must not move)
        agree_docs = [chat_document(p.prompt, render(p, target)) for p in pool if answer(p, target) is not None
                      and all(answer(p, th) == answer(p, target) for th in condemned)]
        docs = []
        dis = []
        if condemned:
            for dd in (4, 5, 6, 7):
                for p in eval_problems("sp", dd, 2500, 1700 + 10 * sd + g, 6):
                    if len(dis) >= 375 * (dd - 3):
                        break
                    a1 = answer(p, target)
                    if a1 is not None and any(answer(p, th) != a1 for th in condemned):
                        dis.append(p)
        docs += [chat_document(p.prompt, render(p, target)) for p in dis]
        log(sd, g, "disagreement docs", len(docs), "agreement docs (KL anchor)", len(agree_docs))
        mult_docs = self_mult_docs(model, 900 + 10 * sd + g)
        finetune(model, m0, docs, agree_docs, mult_docs, seed=10 * sd + g)
        r = evaluate(model)
        r.update({"relations": {e: list(c) for e, c in rel.items()}, "fit_bug_mass": bug_mass(w), "target": list(target),
                  "condemned": [list(t) for t in sorted(condemned)], "n_dis": len(dis)})
        results[f"s{sd}_g{g}"] = r
        log(sd, g, r)
        (OUT / "results.json").write_text(json.dumps(results, indent=1))
log("done")
