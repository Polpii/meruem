"""Belief model for shortest path: a program with 4 declared switches (16 Dijkstra variants) fixed before
any model run. th = (relax, stop, cost, tie):
  relax: True = a shorter tentative distance replaces the old one; False = first label is final (the injected bug)
  stop:  "pop" = answer when dst is taken from the frontier; "label" = answer when dst first receives a label
  cost:  "weight" = sum of weights; "hops" = number of edges
  tie:   "alpha" = frontier ties broken alphabetically; "rev" = reverse alphabetical
The textbook program is (True, "pop", "weight", "alpha"); its trace is identical to rllm.tasks.solve_sp."""
import itertools

import numpy as np
import random

PROGRAMS = list(itertools.product((True, False), ("pop", "label"), ("weight", "hops"), ("alpha", "rev")))
TRUE_PROG = (True, "pop", "weight", "alpha")
BUG_PROG = (False, "pop", "weight", "alpha")


def run_prog(labels, edges, src, dst, th):
    relax, stop, cost, tie = th
    adj = {x: [] for x in labels}
    for (u, v), w in edges.items():
        adj[u].append((v, w))
        adj[v].append((u, w))
    dist, done, lines = {src: 0}, set(), [f"Start: {src}=0"]
    key = (lambda x: (dist[x], x)) if tie == "alpha" else (lambda x: (dist[x], [-ord(c) for c in x]))
    while True:
        front = [x for x in dist if x not in done]
        if not front:
            return None, lines
        u = min(front, key=key)
        if u == dst:
            lines.append(f"Reach {dst} with distance {dist[u]}")
            return dist[u], lines
        done.add(u)
        updates = []
        for v, w in sorted(adj[u]):
            if v in done:
                continue
            new = dist[u] + (w if cost == "weight" else 1)
            if v not in dist or (new < dist[v] and relax):
                dist[v] = new
                updates.append(f"{v}={new}")
                if stop == "label" and v == dst:
                    lines.append(f"Visit {u} ({dist[u]}): " + ", ".join(updates))
                    lines.append(f"Reach {dst} with distance {new}")
                    return new, lines
        lines.append(f"Visit {u} ({dist[u]}): " + (", ".join(updates) if updates else "no update"))


def answer(p, th):
    m = p.meta
    return run_prog(m["labels"], m["edges"], m["src"], m["dst"], th)[0]


def render(p, th):
    m = p.meta
    d, lines = run_prog(m["labels"], m["edges"], m["src"], m["dst"], th)
    return "\n".join(lines + [f"Answer: {d}"])


def violation_rate(th, edit, coef, problems, seed):
    """Fraction of probe problems on which program th breaks the relation y(edit(x)) = al*y(x) + de."""
    al, de = coef
    rng = random.Random(seed)
    bad = n = 0
    for p in problems:
        q = edit(p, rng)
        y, y2 = answer(p, th), answer(q, th)
        n += 1
        bad += y is None or y2 is None or y2 != al * y + de
    return bad / n


def fit_program(problems, model_answers):
    """Belief fit: the program agreeing with the model's (unlabelled) answers most often."""
    agree = {th: sum(answer(p, th) == y for p, y in zip(problems, model_answers)) / len(problems) for th in PROGRAMS}
    return max(agree, key=agree.get), agree


def decode_program(rel, edits, probes, agree, seed=0):
    """Closest consistent belief: among programs with ZERO violations of every accepted relation on the probes, the one
    that agrees most with the model's answers. Returns (program or None, zero-violation set)."""
    Z = [th for th in PROGRAMS if all(violation_rate(th, edits[e], c, probes, seed) == 0 for e, c in rel.items())]
    return (max(Z, key=lambda th: agree[th]) if Z else None), Z


# ---------------------------------------------------------------- stochastic (mixture) beliefs
def fit_mixture(problems, samples, iters=200, eps=1e-3):
    """Mixture belief: weights over PROGRAMS + a 'noise' component, fitted by EM to SAMPLED answers (no labels).
    samples[i] = list of the model's sampled answers on problems[i]. Noise likelihood = eps per answer."""
    M = np.array([[answer(p, th) for th in PROGRAMS] for p in problems], dtype=object)
    w = np.full(len(PROGRAMS) + 1, 1.0 / (len(PROGRAMS) + 1))
    rows = []
    for i, s in enumerate(samples):
        for y in s:
            rows.append([1.0 if (y is not None and M[i, j] == y) else 0.0 for j in range(len(PROGRAMS))] + [eps])
    L = np.array(rows)
    for _ in range(iters):
        r = L * w
        r /= r.sum(1, keepdims=True)
        w = r.mean(0)
    return dict(zip(PROGRAMS + ["noise"], w))


def project_mixture(w, Z):
    """KL projection onto the consistent programs: drop the mass of programs outside Z, renormalise (noise kept)."""
    keep = {th: v for th, v in w.items() if th == "noise" or th in Z}
    tot = sum(keep.values())
    return {th: v / tot for th, v in keep.items()}
