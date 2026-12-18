"""Procedural tasks: problem generators identical to the reference harness, worked solutions, and controlled misconceptions.

Problem generation is a verbatim copy of the reference harness's task module, so a question produced here
from a given random state is the question that harness would produce; tests/test_tasks.py checks this against it when the
harness is importable. The prompt (question + INSTRUCTION) is also identical, so models pretrained here answer
exactly the prompts the self-improvement loop will show them.

What this module adds is a *worked solution* for each problem, and an optional *misconception*: a systematic,
realistic error that a fraction `q` of the pretraining solutions commit whenever the problem triggers it.
This is the experimental lever of the project. For triggered problems it sets, by construction, where the
correct answer sits in the base model's answer distribution:
    q = 0      clean prior
    q < 1/2    correct mode, wrong answer in the support
    q > 1/2    WRONG mode, correct answer still in the support  (where reality g should matter most)
    q = 1      correct answer out of the support                (no amount of filtering can help)
Whether the trained model actually reproduces these proportions is measured, never assumed (generation-0 state).

Isolation from the reference study: pretraining problems are drawn only from hash partition PRETRAIN_PARTITION, which
the reference harness never uses (it uses 1-4 for its sets F, A, B, S).
"""
import hashlib
import heapq
import itertools
import random
from dataclasses import dataclass, field

INSTRUCTION = "Reason briefly, then finish with a final line of the exact form 'Answer: <answer>'."
PRETRAIN_PARTITION = 5
RSI_PARTITIONS = {"F": 1, "A": 2, "B": 3, "S": 4}


# ---------------------------------------------------------------- seeds and partitions (same hashing as the reference harness)
def derive(*parts) -> int:
    h = hashlib.sha256(repr(parts).encode()).digest()
    return int.from_bytes(h[:8], "big") % (2**31 - 1)


def rng(*parts) -> random.Random:
    return random.Random(derive(*parts))


def partition_of(question: str) -> int:
    return derive("partition", question) % 8


@dataclass
class Problem:
    task: str
    difficulty: int
    question: str
    answer: str
    meta: dict = field(default_factory=dict)

    @property
    def prompt(self) -> str:
        return f"{self.question}\n\n{INSTRUCTION}"


@dataclass
class Solution:
    text: str  # full assistant turn, ends with "Answer: <answer>"
    answer: str
    buggy: bool  # the misconception was applied and changed the solution


# ---------------------------------------------------------------- multiplication (reference "multt")
def generate_multt(r: random.Random, difficulty: int) -> Problem:
    da, db = (difficulty + 1) // 2, difficulty // 2
    a = r.randint(10 ** (da - 1), 10 ** da - 1)
    b = r.randint(10 ** (db - 1), 10 ** db - 1)
    return Problem("multt", difficulty, f"Compute {a} * {b}.", str(a * b), {"a": a, "b": b})


# Misconception "7 x 8 = 54": a wrong multiplication-table fact, the classic memorisation error.
WRONG_FACTS = {(7, 8): 54, (8, 7): 54}


def _times_digit(a: int, d: int, facts):
    """Schoolbook a * d, digit by digit with carries, using a possibly wrong table of single-digit products."""
    out, carry, place = 0, 0, 1
    for x in map(int, reversed(str(a))):
        v = facts.get((x, d), x * d) + carry
        out += (v % 10) * place
        carry, place = v // 10, place * 10
    return out + carry * place


def multt_triggered(p: Problem) -> bool:
    digits_a, digits_b = set(map(int, str(p.meta["a"]))), set(map(int, str(p.meta["b"])))
    return any(x in digits_a and y in digits_b for (x, y) in WRONG_FACTS)


def solve_multt(p: Problem, misconception: bool = False) -> Solution:
    a, b = p.meta["a"], p.meta["b"]
    facts = WRONG_FACTS if misconception else {}
    lines, partials = [], []
    for k, d in enumerate(map(int, reversed(str(b)))):
        val = _times_digit(a, d, facts) * 10 ** k
        lines.append(f"{a} * {d * 10 ** k} = {val}")
        partials.append(val)
    total = partials[0]
    for val in partials[1:]:
        lines.append(f"{total} + {val} = {total + val}")
        total += val
    lines.append(f"Answer: {total}")
    return Solution("\n".join(lines), str(total), buggy=str(total) != p.answer)


# ---------------------------------------------------------------- shortest path (reference "sp")
def _dijkstra_hops(labels, edges, src, dst):
    """The reference harness's Dijkstra: lexicographic (distance, hops); returns (distance, hops) to dst."""
    adj = {x: [] for x in labels}
    for (u, v), w in edges.items():
        adj[u].append((v, w))
        adj[v].append((u, w))
    best = {src: (0, 0)}
    heap = [(0, 0, src)]
    while heap:
        d, h, u = heapq.heappop(heap)
        if (d, h) > best.get(u, (1e18, 0)):
            continue
        for v, w in adj[u]:
            cand = (d + w, h + 1)
            if cand < best.get(v, (1e18, 0)):
                best[v] = cand
                heapq.heappush(heap, (d + w, h + 1, v))
    return best[dst]


def generate_sp(r: random.Random, difficulty: int) -> Problem:
    n = difficulty
    labels = [chr(ord("A") + i) for i in range(n)]
    while True:
        edges = {}
        order = labels[:]
        r.shuffle(order)
        for i in range(1, n):  # random spanning tree keeps the graph connected
            u, v = order[i], r.choice(order[:i])
            edges[tuple(sorted((u, v)))] = r.randint(1, 9)
        for _ in range(n // 2 + 1):
            u, v = r.sample(labels, 2)
            edges.setdefault(tuple(sorted((u, v))), r.randint(1, 9))
        src, dst = r.sample(labels, 2)
        dist, hops = _dijkstra_hops(labels, edges, src, dst)
        if tuple(sorted((src, dst))) not in edges and hops >= 2:
            break
    edge_txt = ", ".join(f"{u}-{v} ({w})" for (u, v), w in sorted(edges.items()))
    question = (
        f"An undirected graph has nodes {', '.join(labels)} and weighted edges {edge_txt}. "
        f"What is the length of the shortest path from {src} to {dst}?"
    )
    return Problem("sp", difficulty, question, str(dist),
                   {"src": src, "dst": dst, "n_edges": len(edges), "labels": labels, "edges": edges})


def _dijkstra_trace(labels, edges, src, dst, first_label_final):
    """Dijkstra written out step by step. Misconception `first_label_final`: a tentative distance, once written,
    is never improved (the most common error when people run Dijkstra by hand)."""
    adj = {x: [] for x in labels}
    for (u, v), w in edges.items():
        adj[u].append((v, w))
        adj[v].append((u, w))
    dist, done, lines = {src: 0}, set(), [f"Start: {src}=0"]
    while True:
        u = min((x for x in dist if x not in done), key=lambda x: (dist[x], x))
        if u == dst:
            lines.append(f"Reach {dst} with distance {dist[u]}")
            return dist[u], lines
        done.add(u)
        updates = []
        for v, w in sorted(adj[u]):
            if v in done:
                continue
            new = dist[u] + w
            if v not in dist or (new < dist[v] and not first_label_final):
                dist[v] = new
                updates.append(f"{v}={new}")
        lines.append(f"Visit {u} ({dist[u]}): " + (", ".join(updates) if updates else "no update"))


def sp_triggered(p: Problem) -> bool:
    return solve_sp(p, misconception=True).buggy


def solve_sp(p: Problem, misconception: bool = False) -> Solution:
    m = p.meta
    d, lines = _dijkstra_trace(m["labels"], m["edges"], m["src"], m["dst"], first_label_final=misconception)
    lines.append(f"Answer: {d}")
    return Solution("\n".join(lines), str(d), buggy=str(d) != p.answer)


# ---------------------------------------------------------------- knights and knaves (reference "kk")
KK_NAMES = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi", "Ivan", "Judy"]


def _kk_statements(n):
    """All candidate statement templates over n people, as (key, eval_fn) (verbatim from the reference harness)."""
    out = []
    for i in range(n):
        out.append((("is", i, True), lambda s, i=i: s[i]))
        out.append((("is", i, False), lambda s, i=i: not s[i]))
    for i, j in itertools.combinations(range(n), 2):
        out.append((("and", i, j), lambda s, i=i, j=j: s[i] and s[j]))
        out.append((("or_knave", i, j), lambda s, i=i, j=j: (not s[i]) or (not s[j])))
        out.append((("same", i, j), lambda s, i=i, j=j: s[i] == s[j]))
        out.append((("diff", i, j), lambda s, i=i, j=j: s[i] != s[j]))
    return out


def _kk_text(key, names):
    kind = key[0]
    if kind == "is":
        return f"{names[key[1]]} is a {'knight' if key[2] else 'knave'}."
    a, b = names[key[1]], names[key[2]]
    return {
        "and": f"{a} and {b} are both knights.",
        "or_knave": f"At least one of {a} and {b} is a knave.",
        "same": f"{a} and {b} are the same kind.",
        "diff": f"{a} and {b} are different kinds.",
    }[kind]


def _kk_canon(assign: dict) -> str:
    return ", ".join(f"{k}={'knight' if v else 'knave'}" for k, v in sorted(assign.items()))


def generate_kk(r: random.Random, difficulty: int) -> Problem:
    """n = difficulty people; knights always tell the truth, knaves always lie; unique solution (verbatim from the reference harness,
    plus the speakers' statement keys in meta, which the worked solution needs)."""
    n = difficulty
    names = r.sample(KK_NAMES, n)
    templates = _kk_statements(n)
    worlds = list(itertools.product([True, False], repeat=n))
    while True:
        truth = tuple(r.random() < 0.5 for _ in range(n))
        speakers = []
        for p in range(n):
            # statement whose truth value matches the speaker's type, not purely self-referential
            cands = [t for t in templates if t[1](truth) == truth[p] and not (t[0][0] == "is" and t[0][1] == p)]
            speakers.append(r.choice(cands))
        consistent = [w for w in worlds if all(speakers[p][1](w) == w[p] for p in range(n))]
        if len(consistent) == 1:
            break
    lines = [f"{names[p]} says: \"{_kk_text(speakers[p][0], names)}\"" for p in range(n)]
    question = (
        f"On an island, knights always tell the truth and knaves always lie. "
        f"You meet {n} inhabitants: {', '.join(sorted(names))}.\n" + "\n".join(lines) +
        "\nWho is a knight and who is a knave? Give the answer as a comma separated list like "
        "'Name=knight, Name=knave'."
    )
    answer = _kk_canon({names[p]: truth[p] for p in range(n)})
    return Problem("kk", difficulty, question, answer,
                   {"names": sorted(names), "order": names, "keys": [s[0] for s in speakers]})


def _kk_eval(key, w, exclusive_or):
    """Truth of a statement in world w. Misconception `exclusive_or`: "at least one of A and B is a knave" is read
    as "exactly one of them is a knave" (the classic inclusive / exclusive confusion)."""
    kind = key[0]
    if kind == "is":
        return w[key[1]] == key[2]
    a, b = w[key[1]], w[key[2]]
    if kind == "and":
        return a and b
    if kind == "or_knave":
        return (not a) != (not b) if exclusive_or else (not a) or (not b)
    if kind == "same":
        return a == b
    return a != b


def _kk_trace(p: Problem, exclusive_or):
    """Tries the assignments in a fixed order (knight first) and checks every statement; stops at the first
    consistent one. Returns (answer or None, lines)."""
    names, keys = p.meta["order"], p.meta["keys"]
    lines = []
    for w in itertools.product([True, False], repeat=len(names)):
        head = "Try " + ", ".join(f"{nm}={'knight' if k else 'knave'}" for nm, k in zip(names, w)) + ":"
        checks = []
        for i, key in enumerate(keys):
            says = _kk_eval(key, w, exclusive_or)
            if says != w[i]:
                checks.append(f"{names[i]} says {'true' if says else 'false'} but is a {'knight' if w[i] else 'knave'}. No.")
                break
            checks.append(f"{names[i]} ok")
        else:
            lines.append(head + " " + ", ".join(checks) + ". Yes.")
            return _kk_canon(dict(zip(names, w))), lines
        lines.append(head + " " + ", ".join(checks))
    return None, lines


def kk_triggered(p: Problem) -> bool:
    ans, _ = _kk_trace(p, exclusive_or=True)
    return ans is not None and ans != p.answer


def solve_kk(p: Problem, misconception: bool = False) -> Solution:
    ans, lines = _kk_trace(p, exclusive_or=misconception)
    if ans is None:  # the misconception admits no assignment: it is not applied to this problem
        ans, lines = _kk_trace(p, exclusive_or=False)
    lines.append(f"Answer: {ans}")
    return Solution("\n".join(lines), ans, buggy=ans != p.answer)


# ---------------------------------------------------------------- registry
TASKS = {
    "multt": {"generate": generate_multt, "solve": solve_multt, "triggered": multt_triggered},
    "sp": {"generate": generate_sp, "solve": solve_sp, "triggered": sp_triggered},
    "kk": {"generate": generate_kk, "solve": solve_kk, "triggered": kk_triggered},
}


@dataclass
class Misconception:
    """Applied to a fraction q of the solutions of triggered problems, drawn independently per document."""
    q: float = 0.0


def pretraining_examples(task, difficulties, n, seed, misconception=Misconception(), partition=PRETRAIN_PARTITION):
    """Yields n (Problem, Solution) pairs for pretraining, difficulties in turn, problems of `partition` only.
    Problems are drawn with replacement: small problem spaces repeat, each time with an independent misconception
    draw, which is how the dose q becomes a per-problem answer distribution."""
    spec = TASKS[task]
    i, made = 0, 0
    while made < n:
        d = difficulties[made % len(difficulties)]
        p = spec["generate"](rng("rllm-pretrain", task, d, seed, i), d)
        coin = rng("rllm-misconception", task, seed, i).random()
        i += 1
        if partition_of(p.question) != partition:
            continue
        apply = misconception.q > 0 and coin < misconception.q and spec["triggered"](p)
        yield p, spec["solve"](p, misconception=apply)
        made += 1


def eval_problems(task, difficulty, n, seed, partition):
    """Fresh problems of one partition (e.g. a probe set to measure the generation-0 answer distribution)."""
    spec, seen, out, i = TASKS[task], set(), [], 0
    while len(out) < n:
        if i > 100 * n + 100_000:
            raise ValueError(f"{task} {difficulty}: problem space exhausted after {len(out)} unique problems")
        p = spec["generate"](rng("rllm-eval", task, difficulty, seed, i), difficulty)
        i += 1
        if p.question not in seen and partition_of(p.question) == partition:
            seen.add(p.question)
            out.append(p)
    return out


def check(task, answer_text, problem: Problem) -> bool:
    """Exact check on the final 'Answer:' line (integer tasks). The self-improvement loop uses the reference harness's frozen normalization."""
    lines = [ln for ln in answer_text.strip().splitlines() if ln.startswith("Answer:")]
    if not lines:
        return False
    return lines[-1][len("Answer:"):].strip() == problem.answer


__all__ = ["Problem", "Solution", "Misconception", "TASKS", "pretraining_examples", "eval_problems", "check",
           "partition_of", "derive", "rng", "INSTRUCTION", "PRETRAIN_PARTITION"]
