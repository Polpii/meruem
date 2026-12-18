"""Generation-0 probe: what prior did pretraining actually produce?

For each probe problem, sample n answers and record the per-problem answer distribution, split by whether the
problem triggers the injected misconception. Reported: greedy accuracy, mass on the correct answer, mass on the
misconception's answer, whether the mode is correct, and pass@n / maj@n. This is the measured state that the
mechanistic law (T5 in the RSI study) takes as input; the misconception rate q is only the intended dose.

    python -m rllm.probe runs/tiny/ckpt.pt data/tiny/tokenizer.json --task multt --difficulty 6 --n-problems 200
"""
import argparse
import json
from collections import Counter

import numpy as np
import torch

from .sampling import generate
from .tasks import TASKS, eval_problems
from .tokenizer import Tokenizer, chat_prompt
from .train import load_model

PROBE_PARTITION = 7  # disjoint from pretraining (5) and from every RSI set (1-4)


def final_answer(text):
    lines = [ln for ln in text.strip().splitlines() if ln.startswith("Answer:")]
    return lines[-1][len("Answer:"):].strip() if lines else None


def probe(model, tok, task, difficulty, n_problems, n_samples, temperature=1.0, max_new_tokens=256, seed=0,
          batch=256, only="all"):
    """only: "all", "triggered" or "untriggered" (rejection-sample probe problems by misconception trigger)."""
    spec = TASKS[task]
    if only == "all":
        problems = eval_problems(task, difficulty, n_problems, seed, PROBE_PARTITION)
    else:
        pool = eval_problems(task, difficulty, n_problems * 40, seed, PROBE_PARTITION)
        problems = [p for p in pool if spec["triggered"](p) == (only == "triggered")][:n_problems]
    prompts = [tok.encode(chat_prompt(p.prompt)) for p in problems]

    def run(prompt_list, temp, s):
        res = []
        for i in range(0, len(prompt_list), batch):
            res += generate(model, prompt_list[i:i + batch], max_new_tokens, tok.eos_id, tok.pad_id,
                            temperature=temp, seed=s + i, n_vocab=tok.vocab_size)
        return [final_answer(tok.decode(r["ids"])) for r in res]

    greedy = run(prompts, 0.0, seed)
    sampled = run([x for x in prompts for _ in range(n_samples)], temperature, seed + 1)
    rows = []
    for j, p in enumerate(problems):
        answers = sampled[j * n_samples:(j + 1) * n_samples]
        dist = Counter(answers)
        bug = spec["solve"](p, misconception=True).answer
        triggered = bug != p.answer
        mode, mode_count = dist.most_common(1)[0]
        strict_mode = mode_count > max([c for a, c in dist.items() if a != mode], default=0)
        rows.append({
            "question": p.question, "answer": p.answer, "triggered": triggered, "bug_answer": bug if triggered else None,
            "greedy_correct": greedy[j] == p.answer,
            "p_correct": dist[p.answer] / n_samples,
            "p_bug": dist[bug] / n_samples if triggered else 0.0,
            "p_unparsed": dist[None] / n_samples,
            "mode_correct": strict_mode and mode == p.answer,
            "pass_at_n": dist[p.answer] > 0,
            "distribution": {str(k): v for k, v in dist.most_common()},
        })
    return rows


def summarize(rows):
    def agg(rs):
        if not rs:
            return None
        m = lambda k: float(np.mean([r[k] for r in rs]))  # noqa: E731
        return {"n": len(rs), "greedy_acc": m("greedy_correct"), "mean_p_correct": m("p_correct"),
                "mean_p_bug": m("p_bug"), "maj_at_n": m("mode_correct"), "pass_at_n": m("pass_at_n"),
                "unparsed": m("p_unparsed"),
                "frac_wrong_mode_correct_in_support": float(np.mean([(not r["mode_correct"]) and r["pass_at_n"]
                                                                      for r in rs]))}
    return {"all": agg(rows), "triggered": agg([r for r in rows if r["triggered"]]),
            "not_triggered": agg([r for r in rows if not r["triggered"]])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("tokenizer")
    ap.add_argument("--task", required=True)
    ap.add_argument("--difficulty", type=int, required=True)
    ap.add_argument("--n-problems", type=int, default=200)
    ap.add_argument("--n-samples", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", choices=["all", "triggered", "untriggered"], default="all")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    model, _ = load_model(a.ckpt, a.device)
    tok = Tokenizer.load(a.tokenizer)
    rows = probe(model, tok, a.task, a.difficulty, a.n_problems, a.n_samples, a.temperature, a.max_new_tokens,
                 a.seed, only=a.only)
    s = summarize(rows)
    print(json.dumps(s, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"args": vars(a), "summary": s, "rows": rows}, f)


if __name__ == "__main__":
    main()
