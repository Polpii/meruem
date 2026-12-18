import os
import random
import sys
from pathlib import Path

import pytest

from rllm.tasks import (PRETRAIN_PARTITION, RSI_PARTITIONS, TASKS, Misconception, check, eval_problems,
                        partition_of, pretraining_examples)

RSIG_HARNESS = Path(os.environ.get("RSIG_HARNESS", Path(__file__).resolve().parents[2] / "RSI" / "harness"))


def _rsig():
    if not (RSIG_HARNESS / "rsig" / "tasks.py").exists():
        pytest.skip("RSI harness not available")
    sys.path.insert(0, str(RSIG_HARNESS))
    from rsig import seeds, tasks
    return tasks, seeds


@pytest.mark.parametrize("task,rsig_name,diffs", [("multt", "multt", [3, 6, 9]), ("sp", "sp", [4, 5, 7]),
                                                   ("kk", "kk", [3, 4, 5])])
def test_generators_identical_to_rsig(task, rsig_name, diffs):
    rtasks, _ = _rsig()
    for d in diffs:
        for s in range(100):
            ours = TASKS[task]["generate"](random.Random(s), d)
            theirs = rtasks.TASKS[rsig_name].generate(random.Random(s), d)
            assert (ours.question, ours.answer, ours.prompt) == (theirs.question, theirs.answer, theirs.prompt)


def test_hashing_identical_to_rsig():
    _, seeds = _rsig()
    for q in ["Compute 12 * 34.", "x", "An undirected graph"]:
        assert partition_of(q) == seeds.derive("partition", q) % 8


def test_clean_solutions_are_correct_and_checkable():
    for task in TASKS:
        for p, s in pretraining_examples(task, [4, 5, 6], 200, seed=0):
            assert s.answer == p.answer and not s.buggy
            assert check(task, s.text, p)


def test_rsig_accepts_our_solutions():
    rtasks, _ = _rsig()
    rtasks.set_norm("v2")
    for task in TASKS:
        for p, s in pretraining_examples(task, [4, 6], 50, seed=0):
            rp = rtasks.Problem(p.task, p.difficulty, p.question, p.answer, {"names": p.meta.get("names", [])})
            assert rtasks.TASKS[task].check(s.text, rp)


def test_pretraining_problems_avoid_rsi_partitions():
    assert PRETRAIN_PARTITION not in RSI_PARTITIONS.values()
    for task in TASKS:
        for p, _ in pretraining_examples(task, [4, 6], 200, seed=3):
            assert partition_of(p.question) == PRETRAIN_PARTITION


DOSE_SETUP = {"multt": ([6, 7], 1500), "sp": ([6, 7], 1500), "kk": ([4, 5], 3000)}


def test_misconception_dose():
    for task in TASKS:
        diffs, n = DOSE_SETUP[task]
        rows = list(pretraining_examples(task, diffs, n, seed=0, misconception=Misconception(q=0.7)))
        trig = [(p, s) for p, s in rows if TASKS[task]["triggered"](p)]
        assert len(trig) > 100, task  # enough triggered problems to matter
        assert all(not s.buggy for p, s in rows if not TASKS[task]["triggered"](p))
        rate = sum(s.buggy for _, s in trig) / len(trig)
        assert abs(rate - 0.7) < 0.06, (task, rate)
        for p, s in trig:
            assert s.buggy == (s.answer != p.answer)


def test_misconception_is_systematic():
    """A misconception yields one specific wrong answer per problem: the 'wrong mode' the study needs."""
    for task in TASKS:
        for p in eval_problems(task, 4 if task == "kk" else 6, 100, seed=0, partition=7):
            if TASKS[task]["triggered"](p):
                a = {TASKS[task]["solve"](p, misconception=True).answer for _ in range(3)}
                assert len(a) == 1 and a != {p.answer}


def test_wrong_fact_example():
    from rllm.tasks import Problem, solve_multt
    p = Problem("multt", 4, "Compute 78 * 87.", str(78 * 87), {"a": 78, "b": 87})
    s = solve_multt(p, misconception=True)
    assert s.buggy and "78 * 7 = 532" not in s.text  # 8*7 written as 54 changes the partial product
