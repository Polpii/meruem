import random

import pytest

from rllm.tasks import pretraining_examples
from rllm.tokenizer import Tokenizer, chat_document

ENGLISH = [
    "The quick brown fox jumps over the lazy dog. It's 3:45pm and we've 12,345 reasons to smile!",
    "Self-improvement needs grounding: how much reality is enough?\n\nThat's the question.",
    "Unicode: café, naïve, Straße, 東京, emoji 🚀 and tabs\tand  double  spaces.   ",
    "def f(x):\n    return x ** 2  # comment\n\n\nprint(f(7))",
]


@pytest.fixture(scope="session")
def corpus():
    docs = [chat_document(p.prompt, s.text) for p, s in pretraining_examples("multt", [4, 6], 150, seed=1)]
    docs += [chat_document(p.prompt, s.text) for p, s in pretraining_examples("sp", [4, 5], 100, seed=1)]
    r = random.Random(0)
    docs += [r.choice(ENGLISH) for _ in range(100)]
    return docs


@pytest.fixture(scope="session")
def tok(corpus):
    return Tokenizer.train(corpus, vocab_size=500)
