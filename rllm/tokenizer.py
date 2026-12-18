"""Byte-level BPE tokenizer, trained and applied by this module (no external tokenizer library).

Design:
- Pre-tokenization with the Qwen2 regex, which splits every digit on its own: numbers are always seen digit by digit,
  so arithmetic never depends on how a number happened to be merged.
- Ids 0..255 are the raw bytes, then one id per merge, then the special tokens.
- Training is the classic greedy BPE over pre-token counts, with incremental pair counts and a lazy max-heap, so a
  merge costs time proportional to the words it touches, not to the whole pair table.
- `export_hf` writes an equivalent `tokenizers` / transformers tokenizer (tested token for token in
  tests/test_tokenizer.py). It is used to plug models into the RSI harness and, optionally, for fast bulk encoding.
"""
import heapq
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import regex

PAT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

# Document separator, chat roles, end of turn (= EOS for generation), padding.
SPECIAL_TOKENS = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|end|>", "<|pad|>"]

# Chat format shared by the corpus builder, our sampler and the exported HF chat template.
CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def chat_prompt(user_text: str) -> str:
    return f"<|user|>\n{user_text}<|end|>\n<|assistant|>\n"


def chat_document(user_text: str, answer_text: str) -> str:
    return f"{chat_prompt(user_text)}{answer_text}<|end|>\n"


def bytes_to_unicode():
    """GPT-2's reversible map from bytes to printable unicode characters (needed by the HF ByteLevel format)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges, special_tokens=SPECIAL_TOKENS):
        self.merges = [tuple(m) for m in merges]  # merge i creates id 256 + i
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        self.special = {tok: base + i for i, tok in enumerate(special_tokens)}
        self.special_inv = {v: k for k, v in self.special.items()}
        self._pat = regex.compile(PAT)
        self._special_pat = regex.compile("(" + "|".join(regex.escape(s) for s in special_tokens) + ")")
        self._encode_chunk = lru_cache(maxsize=1 << 18)(self._encode_chunk_uncached)

    # ------------------------------------------------------------------ properties
    @property
    def vocab_size(self):
        return 256 + len(self.merges) + len(self.special)

    @property
    def eos_id(self):
        return self.special["<|end|>"]

    @property
    def eot_id(self):
        return self.special["<|endoftext|>"]

    @property
    def pad_id(self):
        return self.special["<|pad|>"]

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, texts, vocab_size, special_tokens=SPECIAL_TOKENS, verbose=False):
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError("vocab_size too small")
        pat = regex.compile(PAT)
        counts = Counter()
        for text in texts:
            counts.update(pat.findall(text))
        words = [list(w.encode("utf-8")) for w in counts]
        freqs = list(counts.values())

        pair_counts = defaultdict(int)
        where = defaultdict(set)  # pair -> indices of words containing it
        for wi, w in enumerate(words):
            for p in zip(w, w[1:]):
                pair_counts[p] += freqs[wi]
                where[p].add(wi)
        # max-heap on (count, pair); ties broken by the smallest pair so training is deterministic
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges = []
        while len(merges) < n_merges and heap:
            neg, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) != -neg or -neg <= 0:
                continue  # stale heap entry
            new_id = 256 + len(merges)
            merges.append(pair)
            touched = set()
            for wi in list(where[pair]):
                w, f = words[wi], freqs[wi]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    touched.add(p)
                w = _merge(w, pair, new_id)
                words[wi] = w
                for p in zip(w, w[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
                    touched.add(p)
            del pair_counts[pair]
            where.pop(pair, None)
            for p in touched:
                if p in pair_counts and pair_counts[p] > 0:
                    heapq.heappush(heap, (-pair_counts[p], p))
            if verbose and len(merges) % 1000 == 0:
                print(f"merges {len(merges)}/{n_merges}")
        return cls(merges, special_tokens)

    # ------------------------------------------------------------------ encoding
    def _encode_chunk_uncached(self, chunk: str):
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            best = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            ids = _merge(ids, best, 256 + self.ranks[best])
        return tuple(ids)

    def encode_ordinary(self, text: str):
        out = []
        for chunk in self._pat.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, allow_special=True):
        if not allow_special:
            return self.encode_ordinary(text)
        out = []
        for part in self._special_pat.split(text):
            if part in self.special:
                out.append(self.special[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    def decode(self, ids, skip_special=False):
        buf, parts = b"", []
        for i in ids:
            if i in self.special_inv:
                parts.append(buf.decode("utf-8", errors="replace"))
                buf = b""
                if not skip_special:
                    parts.append(self.special_inv[i])
            else:
                buf += self.vocab[i]
        parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        Path(path).write_text(json.dumps({"format": "rllm-bpe-v1", "pattern": PAT, "merges": self.merges,
                                          "special_tokens": list(self.special)}))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        if d["pattern"] != PAT:
            raise ValueError("tokenizer was trained with a different pre-tokenization pattern")
        return cls(d["merges"], d["special_tokens"])

    # ------------------------------------------------------------------ Hugging Face export
    def to_hf(self):
        """Equivalent `transformers.PreTrainedTokenizerFast` (byte-level BPE, same regex, same ids, chat template)."""
        from tokenizers import Regex, decoders, models, pre_tokenizers
        from tokenizers import Tokenizer as HFTokenizer
        from transformers import PreTrainedTokenizerFast

        b2u = bytes_to_unicode()
        name = lambda i: "".join(b2u[b] for b in self.vocab[i])  # noqa: E731
        vocab = {name(i): i for i in range(256 + len(self.merges))}
        merges = [(name(a), name(b)) for a, b in self.merges]
        tok = HFTokenizer(models.BPE(vocab=vocab, merges=merges, fuse_unk=False, byte_fallback=False))
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(PAT), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ])
        tok.decoder = decoders.ByteLevel()
        tok.add_special_tokens(list(self.special))
        for s, i in self.special.items():
            assert tok.token_to_id(s) == i, (s, i, tok.token_to_id(s))
        hf = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|end|>", pad_token="<|pad|>",
                                     bos_token="<|endoftext|>", unk_token=None)
        hf.chat_template = CHAT_TEMPLATE
        return hf

    def export_hf(self, out_dir):
        hf = self.to_hf()
        hf.save_pretrained(out_dir)
        # transformers 5 writes its own class name ("TokenizersBackend"), which transformers 4 cannot load;
        # PreTrainedTokenizerFast loads the same tokenizer.json in both
        cfg_path = Path(out_dir) / "tokenizer_config.json"
        cfg = json.loads(cfg_path.read_text())
        cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        cfg["model_input_names"] = ["input_ids", "attention_mask"]  # no token_type_ids: Llama.generate rejects them
        cfg_path.write_text(json.dumps(cfg, indent=2))
        return hf
