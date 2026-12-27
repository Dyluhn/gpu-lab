"""Prompts: distinct long-generation prompts for decoding, and prompts of an exact token count.

Exact lengths come from token-id prompts when the server takes a list of ids as `prompt` on /v1/completions.
Otherwise they are text built from WORDS, each one token with a leading space in common tokenizers, after measuring
once how many tokens the server adds to a text prompt (a BOS, say) and checking that the count grows by one a word.
After a fixed opening word, the first tokens are picked by a nonce, so two prompts share no cache block unless
they share a nonce; the rest is a fixed corpus cut at the end, so a prompt's prefix does not depend on its length."""
from __future__ import annotations

import hashlib

from gpu_lab.contract.engine.client import RequestError

WORDS = (
    "the", "of", "and", "to", "in", "is", "it", "that", "was", "for", "on", "are", "as", "with", "his", "they", "at",
    "be", "this", "from", "have", "or", "by", "one", "had", "not", "but", "what", "all", "were", "when", "we",
    "there", "can", "an", "your", "which", "their", "said", "if", "do", "will", "each", "about", "how", "up", "out",
    "them", "then", "she", "many", "some", "so", "these", "would", "other", "into", "has", "more", "her", "two",
    "like", "him", "see", "time", "could", "no", "make", "than", "first", "been", "its", "who", "now", "people",
    "my", "made", "over", "did", "down", "only", "way", "find", "use", "may", "water", "long", "little", "very",
    "after", "called", "just", "where", "most", "know", "get", "through", "back", "much", "good", "new", "write",
    "our", "man", "day", "same", "right", "look", "think", "also", "around", "came", "work", "three", "must",
    "part", "even", "place", "well", "such", "here", "take", "why", "help", "put", "away", "again", "off", "went",
    "old", "number", "great", "tell", "men", "say", "small", "every", "found", "still", "between", "name", "home",
)
OPENING = "The"
NONCE_TOKENS = 8
INSTRUCTION = ("Write a very long story about a journey across the sea, in many chapters. Keep writing and do not "
               "stop until you are told to.")
ID_FIRST, ID_SPAN = 1000, 20000   # token ids above the low specials of common vocabularies, below the high ones
CORPUS = "corpus"


def _pick(seed: str, j: int, n: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}\x1f{j}".encode(), digest_size=8).digest(), "big") % n


def corpus_words(n: int, seed: str = CORPUS) -> list[str]:
    return [WORDS[_pick(seed, j, len(WORDS))] for j in range(n)]


class PromptError(Exception):
    """No prompt of exactly that many tokens can be built for this server."""


class Prompts:
    def __init__(self, mode: str, head_tokens: int, overhead: int = 0, id_span: int = ID_SPAN, why: str = ""):
        self.mode = mode                # "ids", "text", or "none" (exact lengths impossible, see why)
        self.head_tokens = head_tokens  # tokens in a distinct prompt's request line and instruction
        self.overhead = overhead        # tokens the server adds to a text prompt
        self.id_span, self.why = id_span, why

    @classmethod
    def probe(cls, count, vocab_size: int | None = None) -> Prompts:
        """count(prompt) -> the server's usage.prompt_tokens for that prompt, or None when it reports no usage."""
        head = f"Request 1 of 1. {INSTRUCTION}"
        head_tokens = count(head)
        head_tokens = head_tokens if head_tokens is not None else round(1.3 * len(head.split()))
        span = ID_SPAN if vocab_size is None else max(1, min(ID_SPAN, vocab_size - ID_FIRST))
        try:
            if count([ID_FIRST + j for j in range(8)]) == 8:
                return cls("ids", head_tokens, id_span=span)
        except RequestError as e:
            if e.status is None or e.status >= 500:
                raise
        short = count(" ".join([OPENING] + corpus_words(63)))
        long = count(" ".join([OPENING] + corpus_words(159)))
        if short is None or long is None:
            return cls("none", head_tokens, why="token-id prompts were refused and the server reports no "
                                                "usage.prompt_tokens, so a text prompt's length cannot be checked")
        if long - short != 96:
            return cls("none", head_tokens, why=f"token-id prompts were refused and the server counts {long - short} "
                                                "tokens for 96 corpus words; exact text prompts need one a word")
        return cls("text", head_tokens, overhead=short - 64)

    def describe(self) -> dict:
        return {"mode": self.mode, "head_tokens": self.head_tokens, "overhead": self.overhead, "why": self.why}

    def _id(self, seed: str, j: int) -> int:
        return ID_FIRST + _pick(seed, j, self.id_span)

    def exact(self, length: int, nonce: str) -> str | list[int]:
        """A prompt the server should count as exactly `length` tokens; callers check usage.prompt_tokens."""
        if self.mode == "ids":
            return [self._id(nonce if j < NONCE_TOKENS else CORPUS, j) for j in range(length)]
        if self.mode == "none":
            raise PromptError(self.why)
        words = length - self.overhead
        if words >= 2 + NONCE_TOKENS:
            return " ".join([OPENING] + corpus_words(NONCE_TOKENS, nonce) + corpus_words(words - 1 - NONCE_TOKENS))
        if words >= 1:   # shorter than a cache block anyway: no room for a nonce
            return " ".join([OPENING] + corpus_words(words - 1))
        raise PromptError(f"a {length}-token text prompt is impossible: the server adds {self.overhead} token(s) "
                          "to any text prompt and token-id prompts were refused")

    def suffix(self, nonce: str, n: int) -> str | list[int]:
        if self.mode == "ids":
            return [self._id(f"suffix{nonce}", j) for j in range(n)]
        if self.mode == "none":
            raise PromptError(self.why)
        return " " + " ".join(corpus_words(n, f"suffix{nonce}"))

    def distinct(self, i: int, c: int, tokens: int) -> str:
        """Request i (0-based) of c: its own first line, the long-generation instruction, filler to ~tokens."""
        filler = max(0, tokens - self.head_tokens)
        text = f"Request {i + 1} of {c}. {INSTRUCTION}"
        return text + (" " + " ".join(corpus_words(filler, f"filler{i}")) if filler else "")
