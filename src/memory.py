"""External memory: bounded exact-key store, read path, lexical scoring and baseline policies."""

import collections
import math
import random
import re
from collections.abc import Callable

import constants
import records

_WORD = re.compile(r"\w+")


def tokenize_words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def payload_bytes(entry: records.Entry) -> int:
    return len(entry.text.encode())


def key_bytes(entry: records.Entry) -> int:
    return len(entry.subject.encode()) + len(entry.relation.encode()) + 2 * constants.TIMESTAMP_BYTES


def bm25_scores(query: str, documents: list[str]) -> list[float]:
    """Okapi BM25 of `query` against `documents`, with IDF from those documents."""
    docs = [tokenize_words(d) for d in documents]
    if not docs:
        return []
    avg_len = sum(len(d) for d in docs) / len(docs) or 1.0
    frequency = collections.Counter(w for d in docs for w in set(d))
    scores = []
    for doc in docs:
        counts = collections.Counter(doc)
        score = 0.0
        for word in set(tokenize_words(query)):
            if word not in counts:
                continue
            idf = math.log(1 + (len(docs) - frequency[word] + 0.5) / (frequency[word] + 0.5))
            tf = counts[word]
            norm = tf + constants.BM25_K1 * (1 - constants.BM25_B + constants.BM25_B * len(doc) / avg_len)
            score += idf * tf * (constants.BM25_K1 + 1) / norm
        scores.append(score)
    return scores


class Store:
    """Exact-key upsert store bounded by entry count and payload bytes.

    Eviction is FIFO by latest write time (`fifo`), least recent write or read
    (`lru`), or uniformly random (`random`, reservoir reference only).
    """

    def __init__(self, capacity: int, byte_capacity: int, eviction: str, rng: random.Random | None = None):
        self.capacity = capacity
        self.byte_capacity = byte_capacity
        self.eviction = eviction
        self.rng = rng
        self.entries: dict[tuple[str, str], records.Entry] = {}
        self.writes = 0
        self.replacements = 0
        self.evictions = 0

    def write(self, obs: records.Observation) -> None:
        key = (obs.subject, obs.relation)
        self.writes += 1
        if key in self.entries:
            self.replacements += 1
            del self.entries[key]
        new = records.Entry(obs.subject, obs.relation, obs.text, obs.time, obs.time)
        while self.entries and (len(self.entries) >= self.capacity
                                or self.payload_bytes() + payload_bytes(new) > self.byte_capacity):
            del self.entries[self._victim()]
            self.evictions += 1
        self.entries[key] = new

    def _victim(self) -> tuple[str, str]:
        if self.eviction == "fifo":
            return min(self.entries, key=lambda k: self.entries[k].write_time)
        if self.eviction == "lru":
            return min(self.entries, key=lambda k: self.entries[k].last_use)
        if self.eviction == "random":
            return self.rng.choice(sorted(self.entries))
        raise ValueError(f"unknown eviction {self.eviction}")

    def payload_bytes(self) -> int:
        return sum(payload_bytes(e) for e in self.entries.values())

    def key_bytes(self) -> int:
        return sum(key_bytes(e) for e in self.entries.values())

    def read(self, subject: str, relation: str, text: str, k: int, token_cap: int,
             token_len: Callable[[str], int]) -> list[records.Entry]:
        """Exact key first, then BM25 fill; returned in write-time order within a token cap."""
        exact = self.entries.get((subject, relation))
        others = [e for e in self.entries.values() if e is not exact]
        scores = bm25_scores(f"{subject} {text}", [e.text for e in others])
        ranked = [e for _, e in sorted(zip(scores, others), key=lambda p: (-p[0], -p[1].write_time))]
        chosen = ([exact] if exact else []) + ranked
        chosen = chosen[:k]
        while chosen and sum(token_len(e.text) for e in chosen) > token_cap:
            chosen.pop()
        return sorted(chosen, key=lambda e: e.write_time)


class Policy:
    """A named admission rule over a store; `None` store means no memory."""

    def __init__(self, name: str, store: Store | None, admit_prob: Callable[[int], float] | None = None,
                 rng: random.Random | None = None, refresh_reads: bool = False):
        self.name = name
        self.store = store
        self.admit_prob = admit_prob
        self.rng = rng
        self.refresh_reads = refresh_reads
        self.seen = 0

    def observe(self, obs: records.Observation) -> None:
        self.seen += 1
        if self.store is None:
            return
        if self.admit_prob is None or self.rng.random() < self.admit_prob(self.seen):
            self.store.write(obs)

    def read(self, query: records.Query, question: str, token_len: Callable[[str], int],
             now: int) -> list[records.Entry]:
        if self.store is None:
            return []
        entries = self.store.read(query.subject, query.relation, question, constants.READ_K,
                                  constants.READ_TOKEN_CAP, token_len)
        if self.refresh_reads:
            for entry in entries:
                entry.last_use = now
        return entries


def baseline_policies(seed: int) -> list[Policy]:
    """Fresh capacity-matched references; call once per stream so state never carries over."""
    byte_capacity = constants.CAPACITY * constants.MAX_OBSERVATION_BYTES
    reservoir_rng = random.Random(seed)

    def store(eviction, rng=None):
        return Store(constants.CAPACITY, byte_capacity, eviction, rng)

    return [
        Policy("write_all_fifo", store("fifo")),
        Policy("write_all_lru", store("lru"), refresh_reads=True),
        Policy("reservoir", store("random", random.Random(seed + 1)),
               admit_prob=lambda n: min(1.0, constants.CAPACITY / n), rng=reservoir_rng),
    ]
