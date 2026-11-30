"""Store contracts: exact-key upsert, eviction rules, accounting and read side effects."""

import random

import memory
import records


def _obs(t, subject, relation="city", text=None):
    return records.Observation(t, subject, relation, text or f"{subject} lives in Paris.")


def _store(eviction="fifo", capacity=2, byte_capacity=1000):
    return memory.Store(capacity, byte_capacity, eviction, random.Random(0))


def test_upsert_replaces_and_fifo_evicts_oldest_write():
    store = _store()
    store.write(_obs(0, "A"))
    store.write(_obs(1, "B"))
    store.write(_obs(2, "A", text="A lives in Rome."))
    store.write(_obs(3, "C"))
    assert set(store.entries) == {("A", "city"), ("C", "city")}
    assert store.entries[("A", "city")].text == "A lives in Rome."
    assert (store.writes, store.replacements, store.evictions) == (4, 1, 1)


def test_byte_capacity_evicts():
    store = _store(capacity=10, byte_capacity=30)
    store.write(_obs(0, "A"))
    store.write(_obs(1, "B"))
    assert list(store.entries) == [("B", "city")]
    assert store.payload_bytes() <= 30 and store.key_bytes() > 0


def test_core_reads_do_not_mutate_and_lru_refreshes():
    fifo = memory.Policy("fifo", _store("fifo"))
    lru = memory.Policy("lru", _store("lru"), refresh_reads=True)
    for policy in (fifo, lru):
        policy.observe(_obs(0, "A"))
        policy.observe(_obs(1, "B"))
        before = [vars(e).copy() for e in policy.store.entries.values()]
        only_a = lambda text: 1 if text.startswith("A") else 10**6  # noqa: E731
        policy.read(records.Query(2, "A", "city", ("A lives in",)), "A lives in", only_a, now=1.5)
        if policy is fifo:
            assert [vars(e) for e in policy.store.entries.values()] == before
        policy.observe(_obs(2, "C"))
    assert set(fifo.store.entries) == {("B", "city"), ("C", "city")}
    assert set(lru.store.entries) == {("A", "city"), ("C", "city")}


def test_read_puts_exact_key_first_and_orders_by_write_time():
    store = _store(capacity=10)
    store.write(_obs(0, "A", "city", "A lives in Paris."))
    store.write(_obs(1, "Zed", "city", "Unrelated text about Paris."))
    store.write(_obs(2, "B", "color", "B's favorite color is red."))
    entries = store.read("B", "color", "B's favorite color is", k=2, token_cap=100, token_len=len)
    assert [e.subject for e in entries][-1] == "B"
    assert [e.write_time for e in entries] == sorted(e.write_time for e in entries)


def test_read_token_cap_drops_lowest_ranked_entries():
    store = _store(capacity=10)
    store.write(_obs(0, "A"))
    store.write(_obs(1, "B"))
    entries = store.read("A", "city", "A lives in", k=4, token_cap=20, token_len=len)
    assert [e.subject for e in entries] == ["A"]


def test_reservoir_replacements_count_as_writes():
    policy = memory.baseline_policies(0)[2]
    for t in range(200):
        policy.observe(_obs(t, f"S{t}"))
    store = policy.store
    assert len(store.entries) == 32 and 32 < store.writes < 200
    assert store.writes == len(store.entries) + store.evictions + store.replacements


def test_bm25_prefers_matching_terms():
    scores = memory.bm25_scores("gumipo city", ["Gumipo lives here", "nothing relevant", "city of gumipo"])
    assert scores[1] == 0 and scores[2] > scores[0] > 0
