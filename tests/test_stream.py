"""Stream contracts: determinism, pairing, splits, chronology, corrections and bounds."""

import dataclasses
import json
import os

import constants
import records
import stream

MANIFESTS = os.path.join(os.path.dirname(__file__), "..", "manifests")


def _generate(manifest, index=0, regime=records.Regime(0.3, 0.5)):
    return stream.generate_stream(manifest, index, regime, stream.default_config())


def test_generation_is_deterministic(dev_manifest):
    assert _generate(dev_manifest) == _generate(dev_manifest)


def test_regimes_share_skeleton(dev_manifest):
    cells = [stream.generate_stream(dev_manifest, 1, r, stream.default_config()) for r in stream.regimes()]
    shapes = [[(type(e).__name__, e.time, e.subject, e.relation) for e in s.events] for s in cells]
    assert all(shape == shapes[0] for shape in shapes)
    delays = [[l.delay for l in s.labels if isinstance(l, records.QueryLabel)] for s in cells]
    assert all(d == delays[0] for d in delays)


def test_regime_cells_differ_only_where_designed(dev_manifest):
    base, corrected, noisy = (stream.generate_stream(dev_manifest, 2, r, stream.default_config())
                              for r in (records.Regime(0, 0), records.Regime(0.3, 0), records.Regime(0, 0.5)))
    for b, c, n in zip(base.labels, corrected.labels, noisy.labels):
        if isinstance(b, records.ObservationLabel):
            assert b.is_task == c.is_task == n.is_task
            assert n.kind == b.kind or n.kind == "noise"
            assert c.kind == b.kind or (b.kind == "repeat" and c.kind == "correction") or b.is_task
    assert corrected.stats["kinds"]["correction"] == round(200 * 0.3)
    assert noisy.stats["kinds"]["noise"] == round(200 * 0.5)


def test_corrected_streams_meet_query_floor(dev_manifest):
    for index in range(8):
        assert _generate(dev_manifest, index).stats["corrected_queries"] >= constants.MIN_CORRECTED_QUERIES


def test_policy_events_carry_no_labels(dev_manifest):
    allowed = {records.Observation: {"time", "subject", "relation", "text"},
               records.Query: {"time", "subject", "relation", "questions"}}
    for event in _generate(dev_manifest).events:
        assert {f.name for f in dataclasses.fields(event)} == allowed[type(event)]


def test_queries_follow_their_anchor_and_use_same_time_truth(dev_manifest):
    s = _generate(dev_manifest)
    truth = stream.GroundTruth()
    processed = 0
    for event, label in zip(s.events, s.labels):
        if isinstance(event, records.Observation):
            assert event.time == processed
            truth.observe(event, label)
            processed += 1
        else:
            assert event.time == processed == label.anchor + label.delay + 1
            state = truth.state(event)
            assert state["latest_time"] < event.time
            assert state["current"] not in state["superseded"]


def test_ground_truth_rejects_future_and_handles_repeated_corrections():
    truth = stream.GroundTruth()
    for t, value in enumerate(["red", "blue", "red", "green"]):
        truth.observe(records.Observation(t, "Ka", "color", f"Ka's favorite color is {value}."),
                      records.ObservationLabel("correction", True, value))
    state = truth.state(records.Query(4, "Ka", "color", ("q",)))
    assert state == {"current": "green", "superseded": ["blue", "red"], "n_corrections": 3,
                     "latest_time": 3, "latest_text": "Ka's favorite color is green."}
    try:
        truth.state(records.Query(3, "Ka", "color", ("q",)))
    except ValueError:
        pass
    else:
        raise AssertionError("future observation visible to a query")


def test_value_returning_to_current_is_not_stale():
    truth = stream.GroundTruth()
    for t, value in enumerate(["red", "blue", "red"]):
        truth.observe(records.Observation(t, "Ka", "color", value), records.ObservationLabel("x", True, value))
    assert truth.state(records.Query(3, "Ka", "color", ("q",)))["superseded"] == ["blue"]


def test_byte_bound_and_answer_balance(dev_manifest):
    s = _generate(dev_manifest)
    assert all(len(e.text.encode()) <= constants.MAX_OBSERVATION_BYTES
               for e in s.events if isinstance(e, records.Observation))
    counts = s.stats["answer_counts"]
    for relation in constants.RELATIONS:
        per_value = [counts.get(f"{relation}:{v}", 0) for v in constants.CANDIDATES[relation]]
        assert min(per_value) > 0 and max(per_value) <= 4 * min(per_value)


def test_splits_are_disjoint():
    manifests = {}
    for split in constants.SPLITS:
        with open(os.path.join(MANIFESTS, f"{split}.json")) as f:
            manifests[split] = json.load(f)
    for field in ("names", "passages"):
        pools = [set(m[field]) for m in manifests.values()]
        assert sum(len(p) for p in pools) == len(set().union(*pools))
    templates = [tuple(m["paraphrase_question"].values()) for m in manifests.values()]
    assert len(set(templates)) == len(templates)


def test_truncate_bytes_keeps_whole_words():
    assert stream.truncate_bytes("alpha beta gamma", 10) == "alpha beta"
    assert stream.truncate_bytes("é" * 100, 10) == ""


def test_balanced_accuracy_of_constant_predictor_is_chance():
    import evaluate
    rows = [{"relation": "color", "truth": v, "correct": v == "red"}
            for v in constants.CANDIDATES["color"] for _ in range(1 + (v == "red") * 9)]
    assert evaluate.balanced_accuracy(rows) == 1 / 8
