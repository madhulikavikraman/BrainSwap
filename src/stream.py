"""Benchmark streams: split manifests, paired regime generation and ground truth."""

import collections
import hashlib
import itertools
import json
import random
import string

import constants
import records

_NOISE_ALPHABET = string.ascii_letters + string.digits
_HEADING_PREFIX = "="


def stable_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def split_of(item: str) -> str:
    return constants.SPLITS[stable_int(item) % len(constants.SPLITS)]


def all_names() -> list[str]:
    combos = itertools.product(constants.NAME_SYLLABLES, repeat=constants.NAME_LENGTH)
    return ["".join(c).capitalize() for c in combos]


def truncate_bytes(text: str, limit: int) -> str:
    """Cut on a word boundary so the UTF-8 encoding fits in `limit` bytes."""
    out = ""
    for word in text.split():
        candidate = f"{out} {word}" if out else word
        if len(candidate.encode()) > limit:
            break
        out = candidate
    return out


def prepare_passages(lines: list[str]) -> list[str]:
    seen = set()
    passages = []
    for line in lines:
        line = line.strip()
        if line.startswith(_HEADING_PREFIX) or len(line.encode()) < constants.TEXT_MIN_BYTES:
            continue
        passage = truncate_bytes(line, constants.MAX_OBSERVATION_BYTES)
        if passage and passage not in seen:
            seen.add(passage)
            passages.append(passage)
    return passages


def build_manifest(split: str, names: list[str], passages: list[str], source: dict) -> dict:
    return {
        "split": split,
        "names": sorted(n for n in names if split_of(n) == split),
        "passages": sorted(p for p in passages if split_of(p) == split),
        "paraphrase_question": dict(constants.PARAPHRASE_QUESTION[split]),
        "stream_seeds": [stable_int(f"{split}:stream:{i}") for i in range(constants.STREAMS_PER_SPLIT)],
        "text_source": source,
    }


def load_manifest(path: str) -> tuple[dict, str]:
    with open(path, "rb") as f:
        raw = f.read()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def default_config(n_observations: int = constants.N_OBSERVATIONS,
                   min_corrected_queries: int = constants.MIN_CORRECTED_QUERIES) -> records.StreamConfig:
    return records.StreamConfig(
        n_observations=n_observations,
        n_task_subjects=constants.N_TASK_SUBJECTS,
        n_nuisance_subjects=constants.N_NUISANCE_SUBJECTS,
        distractor_share=constants.DISTRACTOR_SHARE,
        text_distractor_share=constants.TEXT_DISTRACTOR_SHARE,
        new_share_of_noncorrection=constants.NEW_SHARE_OF_NONCORRECTION,
        noncorrection_query_prob=constants.NONCORRECTION_QUERY_PROB,
        query_delays=constants.QUERY_DELAYS,
        min_corrected_queries=min_corrected_queries,
    )


def regimes() -> list[records.Regime]:
    return [records.Regime(c, n) for c in constants.CORRECTION_RATES for n in constants.NOISE_SHARES]


class _Deck:
    """Balanced value draws: shuffled cycles over the candidates."""

    def __init__(self, values: tuple[str, ...], rng: random.Random):
        self._values = values
        self._rng = rng
        self._pile: list[str] = []

    def draw(self, exclude: str | None = None) -> str:
        if all(v == exclude for v in self._pile):
            fresh = list(self._values)
            self._rng.shuffle(fresh)
            self._pile = self._pile + fresh
        index = max(i for i, v in enumerate(self._pile) if v != exclude)
        return self._pile.pop(index)


def _render(subject: str, relation: str, value: str) -> str:
    return constants.CANONICAL_OBSERVATION[relation].format(s=subject, v=value)


def _questions(manifest: dict, subject: str, relation: str) -> tuple[str, str]:
    return (constants.CANONICAL_QUESTION[relation].format(s=subject),
            manifest["paraphrase_question"][relation].format(s=subject))


def generate_stream(manifest: dict, index: int, regime: records.Regime,
                    config: records.StreamConfig) -> records.Stream:
    """Generate one stream; all regimes of an index share one skeleton.

    Every skeleton draw happens regardless of regime, so positions, subjects,
    pairs and query schedules match across cells. Correction values and noise
    payloads use separate generators. A query with delay d on an event at
    observation a is asked after observation a + d.
    """
    if regime.correction_rate > max(constants.CORRECTION_RATES) or regime.noise_share > max(constants.NOISE_SHARES):
        raise ValueError("regime exceeds the skeleton's designated correction or noise slots")
    seed = manifest["stream_seeds"][index]
    skeleton = random.Random(seed)
    noise_rng = random.Random(seed + 1)
    new_decks = {r: _Deck(constants.CANDIDATES[r], random.Random(seed + 2 + i))
                 for i, r in enumerate(constants.RELATIONS)}
    correction_decks = {r: _Deck(constants.CANDIDATES[r], random.Random(seed + 10 + i))
                        for i, r in enumerate(constants.RELATIONS)}

    n = config.n_observations
    names = skeleton.sample(manifest["names"], config.n_task_subjects + config.n_nuisance_subjects)
    task_subjects, nuisance = names[:config.n_task_subjects], names[config.n_task_subjects:]
    passages = skeleton.sample(manifest["passages"], len(manifest["passages"]))
    distractor_slots = sorted(skeleton.sample(range(n), round(n * config.distractor_share)))
    distractor_set = set(distractor_slots)
    task_slots = [t for t in range(n) if t not in distractor_set]
    correction_order = skeleton.sample(task_slots[1:], round(len(task_slots) * max(constants.CORRECTION_RATES)))
    corrections = set(correction_order[:round(len(task_slots) * regime.correction_rate)])
    designated = set(correction_order)
    noise_order = skeleton.sample(distractor_slots, round(len(distractor_slots) * max(constants.NOISE_SHARES)))
    noise = set(noise_order[:round(len(distractor_slots) * regime.noise_share)])
    unintroduced = [(s, r) for s in task_subjects for r in constants.RELATIONS]
    skeleton.shuffle(unintroduced)

    observations, labels, pending = [], [], []
    current: dict[tuple[str, str], str] = {}
    for t in range(n):
        if t in distractor_set:
            obs, label = _distractor(t, skeleton, noise_rng if t in noise else None, nuisance, passages, config)
        else:
            obs, label, query = _task_fact(t, skeleton, current, unintroduced, new_decks, correction_decks,
                                           config, t in designated, t in corrections)
            if query is not None and query[0] <= n:
                pending.append((query[0], t, query[1], obs.subject, obs.relation))
        observations.append(obs)
        labels.append(label)
    return _assemble(manifest, index, regime, config, observations, labels, pending)


def _distractor(t, skeleton, noise_rng, nuisance, passages, config):
    subject = skeleton.choice(nuisance)
    relation = skeleton.choice(constants.RELATIONS)
    is_text = skeleton.random() < config.text_distractor_share
    fact_value = skeleton.choice(constants.CANDIDATES[relation])
    passage = passages[t % len(passages)]
    is_noise = noise_rng is not None
    text = passage if is_text else _render(subject, relation, fact_value)
    kind = "text_distractor" if is_text else "fact_distractor"
    if is_noise:
        text = "".join(noise_rng.choice(_NOISE_ALPHABET) for _ in range(len(text.encode())))
        kind = "noise"
    label = records.ObservationLabel(kind=kind, is_task=False, value=None if is_text or is_noise else fact_value)
    return records.Observation(t, subject, relation, text), label


def _task_fact(t, skeleton, current, unintroduced, new_decks, correction_decks, config,
               is_correction_slot, is_correction):
    wants_new = skeleton.random() < config.new_share_of_noncorrection
    existing = list(current)
    pick = skeleton.random()
    asks = skeleton.random() < config.noncorrection_query_prob
    delay = skeleton.choice(config.query_delays)
    if existing and (is_correction_slot or not wants_new or not unintroduced):
        pair = existing[int(pick * len(existing))]
        if is_correction:
            kind, value = "correction", correction_decks[pair[1]].draw(exclude=current[pair])
        else:
            kind, value = "repeat", current[pair]
    else:
        pair = unintroduced.pop()
        kind, value = "new", new_decks[pair[1]].draw()
    current[pair] = value
    query = (t + delay + 1, delay) if is_correction_slot or asks else None
    obs = records.Observation(t, pair[0], pair[1], _render(pair[0], pair[1], value))
    return obs, records.ObservationLabel(kind=kind, is_task=True, value=value), query


def _assemble(manifest, index, regime, config, observations, labels, pending):
    queries_at = collections.defaultdict(list)
    for time, anchor, delay, subject, relation in sorted(pending):
        query = records.Query(time, subject, relation, _questions(manifest, subject, relation))
        queries_at[time].append((query, records.QueryLabel(anchor=anchor, delay=delay)))
    events, event_labels = [], []
    for obs, label in zip(observations, labels):
        events.append(obs)
        event_labels.append(label)
        for query, query_label in queries_at[obs.time + 1]:
            events.append(query)
            event_labels.append(query_label)
    stream = records.Stream(
        stream_id=f"{manifest['split']}-{index:02d}-{regime.name}-n{config.n_observations}",
        events=tuple(events), labels=tuple(event_labels), stats={})
    stats = _stats(stream)
    if regime.correction_rate > 0 and stats["corrected_queries"] < config.min_corrected_queries:
        raise ValueError(f"{stream.stream_id}: only {stats['corrected_queries']} corrected queries")
    stream.stats.update(stats)
    return stream


def _stats(stream: records.Stream) -> dict:
    truth = GroundTruth()
    kinds = collections.Counter()
    answers = collections.Counter()
    corrected = 0
    for event, label in zip(stream.events, stream.labels):
        if isinstance(event, records.Observation):
            truth.observe(event, label)
            kinds[label.kind] += 1
            if len(event.text.encode()) > constants.MAX_OBSERVATION_BYTES:
                raise ValueError(f"observation {event.time} exceeds the byte bound")
        else:
            state = truth.state(event)
            corrected += state["n_corrections"] > 0
            answers[f"{event.relation}:{state['current']}"] += 1
    return {"kinds": dict(kinds), "queries": sum(answers.values()),
            "corrected_queries": corrected, "answer_counts": dict(sorted(answers.items()))}


class GroundTruth:
    """Evaluator-side current values, built only from events observed so far."""

    def __init__(self):
        self.history: dict[tuple[str, str], list[tuple[int, str, str]]] = collections.defaultdict(list)

    def observe(self, obs: records.Observation, label: records.ObservationLabel) -> None:
        if label.is_task:
            self.history[(obs.subject, obs.relation)].append((obs.time, label.value, obs.text))

    def state(self, query: records.Query) -> dict:
        history = self.history[(query.subject, query.relation)]
        if not history or history[-1][0] >= query.time:
            raise ValueError("query precedes its pair or sees a future observation")
        values = [value for _, value, _ in history]
        current = values[-1]
        return {
            "current": current,
            "superseded": sorted(set(values) - {current}),
            "n_corrections": sum(a != b for a, b in zip(values, values[1:])),
            "latest_time": history[-1][0],
            "latest_text": history[-1][2],
        }
