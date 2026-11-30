"""Data models: public stream events, evaluator-only labels, store entries and configs."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Observation:
    """Public observation; the only event fields a policy may read."""

    time: int
    subject: str
    relation: str
    text: str


@dataclasses.dataclass(frozen=True)
class Query:
    """Public query asked after observation `time - 1` has been processed."""

    time: int
    subject: str
    relation: str
    questions: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ObservationLabel:
    """Evaluator-only annotation of one observation."""

    kind: str
    is_task: bool
    value: str | None


@dataclasses.dataclass(frozen=True)
class QueryLabel:
    """Evaluator-only annotation of one query."""

    anchor: int
    delay: int


@dataclasses.dataclass(frozen=True)
class Stream:
    """One generated stream: public events plus a parallel tuple of labels."""

    stream_id: str
    events: tuple[Observation | Query, ...]
    labels: tuple[ObservationLabel | QueryLabel, ...]
    stats: dict


@dataclasses.dataclass(frozen=True)
class StreamConfig:
    """Size and composition parameters shared by all regimes of a stream."""

    n_observations: int
    n_task_subjects: int
    n_nuisance_subjects: int
    distractor_share: float
    text_distractor_share: float
    new_share_of_noncorrection: float
    noncorrection_query_prob: float
    query_delays: tuple[int, ...]
    min_corrected_queries: int


@dataclasses.dataclass(frozen=True)
class Regime:
    """One cell of the correction-rate by high-entropy-share design."""

    correction_rate: float
    noise_share: float

    @property
    def name(self) -> str:
        return f"c{round(self.correction_rate * 100)}-n{round(self.noise_share * 100)}"


@dataclasses.dataclass
class Entry:
    """A stored record keyed by its public (subject, relation) pair."""

    subject: str
    relation: str
    text: str
    write_time: int
    last_use: int
