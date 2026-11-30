"""Evaluation: prompt rendering, per-query scoring of policies and the retrieval diagnostic."""

import collections
import dataclasses
import random
import statistics
import time

import torch

import constants
import memory
import records
import stream as stream_lib

TEMPLATES = ("canonical", "paraphrase")
NO_MEMORY = "no_memory"
ORACLE = "oracle_latest"
FULL_CONTEXT = "full_context"


def render_prompt(context: list[str], question: str, prompt_format: str) -> str:
    """Context lines then the question; `framed` formats separate them with a blank line and prefix."""
    if prompt_format not in constants.PROMPT_FORMATS:
        raise ValueError(f"unknown prompt format {prompt_format}")
    framed = prompt_format.endswith("framed")

    def block(lines, q):
        if framed:
            return "\n".join(lines) + "\n\n" + constants.FRAMED_PREFIX + q if lines else constants.FRAMED_PREFIX + q
        return "\n".join(lines + [q])

    body = block(context, question)
    if prompt_format == "demos":
        return "\n\n".join(constants.DEMONSTRATIONS + (body,))
    if prompt_format.startswith("context_demos"):
        demos = tuple(block(c.split("\n"), q) + " " + a for c, q, a in constants.CONTEXT_DEMONSTRATIONS)
        return ("\n\n\n" if framed else "\n\n").join(demos + (body,))
    return body


def cap_stream(stream: records.Stream, backbone) -> tuple[records.Stream, int]:
    """Apply the common observation token cap before any policy sees the stream."""
    events, truncated = [], 0
    for event in stream.events:
        if isinstance(event, records.Observation):
            text = backbone.cap_tokens(event.text, constants.MAX_OBSERVATION_TOKENS)
            truncated += text != event.text
            event = dataclasses.replace(event, text=text)
        events.append(event)
    return dataclasses.replace(stream, events=tuple(events)), truncated


def evaluate_stream(stream: records.Stream, backbone, prompt_format: str, seed: int,
                    include_full: bool) -> tuple[list[dict], dict]:
    """Score every reference answerer on one capped stream; returns rows and per-policy summaries."""
    names = [NO_MEMORY, ORACLE] + ([FULL_CONTEXT] if include_full else [])
    answerers = [memory.Policy(n, None) for n in names] + memory.baseline_policies(seed)
    rows, summaries = [], {}
    checked: set[tuple[str, str]] = set()
    for policy in answerers:
        policy_rows, cost = _run_policy(stream, policy, backbone, prompt_format, checked)
        rows.extend(policy_rows)
        summaries[policy.name] = summarize(policy_rows) | cost
    return rows, summaries


def _context(policy, query, question, history, state, backbone):
    """Context texts, their (time, subject, relation) keys, and latest-record presence."""
    if policy.name == ORACLE:
        return [state["latest_text"]], [(state["latest_time"], query.subject, query.relation)], None
    if policy.name == FULL_CONTEXT:
        return [obs.text for obs in history], [(o.time, o.subject, o.relation) for o in history], None
    entries = policy.read(query, question, backbone.token_len, now=query.time - 0.5)
    present = None
    if policy.store is not None:
        stored = policy.store.entries.get((query.subject, query.relation))
        present = stored is not None and stored.text == state["latest_text"]
    return [e.text for e in entries], [(e.write_time, e.subject, e.relation) for e in entries], present


def _run_policy(stream, policy, backbone, prompt_format, checked):
    truth = stream_lib.GroundTruth()
    history, rows, occupancy = [], [], []
    observe_seconds = query_seconds = 0.0
    passes_before, tokens_before = backbone.forward_passes, backbone.prompt_tokens
    for event, label in zip(stream.events, stream.labels):
        if isinstance(event, records.Observation):
            start = time.perf_counter()
            policy.observe(event)
            observe_seconds += time.perf_counter() - start
            truth.observe(event, label)
            history.append(event)
            occupancy.append(len(policy.store.entries) if policy.store else 0)
            continue
        state = truth.state(event)
        for template, question in zip(TEMPLATES, event.questions):
            start = time.perf_counter()
            context, keys, present = _context(policy, event, question, history, state, backbone)
            prompt = render_prompt(context, question, prompt_format)
            row = _row(stream, policy.name, event, label, template, state, context, present)
            if policy.name != FULL_CONTEXT:
                row["context_keys"] = keys
            if backbone.token_len(prompt) > backbone.context_limit:
                rows.append(row | {"feasible": False})
                continue
            if (event.relation, template) not in checked:
                backbone.check_boundary(prompt, event.relation)
                checked.add((event.relation, template))
            scores = backbone.score(prompt, event.relation)
            query_seconds += time.perf_counter() - start
            rows.append(row | _answer(scores, event.relation, state))
    store = policy.store
    return rows, {
        "writes": store.writes if store else 0,
        "replacements": store.replacements if store else 0,
        "evictions": store.evictions if store else 0,
        "final_payload_bytes": store.payload_bytes() if store else 0,
        "final_key_bytes": store.key_bytes() if store else 0,
        "mean_occupancy": statistics.fmean(occupancy) if occupancy else 0.0,
        "observe_seconds": observe_seconds,
        "query_seconds": query_seconds,
        "forward_passes": backbone.forward_passes - passes_before,
        "prompt_tokens": backbone.prompt_tokens - tokens_before,
    }


def _row(stream, policy_name, query, label, template, state, context, present):
    return {
        "stream_id": stream.stream_id, "policy": policy_name, "time": query.time,
        "subject": query.subject, "relation": query.relation, "template": template,
        "delay": label.delay, "age": query.time - 1 - state["latest_time"],
        "n_corrections": state["n_corrections"], "truth": state["current"],
        "superseded": state["superseded"], "present": present,
        "recalled": state["latest_text"] in context, "context_entries": len(context),
    }


def _answer(scores: list[float], relation: str, state: dict) -> dict:
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    prediction = constants.CANDIDATES[relation][best]
    return {"feasible": True, "prediction": prediction, "correct": prediction == state["current"],
            "stale": prediction in state["superseded"], "scores": [round(x, 4) for x in scores]}


def _rate(rows: list[dict], field: str) -> float | None:
    values = [r[field] for r in rows if r.get(field) is not None]
    return sum(values) / len(values) if values else None


def balanced_accuracy(rows: list[dict]) -> float | None:
    """Mean of per-(relation, true value) accuracy; a constant predictor scores 1/M."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["relation"], r["truth"])].append(r["correct"])
    return statistics.fmean(sum(g) / len(g) for g in groups.values()) if groups else None


def summarize(rows: list[dict]) -> dict:
    """Accuracy and diagnostics; corrected-query metrics use canonical questions."""
    feasible = [r for r in rows if r["feasible"]]
    canonical = [r for r in feasible if r["template"] == "canonical"]
    corrected = [r for r in canonical if r["n_corrections"] > 0]
    by_delay = collections.defaultdict(list)
    by_corrections = collections.defaultdict(list)
    for r in canonical:
        by_delay[r["delay"]].append(r)
        by_corrections[min(r["n_corrections"], 2)].append(r)
    return {
        "queries": len(canonical),
        "infeasible": len(rows) - len(feasible),
        "accuracy": _rate(canonical, "correct"),
        "balanced_accuracy": balanced_accuracy(canonical),
        "paraphrase_accuracy": _rate([r for r in feasible if r["template"] == "paraphrase"], "correct"),
        "corrected_queries": len(corrected),
        "corrected_accuracy": _rate(corrected, "correct"),
        "stale_rate": _rate(corrected, "stale"),
        "presence": _rate(canonical, "present"),
        "recall": _rate(canonical, "recalled"),
        "accuracy_by_delay": {str(k): _rate(v, "correct") for k, v in sorted(by_delay.items())},
        "accuracy_by_corrections": {str(k): _rate(v, "correct") for k, v in sorted(by_corrections.items())},
        "prediction_counts": dict(collections.Counter(f"{r['relation']}:{r['prediction']}" for r in canonical)),
        "truth_counts": dict(collections.Counter(f"{r['relation']}:{r['truth']}" for r in canonical)),
    }


def _diagnostic_store(manifest: dict, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Confusable subjects, every relation, stale versions and passages in one store of C entries."""
    prefixes = collections.defaultdict(list)
    for name in manifest["names"]:
        prefixes[name[:4]].append(name)
    groups = [g for g in prefixes.values() if len(g) >= 5]
    chosen = [rng.sample(g, 5) for g in rng.sample(groups, 2)]
    subjects = [s for g in chosen for s in g[:4]]
    nuisance = [g[4] for g in chosen]
    docs, latest, t = [], {}, 0
    keys = [(s, r) for s in subjects for r in constants.RELATIONS]
    stale_keys = set(rng.sample(keys, 4))
    for key in rng.sample(keys, len(keys)):
        values = rng.sample(constants.CANDIDATES[key[1]], 2)
        for value in (values if key in stale_keys else values[1:]):
            text = constants.CANONICAL_OBSERVATION[key[1]].format(s=key[0], v=value)
            latest[key] = {"subject": key[0], "relation": key[1], "text": text, "time": t}
            docs.append(latest[key])
            t += 1
    for passage in rng.sample(manifest["passages"], constants.CAPACITY - len(docs)):
        docs.append({"subject": rng.choice(nuisance), "relation": rng.choice(constants.RELATIONS),
                     "text": passage, "time": t})
        t += 1
    queries = []
    for (subject, relation), doc in sorted(latest.items()):
        for template in TEMPLATES:
            question = (constants.CANONICAL_QUESTION[relation] if template == "canonical"
                        else manifest["paraphrase_question"][relation]).format(s=subject)
            queries.append({"subject": subject, "relation": relation, "question": question,
                            "template": template, "target": doc["time"]})
    return docs, queries


def _rank(method, query, docs, embed):
    if method == "exact_key":
        lexical = memory.bm25_scores(f"{query['subject']} {query['question']}", [d["text"] for d in docs])
        scores = [(d["subject"], d["relation"]) == (query["subject"], query["relation"]) for d in docs]
        keyed = list(zip(scores, lexical))
    elif method == "bm25":
        keyed = [(s,) for s in memory.bm25_scores(f"{query['subject']} {query['question']}",
                                                   [d["text"] for d in docs])]
    elif method == "pooled_payload":
        q = embed(query["question"])
        keyed = [(float(q @ embed(d["text"])),) for d in docs]
    elif method == "prefix_key":
        q = embed(constants.CANONICAL_QUESTION[query["relation"]].format(s=query["subject"]))
        keyed = [(float(q @ embed(constants.CANONICAL_QUESTION[d["relation"]].format(s=d["subject"]))),)
                 for d in docs]
    else:
        raise ValueError(method)
    order = sorted(range(len(docs)), key=lambda i: tuple(-x for x in keyed[i]) + (-docs[i]["time"],))
    return [docs[i] for i in order]


def retrieval_diagnostic(manifest: dict, backbone, seed: int, n_stores: int) -> dict:
    """Latest-record recall@k and top-1 cross-key collisions on identical supplied stores."""
    cache: dict[str, torch.Tensor] = {}

    def embed(text):
        if text not in cache:
            cache[text] = backbone.pooled(text)
        return cache[text]

    methods = ("exact_key", "bm25", "pooled_payload", "prefix_key")
    hits = collections.defaultdict(list)
    for i in range(n_stores):
        docs, queries = _diagnostic_store(manifest, random.Random(seed + i))
        for query in queries:
            for method in methods:
                ranked = _rank(method, query, docs, embed)
                top = ranked[0]
                tag = f"{method}/{query['template']}"
                hits[f"{tag}/recall@k"].append(query["target"] in [d["time"] for d in ranked[:constants.READ_K]])
                hits[f"{tag}/collision"].append((top["subject"], top["relation"]) !=
                                                (query["subject"], query["relation"]))
    return {k: sum(v) / len(v) for k, v in sorted(hits.items())} | {"stores": n_stores,
                                                                    "queries_per_store": len(queries)}
