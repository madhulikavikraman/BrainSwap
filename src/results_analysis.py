"""
Turns saved results into the comparisons pre-registered in docs/PREDICTIONS.md.

analyse(P) returns {task: report} for Phase 2 (Stages 1-7), and analyse_exploratory(P) does the
same for Stage 8, so neither can read the other's scores. Each report has:
  cells   one row per comparison: difference, intervals and verdict
  scores  one row per model and setting: mean and SD over seeds
  curves  line-chart data: score against damage, number of pairs, length and so on
  facts   plain sentences with the diagnostic numbers

A comparison with missing runs is "pending". One whose runs used different hardware is
"not reported" (PIVOTS.md rule P7). Result files that aren't from the test set are rejected.
"""
import glob
import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy  # noqa: E402
import metrics  # noqa: E402
import registry  # noqa: E402
from model import kwta_k  # noqa: E402

SEEDS = (27, 28, 29)
HEADLINE_SEEDS = (27, 28, 29, 30, 31)
TAG = "p2"
TUNED_TAG = "p2tuned"
LONG_TAGS = {TAG: "p2long", TUNED_TAG: "p2tunedlong"}
RNN = ("spiking", "analog")
PENDING, MIXED = "pending", "not reported (mixed hardware)"
POINTS, PPL, RATIO, SLOPE = "accuracy (points)", "perplexity", "ratio", "log-log slope"
NEGLIGIBLE_POINTS, NEGLIGIBLE_PPL = 1.0, 0.02
DATASET_NAMES = {"banking77": "Banking77", "20ng": "20 Newsgroups", "clinc150": "CLINC150",
                 "sst2": "SST-2", "imdb": "IMDB", "agnews": "AG News"}
H1_SETTINGS = (("banking77", 10), ("banking77", 25), ("20ng", 10), ("20ng", 25), ("clinc150", 5))
S1_SETTINGS = H1_SETTINGS[:4]
CONTROLS = ("knn", "hopfield_readout", "tfidf_lr")
SMALL_MARGIN, SENTIMENT_MARGIN = 2.0, 1.0   # PREDICTIONS.md tie margins, in points
ENERGY_TARGET = 0.5
KWTA_PRIMARY = ("kwta25", "kwta10")
MEMORY_USE_DROP = 1.0   # points lost when the memory is wiped or shuffled
AGNEWS_REFERENCE = {"analog": (88.99, 0.16), "spiking": (89.05, 0.48)}


@dataclass
class Measure:
    """One number per seed, with what is needed to check and bootstrap it."""
    values: dict = field(default_factory=dict)
    devices: set = field(default_factory=set)
    sources: set = field(default_factory=set)
    examples: dict = field(default_factory=dict)   # per-example scores, or summed loss per text
    n_tokens: object = None                        # per text; only for perplexity

    def minus(self, other):
        shared = self.values.keys() & other.values.keys()
        both = [s for s in shared if s in self.examples and s in other.examples
                and len(self.examples[s]) == len(other.examples[s])]
        return Measure({s: self.values[s] - other.values[s] for s in shared},
                       self.devices | other.devices, self.sources | other.sources,
                       {s: self.examples[s] - other.examples[s] for s in both})


# ── loading saved results ────────────────────────────────────────────────────

class Results:
    def __init__(self, P, stages="stage[1-7]"):
        self.P, self.root, self.stages = P, P["results_dir"], stages
        self._cache = {}

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def relative(self, path):
        return os.path.relpath(path, self.root)

    def load(self, *parts, test=True):
        """A results JSON, or None if it isn't there yet."""
        path = self.path(*parts)
        if path not in self._cache:
            data = None
            if os.path.exists(path):
                with open(path) as f:
                    data = json.load(f)
                if test and data.get("split") != "test":
                    raise ValueError(f"{path} is not a test-set result")
            self._cache[path] = data
        return self._cache[path]

    def arrays(self, path):
        """Arrays from an .npz file, or an empty dict if it is missing."""
        if path not in self._cache:
            self._cache[path] = dict(np.load(path)) if os.path.exists(path) else {}
        return self._cache[path]

    def classifier(self, dataset, variant, per_class, metric="acc", tag=TAG):
        """Test accuracy or macro-F1 in points. The run may have been scored in any stage."""
        out = Measure()
        suffix = "" if tag == TAG else f"-{tag}"
        for path in sorted(glob.glob(self.path(self.stages, f"lowdata-test-{dataset}{suffix}.json"))):
            block = self.load(self.relative(path))["by_per_class"].get(str(per_class), {})
            for seed, run in block.get("variants", {}).get(variant, {}).get("runs", {}).items():
                seed = int(seed)
                out.values[seed] = 100 * run[metric]
                out.devices.add(run["device_name"])
                out.sources.add(self.relative(path))
                saved = self.arrays(os.path.join(f"{path[:-5]}_preds",
                                                 os.path.basename(run["run_dir"]) + ".npz"))
                if saved and metric == "acc":
                    out.examples[seed] = 100.0 * (saved["preds"] == saved["labels"])
        return out

    def classifier_runs(self, dataset, variant, per_class, tag=TAG):
        """{seed: raw scoring record}, for firing rates and token counts."""
        out = {}
        suffix = "" if tag == TAG else f"-{tag}"
        for path in sorted(glob.glob(self.path(self.stages, f"lowdata-test-{dataset}{suffix}.json"))):
            block = self.load(self.relative(path))["by_per_class"].get(str(per_class), {})
            for seed, run in block.get("variants", {}).get(variant, {}).get("runs", {}).items():
                out[int(seed)] = {**run, "source": self.relative(path)}
        return out

    def control(self, dataset, name, per_class, metric="acc"):
        out = Measure()
        for seed in SEEDS:
            folder = self.path(f"controls-{dataset}", f"controls-n{per_class}-seed{seed}-{TAG}")
            data = self.load(self.relative(os.path.join(folder, "summary.json")))
            if data is None:
                continue
            out.values[seed] = 100 * data["controls"][name][metric]
            # word-frequency features don't use a GPU, so they match any hardware
            if name != "tfidf_lr":
                out.devices.add(data["device_name"])
            out.sources.add(self.relative(os.path.join(folder, "summary.json")))
            saved = self.arrays(os.path.join(folder, "test_predictions.npz"))
            if saved and metric == "acc":
                out.examples[seed] = 100.0 * (saved[name] == saved["labels"])
        return out

    def any_classifier(self, dataset, name, per_class, metric="acc"):
        loader = self.control if name in CONTROLS else self.classifier
        return loader(dataset, name, per_class, metric)

    def decoder(self, variant, metric="test_ppl", tag=TAG):
        out = Measure()
        suffix = "" if tag == TAG else f"-{tag}"
        for path in sorted(glob.glob(self.path(self.stages, f"generation-test-20ng{suffix}.json"))):
            for seed, runs in self.load(self.relative(path))["per_seed"].items():
                if variant not in runs:
                    continue
                run = runs[variant]
                out.values[int(seed)] = run[metric]
                out.devices.add(run["device_name"])
                out.sources.add(self.relative(path))
                saved = self.arrays(os.path.join(f"{path[:-5]}_details",
                                                 os.path.basename(run["run_dir"]) + ".npz"))
                if saved and metric == "test_ppl":
                    out.examples[int(seed)] = saved["text_nll"]
                    out.n_tokens = saved["text_n"]
        return out


# ── one comparison ───────────────────────────────────────────────────────────

def _bootstrap(a, b, difference, seeds):
    if a.n_tokens is not None and b is not None and b.n_tokens is not None:
        if all(s in a.examples and s in b.examples for s in seeds):
            return metrics.perplexity_bootstrap_ci([a.examples[s] for s in seeds],
                                                   [b.examples[s] for s in seeds], a.n_tokens)
        return None
    if seeds and all(s in difference.examples for s in seeds):
        stacked = np.stack([difference.examples[s] for s in seeds])
        return metrics.paired_bootstrap_ci(stacked, np.zeros_like(stacked))
    return None


def _is_negligible(unit, diff, reference):
    if unit == POINTS:
        return abs(diff) < NEGLIGIBLE_POINTS
    if unit == PPL and reference:
        return abs(diff / reference) < NEGLIGIBLE_PPL
    return False


def cell(label, a, b=None, direction=">", margin=None, kind="primary", unit=POINTS,
         seeds=SEEDS, target=0.0):
    """Compare a - b with `target` (b=None means a itself), using PREDICTIONS.md's rule."""
    row = {"label": label, "kind": kind, "unit": unit, "direction": direction, "margin": margin,
           "target": target, "seeds": list(seeds), "verdict": PENDING}
    difference = a if b is None else a.minus(b)
    row["sources"] = sorted(difference.sources)
    if not set(seeds) <= difference.values.keys():
        return row
    if len(difference.devices) > 1:
        return {**row, "verdict": MIXED}
    t = metrics.paired_t_ci([difference.values[s] for s in seeds])
    wilcoxon = metrics.wilcoxon_signed_rank([difference.values[s] - target for s in seeds])
    boot = _bootstrap(a, b, difference, seeds)
    reference = None if b is None else float(np.mean([b.values[s] for s in seeds]))
    row.update(mean_a=float(np.mean([a.values[s] for s in seeds])), mean_b=reference,
               diff=t["mean"], lo=t["lo"], hi=t["hi"], wilcoxon_p=wilcoxon["p"],
               boot_lo=boot and boot["lo"], boot_hi=boot and boot["hi"],
               negligible=_is_negligible(unit, t["mean"], reference),
               verdict=metrics.cell_verdict(t["lo"] - target, t["hi"] - target, direction, margin))
    return row


def score_row(setting, variant, measure, metric, plain=None):
    values = list(measure.values.values())
    mean, sd = metrics.mean_sd(values)
    return {"setting": setting, "model": plain or registry.plain(variant), "code_name": variant,
            "metric": metric, "n_seeds": len(values), "mean": mean if values else None,
            "sd": sd if values else None, "sources": sorted(measure.sources)}


def report(cells=(), scores=(), curves=(), facts=()):
    primary = [c["verdict"] for c in cells if c["kind"] == "primary"]
    if not primary or PENDING in primary:
        verdict = PENDING
    elif MIXED in primary:
        verdict = MIXED
    else:
        verdict = metrics.overall_verdict(primary)
    return {"verdict": verdict, "cells": list(cells), "scores": list(scores),
            "curves": list(curves), "facts": list(facts)}


def setting_name(dataset, per_class):
    return f"{DATASET_NAMES[dataset]}, {per_class} per class"


def curve(title, x_label, y_label, series, log=False, point_labels=None):
    """series: {code name: {x: [one value per seed]}}. Empty series are dropped.
    point_labels: {x: text} for points that need their own label."""
    lines = {name: sorted((float(x), *metrics.mean_sd(v)) for x, v in points.items() if v)
             for name, points in series.items()}
    return {"title": title, "x_label": x_label, "y_label": y_label, "log": log,
            "point_labels": point_labels or {}, "series": {name: line for name, line in lines.items() if line}}


def _longer_cells(label, a, b, direction, margin, seeds=SEEDS, unit=POINTS):
    """Rule P3's longer runs, shown next to the original ones when they exist."""
    if not a.values and not b.values:
        return []
    return [cell(f"{label}, longer training (P3)", a, b, direction, margin,
                 kind="secondary", unit=unit, seeds=seeds)]


# ── H1, H5: standard memory benchmarks ───────────────────────────────────────

def h1(r):
    cells, scores, facts, gains = [], [], [], {}
    variants = registry.names("cls")
    variants.remove("hmem_open")
    for dataset, n in H1_SETTINGS:
        name = setting_name(dataset, n)
        hmem, base = (r.classifier(dataset, v, n) for v in ("hmem", "baseline"))
        gains[dataset, n] = hmem.minus(base)
        cells.append(cell(f"{name}: memory − transformer", hmem, base, seeds=HEADLINE_SEEDS))
        cells += _longer_cells(f"{name}: memory − transformer",
                               *(r.classifier(dataset, v, n, tag=LONG_TAGS[TAG])
                                 for v in ("hmem", "baseline")), ">", None, HEADLINE_SEEDS)
        for control in ("baseline_wide", *CONTROLS):
            cells.append(cell(f"{name}: memory − {registry.plain(control)}", hmem,
                              r.any_classifier(dataset, control, n), kind="control"))
        for variant in (*variants, *CONTROLS):
            for metric, title in (("acc", "accuracy (%)"), ("macro_f1", "macro-F1 (%)")):
                scores.append(score_row(name, variant, r.any_classifier(dataset, variant, n, metric),
                                        title))
    for dataset in ("banking77", "20ng"):
        cells.append(cell(f"{DATASET_NAMES[dataset]}: gain at 10 − gain at 25 per class",
                          gains[dataset, 10], gains[dataset, 25], kind="secondary",
                          seeds=HEADLINE_SEEDS))
    for n in (10, 25):
        cells.append(cell(f"{n} per class: Banking77 gain − 20 Newsgroups gain",
                          gains["banking77", n], gains["20ng", n], kind="secondary",
                          seeds=HEADLINE_SEEDS))
    for dataset, stage in (("banking77", 3), ("20ng", 3), ("clinc150", 5)):
        facts += _memory_facts(r, stage, dataset)
    return report(cells, scores, facts=facts + _instability_facts(r))


def _instability_facts(r, source="pivots.json"):
    """Rule P1's notes, saved by decide_pivot.py."""
    pivots = r.load(source, test=False) or {"notes": []}
    return [f"Unstable training (rule P1, validation scores): {note['run']} in {note['comparison']}: "
            f"{note['what']} (source: {source})."
            for note in pivots["notes"] if note["rule"] == "P1"]


def _memory_facts(r, stage, dataset, variant="hmem", label=""):
    data = r.load(f"stage{stage}", f"memory-{dataset}.json")
    if data is None:
        return []
    facts = []
    for n in sorted({run["per_class"] for run in data["runs"]}):
        runs = [x for x in data["runs"] if x["variant"] == variant and x["per_class"] == n]
        if not runs:
            continue

        def mean(*keys):
            values = []
            for run in runs:
                for key in keys:
                    run = run[key]
                values.append(run)
            return 100 * float(np.mean(values))

        facts.append(
            f"{label}{setting_name(dataset, n)}: the most-retrieved example has the true label "
            f"{mean('retrieval', 'top_label_is_true'):.1f}% of the time and the predicted label "
            f"{mean('retrieval', 'top_label_is_predicted'):.1f}%. The average retrieval spreads "
            f"its weight over about {mean('retrieval', 'effective_items') / 100:.0f} of "
            f"{runs[0]['retrieval']['memory_size']} stored examples. Accuracy: "
            f"{mean('changes', 'unchanged'):.1f}% unchanged, {mean('changes', 'zeroed'):.1f}% with "
            f"memory zeroed and {mean('changes', 'shuffled'):.1f}% with labels shuffled. "
            + _swap_text([x["changes"]["swapped"] for x in runs])
            + f" (source: stage{stage}/memory-{dataset}.json).")
    first = next((x for x in data["runs"] if x["variant"] == variant), None)
    if first:
        facts += [label + _example_text(x, dataset, first) for x in first["examples"]]
    return facts


def _example_text(example, dataset, run):
    def short(text):
        text = " ".join(text.split())
        return text if len(text) <= 120 else text[:117] + "..."

    found = "; ".join(f"\"{short(x['text'])}\" ({x['label']}, weight {x['weight']:.2f})"
                      for x in example["retrieved"])
    return (f"Worked example ({setting_name(dataset, run['per_class'])}, seed {run['seed']}): "
            f"\"{short(example['text'])}\" is {example['true']}, and the model said "
            f"{example['predicted']}. Top retrieved examples: {found}.")


def h5(r):
    ppl = {v: r.decoder(v) for v in registry.names("gen")}
    cells = []

    def add(label, a, b, kind, direction="<"):
        cells.append(cell(label, ppl[a], ppl[b], direction, kind=kind, unit=PPL))

    add("Memory effect, fixed sharpness (64 slots − no slots)", "bank64", "bank0", "primary")
    add("Memory effect, learned sharpness (64 slots − no slots)", "bank64+beta", "bank0+beta", "primary")
    for (a, b), row in zip((("bank64", "bank0"), ("bank64+beta", "bank0+beta")), list(cells)):
        cells.extend(_longer_cells(row["label"], r.decoder(a, tag=LONG_TAGS[TAG]),
                                   r.decoder(b, tag=LONG_TAGS[TAG]), "<", None, unit=PPL))
    # the rest have no predicted direction; "<" only says which way counts as better
    add("Sharpness effect without slots", "bank0+beta", "bank0", "decomposition")
    add("Sharpness effect with 64 slots", "bank64+beta", "bank64", "decomposition")
    add("Code and starting-weight effect", "bank0", "attn", "decomposition")
    add("Code effect with the transformer's starting weights", "bank0+mhainit", "attn", "decomposition")
    for variant in ("bank16", "bank256", "bank64+steps2"):
        add(f"{registry.plain(variant)} − no slots", variant, "bank0", "exploratory")
    scores = _decoder_scores(r, registry.names("gen"))
    slots = curve("Perplexity as slots are added (fixed sharpness)", "Memory slots per layer",
                  "Test perplexity", {"bank64": {
                      size: list(ppl[f"bank{size}"].values.values()) for size in (0, 16, 64, 256)}})
    return report(cells, scores, [slots, _slot_curve(r)], _slot_facts(r))


DECODER_METRICS = (("test_ppl", "perplexity"), ("test_nonunk_ppl", "perplexity, known words only"),
                   ("greedy_unk_rate", "unknown-word rate in generated text"))


def _decoder_scores(r, variants):
    return [score_row("20 Newsgroups", v, r.decoder(v, metric), title)
            for v in variants for metric, title in DECODER_METRICS]


def _slot_curve(r):
    """Share of slot attention per slot, sorted within each layer, then averaged over layers."""
    data, series = r.load("stage3", "slots-20ng.json") or {"runs": []}, {}
    for variant in ("bank64", "bank64+steps2"):
        points = {}
        for run in data["runs"]:
            if run["variant"] == variant:
                layers = [sorted(x["share_per_slot"], reverse=True) for x in run["layers"]]
                for rank, share in enumerate(np.mean(layers, axis=0), start=1):
                    points.setdefault(rank, []).append(100 * float(share))
        series[variant] = points
    return curve("How evenly the 64 slots are used", "Slot, from most to least used",
                 "Share of slot attention (%)", series)


def _slot_facts(r):
    data = r.load("stage3", "slots-20ng.json")
    if data is None:
        return []
    facts = []
    for variant in sorted({run["variant"] for run in data["runs"]}):
        layers = [x for run in data["runs"] if run["variant"] == variant for x in run["layers"]]
        share = 100 * np.mean([x["attention_on_slots"] for x in layers])
        unused = np.mean([x["unused_slots"] for x in layers])
        facts.append(f"{registry.plain(variant)}: {share:.1f}% of attention goes to the slots, and "
                     f"an average of {unused:.1f} of {len(layers[0]['share_per_slot'])} slots per "
                     "layer are unused (source: stage3/slots-20ng.json).")
    return facts


# ── H2, H3, H4: targeted memory tests ────────────────────────────────────────

def _open_intent_measure(r, name):
    """A function that loads one method's H2 scores from stage5/<name>.json."""
    data, source = r.load("stage5", f"{name}.json"), f"stage5/{name}.json"
    per_seed = data["per_seed"] if data else {}
    saved = r.arrays(r.path("stage5", f"{name}_preds.npz")) if data else {}
    unseen = np.isin(saved["labels"], data["unseen_classes"]) if saved else None

    def measure(method, shots, metric="unseen_acc"):
        out = Measure(sources={source} if per_seed else set())
        for seed, result in per_seed.items():
            out.values[int(seed)] = 100 * result["shots"][shots]["scores"][method][metric]
            out.devices.update(result["devices"])
            if saved and metric == "unseen_acc":
                hits = saved[f"{method}__k{shots}__seed{seed}"] == saved["labels"]
                out.examples[int(seed)] = 100.0 * hits[unseen]
        return out

    return measure


def _swap_text(swaps):
    before, after = (100 * np.mean([x[k] for x in swaps])
                     for k in ("accuracy_before", "accuracy_after"))
    return f"For two classes with swapped labels, accuracy goes from {before:.1f}% to {after:.1f}%"


def h2(r):
    source = "stage5/open-intents.json"
    per_seed = (r.load("stage5", "open-intents.json") or {"per_seed": {}})["per_seed"]
    measure = _open_intent_measure(r, "open-intents")
    longer = _open_intent_measure(r, f"open-intents-{LONG_TAGS[TAG]}")
    methods = ("baseline", "hmem_open", "knn", "prototype", "finetune_k")
    cells, scores, facts = [], [], []
    for shots in ("1", "5", "10"):
        name = f"{shots} new example{'' if shots == '1' else 's'} per intent"
        ours = measure("hmem_open", shots)
        cells.append(cell(f"{name}: open memory, unseen intents, vs 0", ours))
        cells.append(cell(f"{name}: open memory − nearest-neighbour lookup, unseen intents "
                          "(the informative comparison)", ours, measure("knn", shots), kind="secondary"))
        if longer("hmem_open", shots).values:
            cells.append(cell(f"{name}: open memory, unseen intents, vs 0, longer training (P3)",
                              longer("hmem_open", shots), kind="secondary"))
            cells.append(cell(f"{name}: open memory − nearest-neighbour lookup, longer training (P3)",
                              longer("hmem_open", shots), longer("knn", shots), kind="secondary"))
        for control in ("prototype", "finetune_k"):
            cells.append(cell(f"{name}: open memory − {registry.plain(control)}, unseen intents",
                              ours, measure(control, shots), kind="control"))
        for method in methods:
            for metric, title in (("seen_acc", "seen accuracy (%)"), ("unseen_acc", "unseen accuracy (%)"),
                                  ("harmonic_mean", "harmonic mean (%)"), ("acc", "accuracy (%)"),
                                  ("macro_f1", "macro-F1 (%)")):
                scores.append(score_row(name, method, measure(method, shots, metric), title))
        results = [x["shots"][shots] for x in per_seed.values()]
        if results:
            ranks = {k: np.mean([x["ranks"][k] for x in results]) for k in results[0]["ranks"]}
            changes = {k: 100 * np.mean([x["changes"][k] for x in results])
                       for k in ("unchanged", "zeroed", "shuffled")}
            facts.append(
                f"{name}: for unseen-intent test questions, the top retrieved item comes from any "
                f"new intent {100 * ranks['any_new_example_top1']:.1f}% of the time, and from the "
                f"correct one {100 * ranks['own_class_top1']:.1f}% (median rank of the best "
                f"correct item: {ranks['own_class_median_rank']:.1f}). Accuracy over all intents: "
                f"{changes['unchanged']:.1f}% unchanged, {changes['zeroed']:.1f}% with memory "
                f"zeroed and {changes['shuffled']:.1f}% with labels shuffled. "
                + _swap_text([x["changes"]["swapped"] for x in results]) + f" (source: {source}).")
    chart = curve("Accuracy on intents the models never trained on",
                  "New examples per intent", "Unseen-intent accuracy (%)",
                  {m: {k: list(measure(m, k).values.values()) for k in ("1", "5", "10")}
                   for m in methods})
    return report(cells, scores, [chart], facts)


def h3(r):
    cells, scores, curves, facts = [], [], [], []
    levels, kinds = (0.0, 0.1, 0.3, 0.6), {"dropout": "missing words", "typos": "typos",
                                           "truncate": "shortened text"}

    def measure(dataset, variant, n, kind, level):
        data = r.load("stage5", f"corruption-{dataset}.json")
        out = Measure()
        if data is None:
            return out
        saved = r.arrays(r.path("stage5", f"corruption-{dataset}_correct.npz"))
        out.sources.add(f"stage5/corruption-{dataset}.json")
        for run in data["runs"]:
            if (run["variant"], run["per_class"]) == (variant, n):
                out.values[run["seed"]] = 100 * run["cells"][f"{kind}/{level}"]["acc"]
                out.devices.add(run["device_name"])
                key = f"{run['run']}|{kind}|{level}"
                if key in saved:
                    out.examples[run["seed"]] = 100.0 * saved[key]
        return out

    for dataset in ("banking77", "20ng"):
        for n in (25, 10):
            for kind, plain in kinds.items():
                def gap(reference, level):
                    return measure(dataset, "hmem", n, kind, level).minus(
                        measure(dataset, reference, n, kind, level))
                label = f"{setting_name(dataset, n)}, {plain}"
                cells.append(cell(f"{label}: memory's advantage at 60% − at 0%", gap("baseline", 0.6),
                                  gap("baseline", 0.0), kind="primary" if n == 25 else "secondary"))
                cells.append(cell(f"{label}: the same, against the wider transformer",
                                  gap("baseline_wide", 0.6), gap("baseline_wide", 0.0), kind="control"))
                series = {v: {100 * x: list(measure(dataset, v, n, kind, x).values.values())
                              for x in levels} for v in ("baseline", "baseline_wide", "hmem")}
                for v in series:
                    for level in levels:
                        scores.append(score_row(f"{label}, {level:.0%} damage", v,
                                                measure(dataset, v, n, kind, level), "accuracy (%)"))
                if n == 25:
                    curves.append(curve(label, "Damage (%)", "Test accuracy (%)", series))
        facts += _corruption_facts(r, dataset, kinds, levels)
    return report(cells, scores, curves, facts)


def _corruption_facts(r, dataset, kinds, levels):
    data = r.load("stage5", f"corruption-{dataset}.json")
    if data is None:
        return []
    runs = [x for x in data["runs"] if x["variant"] == "hmem" and x["per_class"] == 25]
    facts = []
    for kind, plain in kinds.items():
        rates = [100 * np.mean([x["cells"][f"{kind}/{level}"]["top_label_is_true"] for x in runs])
                 for level in levels]
        facts.append(f"{setting_name(dataset, 25)}, {plain}: the most-retrieved example has the true "
                     "label " + ", ".join(f"{rate:.1f}% of the time at {level:.0%} damage"
                                          for rate, level in zip(rates, levels))
                     + f" (source: stage5/corruption-{dataset}.json).")
    return facts


def h4(r):
    counts = (4, 16, 64, 256)
    variants = ("attn", "bank64", "bank64+steps2")

    def measure(variant, n, tag=TAG):
        out = Measure()
        for seed in SEEDS:
            folder = os.path.join("recall", f"recall-{variant}-seed{seed}-{tag}")
            data = r.load(folder, "summary.json")
            if data is None:
                continue
            out.values[seed] = 100 * data["test_by_pairs"][str(n)]
            out.devices.add(data["device_name"])
            out.sources.add(f"{folder}/summary.json")
            saved = r.arrays(r.path(folder, "test_per_text.npz"))
            if saved:
                out.examples[seed] = 100.0 * saved[str(n)]
        return out

    def drop(variant, tag=TAG):
        return measure(variant, 4, tag).minus(measure(variant, 256, tag))

    cells = []
    for variant in variants[1:]:
        label = f"Accuracy drop from 4 to 256 pairs: {registry.plain(variant)} − transformer"
        cells.append(cell(label, drop(variant), drop("attn"), "<"))
        cells += _longer_cells(label, drop(variant, LONG_TAGS[TAG]), drop("attn", LONG_TAGS[TAG]), "<", None)
    scores = [score_row(f"{n} pairs", v, measure(v, n), "accuracy (%)") for n in counts for v in variants]
    chart = curve("Recall as the list gets longer", "Key–value pairs (log scale)",
                  "Test accuracy on answers (%)",
                  {v: {n: list(measure(v, n).values.values()) for n in counts} for v in variants}, log=True)
    return report(cells, scores, [chart])


# ── S1, S5: standard spiking benchmarks ──────────────────────────────────────

def recurrent_tag(load):
    """The runs to report: P2's tuned runs once both modes have every seed, else the originals."""
    complete = all(set(SEEDS) <= load(v, TUNED_TAG).values.keys() for v in RNN)
    return TUNED_TAG if complete else TAG


def tag_note(tag):
    return " (settings chosen by rule P2)" if tag == TUNED_TAG else ""


def _spiking_cells(label, load, tag, direction, margin=None, unit=POINTS):
    """The headline comparison, the original one if P2 replaced it, and P3's longer runs."""
    def compare(text, chosen, kind):
        return cell(text, load("spiking", chosen), load("analog", chosen), direction, margin,
                    kind=kind, unit=unit)
    cells = [compare(label + tag_note(tag), tag, "primary")]
    if tag != TAG:
        cells.append(compare(f"{label} (original settings)", TAG, "secondary"))
    if load("spiking", LONG_TAGS[tag]).values or load("analog", LONG_TAGS[tag]).values:
        cells.append(compare(f"{label}{tag_note(tag)}, longer training (P3)", LONG_TAGS[tag],
                             "secondary"))
    return cells


def _recurrent_scores(setting, load, tag, metric):
    """Rows for both modes. If P2 replaced the original runs, those get their own rows."""
    rows = [score_row(setting + tag_note(tag), v, load(v, tag), metric) for v in RNN]
    if tag != TAG:
        rows += [score_row(f"{setting} (original settings)", v, load(v, TAG), metric) for v in RNN]
    return rows


def _rate_fact(label, rates_by_run, source):
    if not rates_by_run:
        return []
    layers = sorted(rates_by_run[0])
    means = ", ".join(f"layer {name[5:]}: {100 * np.mean([x[name] for x in rates_by_run]):.1f}%"
                      for name in layers)
    return [f"{label}: share of units that spike per token, without padding: {means} "
            f"(source: {source})."]


def _gradient_facts(r, group):
    """Largest gradient size before clipping, from the training logs."""
    facts = []
    for tag in (TAG, TUNED_TAG):
        for variant in RNN:
            largest = []
            for path in sorted(glob.glob(r.path(group, f"*-{variant}-*-{tag}", "metrics.jsonl"))):
                with open(path) as f:
                    largest += [row["grad_norm_max"] for row in map(json.loads, f)
                                if row.get("grad_norm_max") is not None]
            if largest:
                facts.append(f"{group}, {registry.plain(variant)}{tag_note(tag)}: the largest "
                             f"gradient norm before clipping was {max(largest):.3g} "
                             f"(source: {group}/*-{tag}/metrics.jsonl).")
    return facts


def s1(r):
    cells, scores, facts = [], [], _agnews_facts(r)
    for dataset, n in S1_SETTINGS:
        name = setting_name(dataset, n)

        def load(variant, tag, metric="acc"):
            return r.classifier(dataset, variant, n, metric, tag)

        tag = recurrent_tag(load)
        cells += _spiking_cells(f"{name}: spiking − non-spiking", load, tag, "≈", SMALL_MARGIN)
        for metric, title in (("acc", "accuracy (%)"), ("macro_f1", "macro-F1 (%)")):
            scores += _recurrent_scores(name, lambda v, t: load(v, t, metric), tag, title)
            for variant in ("baseline", "tfidf_lr"):
                scores.append(score_row(name, variant, r.any_classifier(dataset, variant, n, metric),
                                        title))
        facts += _classifier_rate_fact(r, dataset, n, tag, name)
    for dataset in ("banking77", "20ng"):
        facts += _gradient_facts(r, f"lowdata-{dataset}")
    return report(cells, scores, facts=facts)


def _classifier_rate_fact(r, dataset, n, tag, name):
    runs = list(r.classifier_runs(dataset, "spiking", n, tag).values())
    return _rate_fact(name + tag_note(tag), [x["activity_rates"] for x in runs],
                      runs[0]["source"] if runs else "")


def _agnews_facts(r):
    facts = []
    for variant, (mean, sd) in AGNEWS_REFERENCE.items():
        measure = r.classifier("agnews", variant, 0)
        if measure.values:
            value = measure.values[SEEDS[0]]
            inside = "inside" if abs(value - mean) <= sd else "OUTSIDE"
            facts.append(f"AG News check, {registry.plain(variant)}: {value:.2f}% test accuracy, "
                         f"{inside} the original {mean} ± {sd}% "
                         f"(source: {', '.join(sorted(measure.sources))}).")
    return facts


def s5(r):
    def load(variant, tag, metric="test_ppl"):
        return r.decoder(variant, metric, tag)

    tag = recurrent_tag(load)
    cells = _spiking_cells("20 Newsgroups: spiking − non-spiking", load, tag, ">", unit=PPL)
    scores = _decoder_scores(r, ["attn"])
    for metric, title in DECODER_METRICS:
        scores += _recurrent_scores("20 Newsgroups", lambda v, t: load(v, t, metric), tag, title)
    name = "generation-test-20ng" + ("" if tag == TAG else f"-{tag}")
    data = r.load("stage4", f"{name}.json") or {"per_seed": {}}
    rates = [runs["spiking"]["activity_rates"] for runs in data["per_seed"].values()
             if "spiking" in runs]
    facts = _rate_fact("20 Newsgroups" + tag_note(tag), rates, f"stage4/{name}.json")
    facts += _gradient_facts(r, "gen-20ng")
    return report(cells, scores, [_position_curve(r, tag)], facts)


def _position_curve(r, recurrent, bins=8):
    """Mean loss per target word in equal-width position bins."""
    series = {}
    for variant in (*RNN, "attn"):
        tag, points = recurrent if variant in RNN else TAG, {}
        for path in sorted(glob.glob(r.path("stage*", "generation-test-20ng*_details",
                                            f"gen-{variant}-seed*-{tag}.npz"))):
            saved = r.arrays(path)
            for part in np.array_split(np.arange(len(saved["position_n"])), bins):
                total = saved["position_n"][part].sum()
                if total:
                    points.setdefault(float(part.mean() + 1), []).append(
                        float(saved["position_nll"][part].sum() / total))
        series[variant] = points
    return curve("Loss by position in the text" + tag_note(recurrent), "Word position", "Mean loss per word (nats)", series)


# ── S2, S3, S4: targeted spiking tests ───────────────────────────────────────

def estimated_energy(run, variant):
    """Estimated picojoules per text for a recurrent run (operation counts, not measured)."""
    ops = energy.recurrent_layer_ops(d=run["arch"]["embed_dim"], layers=run["arch"]["num_layers"],
                                     spiking=variant == "spiking")
    return energy.estimate_energy(ops, run["activity_rates"], run["mean_tokens"])["pj"]


def energy_ratio(r, dataset, per_class, tag=TAG):
    """Spiking estimated energy / non-spiking estimated energy, per seed."""
    spiking = r.classifier_runs(dataset, "spiking", per_class, tag)
    analog = r.classifier_runs(dataset, "analog", per_class, tag)
    out = Measure()
    for seed in spiking.keys() & analog.keys():
        out.values[seed] = (estimated_energy(spiking[seed], "spiking")
                            / estimated_energy(analog[seed], "analog"))
        for run in (spiking[seed], analog[seed]):
            out.devices.add(run["device_name"])
            out.sources.add(run["source"])
    return out


def s2(r):
    cells, scores, curves, facts = [], [], [], []
    for dataset in ("sst2", "imdb"):
        name = DATASET_NAMES[dataset]

        def load(variant, tag, metric="acc"):
            return r.classifier(dataset, variant, 0, metric, tag)

        def micro_joules(variant, tag):
            runs = r.classifier_runs(dataset, variant, 0, tag)
            return Measure({s: estimated_energy(x, variant) / 1e6 for s, x in runs.items()},
                           sources={x["source"] for x in runs.values()})

        tag = recurrent_tag(load)
        cells += _spiking_cells(f"{name}: spiking − non-spiking accuracy", load, tag, "≈",
                                SENTIMENT_MARGIN)
        cells += _energy_cells(r, dataset, name, tag)
        for metric, title in (("acc", "accuracy (%)"), ("macro_f1", "macro-F1 (%)")):
            scores += _recurrent_scores(name, lambda v, t: load(v, t, metric), tag, title)
            scores.append(score_row(name, "baseline", load("baseline", TAG, metric), title))
        scores += _recurrent_scores(name, micro_joules, tag,
                                    "estimated energy per text (µJ, not measured)")
        curves.append(_threshold_curve(r, dataset))
        facts += _classifier_rate_fact(r, dataset, 0, tag, name)
    return report(cells, scores, curves, facts)


def _energy_cells(r, dataset, name, tag):
    label = f"{name}: spiking ÷ non-spiking estimated energy"

    def compare(text, chosen, kind):
        return cell(text, energy_ratio(r, dataset, 0, chosen), direction="<", kind=kind, unit=RATIO,
                    target=ENERGY_TARGET)

    cells = [compare(label + tag_note(tag), tag, "primary")]
    if tag != TAG:
        cells.append(compare(f"{label} (original settings)", TAG, "secondary"))
    if energy_ratio(r, dataset, 0, LONG_TAGS[tag]).values:
        cells.append(compare(f"{label}{tag_note(tag)}, longer training (P3)", LONG_TAGS[tag],
                             "secondary"))
    return cells


def _threshold_curve(r, dataset):
    points, labels = {}, {}
    for theta in (0.5, 1.0, 1.5, 2.0):
        tag = TAG if theta == 1.0 else f"theta{theta}"
        run = r.classifier_runs(dataset, "spiking", 0, tag).get(SEEDS[0])
        if run:
            x = estimated_energy(run, "spiking") / 1e6
            points[x] = [100 * run["acc"]]
            labels[x] = f"θ = {theta:g}"
    return curve(f"{DATASET_NAMES[dataset]}: accuracy vs energy by spike threshold θ (seed 27)",
                 "Estimated energy per text (µJ, not measured)", "Test accuracy (%)",
                 {"spiking": points}, point_labels=labels)


def _slope(lengths, values):
    return float(np.polyfit(np.log(lengths), np.log(values), 1)[0])


def s3(r):
    data = r.load("stage5", "scaling.json", test=False)
    source = "stage5/scaling.json"
    rows = {(x["variant"], x["length"]): x for x in (data or {"rows": []})["rows"]}
    lengths = sorted({n for _, n in rows})
    fit = [n for n in lengths if n >= 1024]
    cells, scores, time_series, memory_series = [], [], {}, {}
    for variant in ("baseline", "spiking", "analog"):
        mine = [rows[variant, n] for n in fit if (variant, n) in rows]
        out_of_memory = any(x["oom"] for x in mine)
        for title, key in (("time", "seconds_per_example"), ("peak memory", "peak_mem_mib")):
            slopes = Measure(devices={data["device_name"]} if data else set(),
                             sources={source} if data else set())
            if len(fit) >= 2 and len(mine) == len(fit) and not out_of_memory and all(x[key] for x in mine):
                if key == "peak_mem_mib":   # one peak covers all the repeats
                    values = [_slope(fit, [x[key] for x in mine])] * len(SEEDS)
                else:
                    values = [_slope(fit, y) for y in zip(*(x[key] for x in mine))]
                slopes.values = dict(enumerate(values))
            label = f"{registry.plain(variant)}: {title} slope, 1k–4k tokens"
            repeats = range(len(SEEDS))
            if variant == "baseline":
                row = cell(f"{label} (above 1.5, or out of memory)", slopes, direction=">",
                           unit=SLOPE, seeds=repeats, target=1.5)
                if out_of_memory:
                    row.update(verdict="supported", note="ran out of GPU memory")
            else:
                row = cell(f"{label} (within 0.8–1.2)", slopes, direction="≈", margin=0.2,
                           unit=SLOPE, seeds=repeats, target=1.0)
                if out_of_memory:
                    row.update(verdict="not supported", note="ran out of GPU memory")
            row["seeds"] = "3 timed repeats" if title == "time" else "1 measurement"
            row["single_value"] = title == "peak memory"   # no interval to report
            cells.append(row)
        usable = {n: rows[variant, n] for n in lengths
                  if (variant, n) in rows and not rows[variant, n]["oom"]}
        time_series[variant] = {n: [1000 * s for s in x["seconds_per_example"]] for n, x in usable.items()}
        memory_series[variant] = {n: [x["peak_mem_mib"]] for n, x in usable.items() if x["peak_mem_mib"]}
        for length in (512, 1024, 2048, 4096):
            measure = r.classifier(f"imdb-bytes-{length}", variant, 0)
            scores.append(score_row(f"IMDB bytes, {length} tokens, seed 27", variant, measure,
                                    "accuracy (%)"))
    facts = [f"{registry.plain(v)} ran out of GPU memory at {n} tokens with a batch of "
             f"{x['batch_size']} (source: {source})." for (v, n), x in rows.items() if x["oom"]]
    for path in sorted(glob.glob(r.path("lowdata-imdb-bytes-*", "*", "oom.json"))):
        facts.append(f"Training ran out of GPU memory: {r.relative(path)}.")
    curves = [curve("Training time", "Text length (tokens, log scale)",
                    "Milliseconds per text (log scale)", time_series, log="both"),
              curve("Peak GPU memory", "Text length (tokens, log scale)",
                    "MiB for a batch of 4 (log scale)", memory_series, log="both")]
    return report(cells, scores, curves, facts)


def _cost_ratio(runs, variant, key):
    """Cost of one decision at 100% of the text ÷ at 10%, per seed."""
    return {x["seed"]: float(np.mean(x["cost"]["1.0"][key]) / np.mean(x["cost"]["0.1"][key]))
            for x in runs if x["variant"] == variant}


def s4(r):
    cells, scores, curves = [], [], []
    for dataset in ("banking77", "imdb"):
        data = r.load("stage5", f"streaming-{dataset}.json", test=False)
        source = f"stage5/streaming-{dataset}.json"
        runs = data["runs"] if data else []
        name = DATASET_NAMES[dataset]
        note = tag_note(data["recurrent_tag"]) if data else ""
        series = {}
        for variant in ("baseline", "spiking", "analog"):
            model = registry.plain(variant) + (note if variant in RNN else "")
            for key, title in (("seconds", "measured time"), ("operations", "operation count")):
                ratio = Measure(_cost_ratio(runs, variant, key),
                                {data["device_name"]} if data else set(), {source} if data else set())
                label = f"{name}, {model}: cost at 100% ÷ at 10% of the text, {title}"
                if variant == "baseline":
                    cells.append(cell(f"{label} (above 5)", ratio, direction=">", unit=RATIO, target=5.0))
                else:
                    # midpoint 1.025 and margin 0.225 give the registered range, 0.8–1.25
                    cells.append(cell(f"{label} (within 0.8–1.25)", ratio, direction="≈",
                                      margin=0.225, unit=RATIO, target=1.025))
            mine = [x for x in runs if x["variant"] == variant]
            fractions = sorted(mine[0]["accuracy"], key=float) if mine else []
            series[variant] = {100 * float(f): [100 * x["accuracy"][f] for x in mine] for f in fractions}
            for f in fractions:
                measure = Measure({x["seed"]: 100 * x["accuracy"][f] for x in mine}, sources={source})
                scores.append(score_row(f"{name}, first {float(f):.0%} of the text", variant, measure,
                                        "accuracy (%)", plain=model))
        curves.append(curve(f"{name}: accuracy on partial text{note}", "Share of the text read (%)",
                            "Test accuracy (%)", series))
    return report(cells, scores, curves)


TASKS = {"H1": h1, "H2": h2, "H3": h3, "H4": h4, "H5": h5,
         "S1": s1, "S2": s2, "S3": s3, "S4": s4, "S5": s5}


# ── Stage 8: exploratory extras ──────────────────────────────────────────────

def estimated_compute_ratio(variant):
    """Estimated energy ÷ the transformer's. Every operation costs the same, so this compares counts."""
    arch = registry.DEFAULT_ARCH
    sizes = [arch[k] for k in ("max_len", "embed_dim", "ffn_dim", "num_layers")]
    kept = kwta_k(arch["ffn_dim"], registry.get(variant).flags["kwta_frac"])
    return energy.transformer_encoder_ops(*sizes, kept) / energy.transformer_encoder_ops(*sizes)


def _active_units_fact(r, name, variant, per_class):
    runs = list(r.classifier_runs("banking77", variant, per_class).values())
    if not runs:
        return []
    layers = sorted(runs[0]["activity_rates"])
    shares = [100 * float(np.mean([x["activity_rates"][layer] for x in runs])) for layer in layers]
    return [f"{name}, {registry.plain(variant)}: {' / '.join(f'{x:.2f}' for x in shares)}% of "
            f"feed-forward units were active by layer, without padding (source: {runs[0]['source']})."]


def kwta(r):
    cells, scores, facts, charts = [], [], [], []
    shares = {v: 100 * registry.get(v).flags["kwta_frac"] for v in registry.KWTA_VARIANTS}
    for n in (10, 25):
        name = f"Exploratory, {setting_name('banking77', n)}"
        base, base_long = (r.classifier("banking77", "baseline", n, tag=tag)
                           for tag in (TAG, LONG_TAGS[TAG]))
        accuracy = {100: list(base.values.values())}
        for variant in registry.KWTA_VARIANTS:
            sparse, sparse_long = (r.classifier("banking77", variant, n, tag=tag)
                                   for tag in (TAG, LONG_TAGS[TAG]))
            primary = variant in KWTA_PRIMARY
            label = f"{name}: {registry.plain(variant)} − transformer"
            cells.append(cell(label, sparse, base, "≈", SMALL_MARGIN,
                              kind="primary" if primary else "exploratory"))
            if sparse_long.values:
                cells.append(cell(f"{label}, longer training (P3)", sparse_long, base_long, "≈",
                                  SMALL_MARGIN, kind="secondary" if primary else "exploratory"))
            accuracy[shares[variant]] = list(sparse.values.values())
            facts += _active_units_fact(r, name, variant, n)
        for variant in ("baseline", *registry.KWTA_VARIANTS):
            for metric, title in (("acc", "accuracy (%)"), ("macro_f1", "macro-F1 (%)")):
                scores.append(score_row(name, variant, r.classifier("banking77", variant, n, metric),
                                        title))
        charts.append(curve(f"{name}: accuracy", "Feed-forward units kept per word (%, log scale)",
                            "Test accuracy (%)", {"baseline": accuracy}, log=True))
    ratios = {v: estimated_compute_ratio(v) for v in registry.KWTA_VARIANTS}
    facts += [f"Exploratory, {registry.plain(v)}: estimated energy ÷ transformer = {ratio:.4f}. "
              "This is calculated from operation counts at 128 tokens, not measured (source: "
              "src/energy.py)." for v, ratio in ratios.items()]
    charts.append(curve("Exploratory: estimated energy (not measured)",
                        "Feed-forward units kept per word (%, log scale)",
                        "Estimated energy ÷ transformer",
                        {"baseline": {100: [1.0], **{shares[v]: [x] for v, x in ratios.items()}}},
                        log=True))
    return report(cells, scores, charts, facts + _instability_facts(r, "stage8/pivots.json"))


def _memory_use_fact(r, variant):
    """The pre-registered check of whether a model uses its memory."""
    data = r.load("stage8", "memory-banking77.json") or {"runs": []}
    runs = [x for x in data["runs"] if x["variant"] == variant]
    if not runs:
        return []
    chance = 100 * runs[0]["per_class"] / runs[0]["retrieval"]["memory_size"]
    hits = [100 * x["retrieval"]["top_label_is_true"] for x in runs]
    changes = {k: 100 * float(np.mean([x["changes"][k] for x in runs]))
               for k in ("unchanged", "zeroed", "shuffled")}
    drop = changes["unchanged"] - min(changes["zeroed"], changes["shuffled"])
    return [f"Exploratory, memory use in {registry.plain(variant)}: the top retrieved example has "
            f"the true label {np.mean(hits):.2f}% of the time on average "
            f"({' / '.join(f'{x:.2f}' for x in hits)}% by seed; chance is {chance:.2f}%). Above chance: "
            f"{'yes' if np.mean(hits) > chance else 'no'}. Wiping or shuffling the memory costs up "
            f"to {drop:.2f} points. At least {MEMORY_USE_DROP:g} point: "
            f"{'yes' if drop >= MEMORY_USE_DROP else 'no'} (source: stage8/memory-banking77.json)."]


def hybrid(r):
    choice = r.load("stage8", "kwta-choice.json", test=False)
    if choice is None:
        return report()
    sparse = choice["chosen"]
    models = ("baseline", "hmem", sparse, f"{sparse}+hmem")
    name = f"Exploratory, {setting_name('banking77', 10)}"
    labels = (f"{name}: memory gain with the {registry.plain(sparse)} − memory gain with the transformer",
              f"{name}: {registry.plain(models[3])} − {registry.plain(sparse)}")

    def comparisons(tag):
        dense, memory, thin, both = (r.classifier("banking77", v, 10, tag=tag) for v in models)
        return zip(labels, ((both.minus(thin), memory.minus(dense)), (both, thin)))

    cells = [cell(label, a, b, kind=kind)
             for kind, (label, (a, b)) in zip(("primary", "secondary"), comparisons(TAG))]
    for label, (a, b) in comparisons(LONG_TAGS[TAG]):
        cells += _longer_cells(label, a, b, ">", None)
    scores = [score_row(name, v, r.classifier("banking77", v, 10, metric), title) for v in models
              for metric, title in (("acc", "accuracy (%)"), ("macro_f1", "macro-F1 (%)"))]
    accuracy = [list(r.classifier("banking77", v, 10).values.values()) for v in models]
    share = 100 * registry.get(sparse).flags["kwta_frac"]
    chart = curve(f"{name}: with and without memory",
                  "Feed-forward units kept per word (%, log scale)", "Test accuracy (%)",
                  {"baseline": {100: accuracy[0], share: accuracy[2]},
                   "hmem": {100: accuracy[1], share: accuracy[3]}}, log=True)
    facts = ["Exploratory: the share of units was chosen on validation accuracy ("
             + ", ".join(f"{registry.plain(v)} {acc:.2f}%" for v, acc in choice["mean_val_acc"].items())
             + f"). Chosen: {registry.plain(sparse)} (source: stage8/kwta-choice.json)."]
    for variant in (models[1], models[3]):
        facts += _memory_use_fact(r, variant)
        facts += _memory_facts(r, 8, "banking77", variant, f"Exploratory, {registry.plain(variant)}: ")
    return report(cells, scores, [chart], facts + _instability_facts(r, "stage8/pivots.json"))


EXPLORATORY_TASKS = {"KWTA": kwta, "HYBRID": hybrid}


def analyse(P):
    results = Results(P)
    return {task: build(results) for task, build in TASKS.items()}


def analyse_exploratory(P):
    results = Results(P, stages="stage8")
    return {task: build(results) for task, build in EXPLORATORY_TASKS.items()}
