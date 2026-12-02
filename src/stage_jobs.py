"""
Every experiment, as a list of jobs per stage. run_all.py launches them, and decide_pivot.py
reads their logs to decide which ones PIVOTS.md says to rerun.

  1  Phase 1 memory models: training, test scoring, reproduction report
  2  controls, the size-matched transformer, and the memory vs sharpness models (H5)
  3  what the trained memories do (no training)
  4  spiking network: learning check, AG News check, S1 and S5
  5  remaining tasks: CLINC150 (H1), H2, S2, then the extras H3, H4, S3, S4
  6  speed, size and memory use
  7  pivot decisions, final tables and figures
  8  exploratory extras: sparse feed-forward layers, then sparse encoder + memory
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import prepare_data  # noqa: E402
import registry as R  # noqa: E402

PY = sys.executable
RUN_TAG = "p2"
TUNED_TAG = "p2tuned"                # reruns with the settings rule P2 chose
CLS_DATASETS = ["banking77", "20ng"]
CLS_VARIANTS = ["baseline", "hpool", "hmem", "hpool+hmem"]
SEEDS = [27, 28, 29]
EXTRA_SEEDS = [30, 31]            # baseline vs hmem headline only
EXTRA_VARIANTS = ["baseline", "hmem"]
SIZES = [10, 25]
CLINC_SIZE = 5
GEN_STAGE1 = ["attn", "bank0+beta", "bank64"]   # the three Phase 1 generation configs
GEN_STAGE2 = ["bank0", "bank64+beta", "bank0+mhainit", "bank16", "bank256", "bank64+steps2"]
RNN_VARIANTS = ["spiking", "analog"]
REQUIRED_TASKS = ["H1", "H2", "S2"]             # Stage 5 only
EXTRA_TASKS = ["H3", "H4", "S3", "S4"]          # in the order rule P5 adds them

BATCH = 64
CLS_MAX_STEPS, CLS_EVAL_EVERY, GEN_MAX_EPOCHS = 1500, 50, 20
FULL_DATA_EPOCHS = 5
FULL_DATA_SAVE_EVERY = 50          # steps between resume checkpoints
S3_SAVE_EVERY = 5                  # long inputs make each step very slow
S2_DATASETS = ["sst2", "imdb"]
S2_PATIENCE = 2                    # epochs without improvement
NO_EARLY_STOP = 100                # more evaluations than any run has
S2_SWEEP_SEED = 27
S2_SWEEP_THETAS = [0.5, 1.5, 2.0]  # 1.0 is the main run
S3_MICRO_BATCH = {512: 32, 1024: 16, 2048: 8, 4096: 4}
S3_SEED = 27
H2_SIZE = 25
OPEN_VARIANTS = ["baseline", "hmem_open"]
RECALL_VARIANTS = ["attn", "bank64", "bank64+steps2"]
RECALL_MAX_STEPS = 4000
EXPLORATORY_STAGE = 8
EXPLORATORY_DATASET = "banking77"
HYBRID_SIZE = 10

TRAIN_PARTS = ("cls", "gen", "recall")

SMOKE_CLS = ["--max_steps", "20", "--eval_every", "10", "--embed_dim", "32", "--num_layers", "1",
             "--ffn_dim", "64"]
SMOKE_GEN = ["--max_epochs", "1", "--embed_dim", "32", "--num_layers", "1", "--ffn_dim", "64",
             "--num_workers", "0"]
SMOKE_RECALL = ["--max_steps", "4", "--eval_every", "2", "--eval_texts", "4", "--batch_size", "4",
                "--embed_dim", "32", "--num_layers", "1", "--ffn_dim", "64"]
SMOKE_BENCH = ["--n_examples", "1", "--batch_size", "2"]


class Job:
    """One command. `output` is a run folder or a result file. If an input is newer, the job is
    stale and runs again, except training."""

    def __init__(self, part, name, cmd, output=None, group=None, needs=None, datasets=(),
                 optional=(), task=None, comparison=None, variant=None, seed=None, per_class=None,
                 budget=None, cap=None):
        self.part, self.name, self.cmd, self.run_dir, self.group = part, name, cmd, output, group
        self.datasets = tuple(datasets)   # prepared data this job reads
        self.needs = needs or []          # run folders or result files that must exist first
        self.optional = list(optional)    # inputs used if they exist; newer ones make this stale
        self.task = task                  # Stage 5 task, for --task
        # used by decide_pivot.py and the reruns it asks for
        self.comparison, self.variant = comparison, variant
        self.seed, self.per_class = seed, per_class
        self.budget, self.cap = budget, cap   # kind of training limit, and its value

    def status(self):
        if self.run_dir is None:
            return "todo"
        if is_finished(self.run_dir):
            return "stale" if self.is_stale() else "done"
        if os.path.exists(os.path.join(self.run_dir, "ckpt.pt")):
            return "partial"
        return "todo"

    def is_stale(self):
        """Results are out of date if one of their inputs finished after they were written."""
        if self.part in TRAIN_PARTS:
            return False
        made = os.path.getmtime(finished_marker(self.run_dir))
        inputs = map(finished_marker, self.needs + self.optional)
        return any(os.path.getmtime(p) > made for p in inputs if p)


def is_result_file(path):
    return path.endswith((".json", ".csv"))


def finished_marker(path):
    """The file that shows `path` is finished, or None. Running out of memory counts (S3)."""
    options = [path] if is_result_file(path) else [os.path.join(path, f)
                                                   for f in ("summary.json", "oom.json")]
    return next((p for p in options if os.path.exists(p)), None)


def is_finished(path):
    return finished_marker(path) is not None


# ── job builders ─────────────────────────────────────────────────────────────

class Builder:
    def __init__(self, P, device, smoke):
        self.P, self.device, self.smoke, self.jobs = P, device, smoke, []

    def script(self, name, *args):
        return [PY, os.path.join(HERE, name), *map(str, args)]

    def data(self, dataset):
        return self.P.dataset_dir(dataset) + "/"

    def results(self, group):
        return self.P.results(group) + "/"

    def add(self, *args, **kwargs):
        self.jobs.append(Job(*args, **kwargs))
        return self.jobs[-1]

    def cls(self, dataset, variant, per_class, seed, flags=(), group=None, tag=RUN_TAG,
            budget="classification", cap=CLS_MAX_STEPS, task=None, compare=True, needs=(),
            comparison=None):
        base = self.results(group or f"lowdata-{dataset}")
        rd = os.path.join(base, f"{R.run_prefix(variant, seed, per_class)}-{tag}")
        cmd = self.script("train_lowdata.py", "--variant", variant, "--seed", seed,
                          "--per_class", per_class, "--data_dir", self.data(dataset),
                          "--results_base", base, "--run_tag", tag, "--resume",
                          "--device", self.device, *flags)
        family = "/recurrent" if R.get(variant).family == "rnn" else ""
        if compare and comparison is None:
            comparison = f"{os.path.basename(base[:-1])}/n{per_class}{family}"
        return self.add("cls", f"{os.path.basename(base[:-1]).replace('lowdata-', '', 1)}/"
                        f"{os.path.basename(rd)}", cmd + (SMOKE_CLS if self.smoke else []), rd,
                        group=base, needs=list(needs), datasets=[dataset], task=task,
                        comparison=comparison, variant=variant, seed=seed, per_class=per_class, budget=budget, cap=cap)

    def full_data(self, dataset, variant, seed, patience, **kwargs):
        """Whole training split, one evaluation per epoch."""
        epoch = math.ceil(prepare_data.EXPECTED[dataset][0] / BATCH)
        cap = kwargs.pop("cap", None) or FULL_DATA_EPOCHS * epoch
        flags = ["--max_steps", cap, "--eval_every", epoch, "--patience", patience,
                 "--save_every", kwargs.pop("save_every", FULL_DATA_SAVE_EVERY),
                 *kwargs.pop("flags", ())]
        return self.cls(dataset, variant, 0, seed, flags=flags, budget="other", cap=cap, **kwargs)

    def gen(self, variant, seed, needs=()):
        base = self.results("gen-20ng")
        rd = os.path.join(base, f"{R.run_prefix(variant, seed)}-{RUN_TAG}")
        cmd = self.script("train_generation.py", "--seed", seed, *R.train_flags(variant),
                          "--data_dir", self.data("20ng"), "--results_base", base,
                          "--run_tag", RUN_TAG, "--resume", "--device", self.device)
        family = "/recurrent" if R.get(variant).family == "rnn" else ""
        return self.add("gen", f"20ng/{os.path.basename(rd)}",
                        cmd + (SMOKE_GEN if self.smoke else []), rd, group=base,
                        needs=list(needs), datasets=["20ng"], comparison=f"gen-20ng{family}", variant=variant,
                        seed=seed, budget="generation", cap=GEN_MAX_EPOCHS)

    def score_cls(self, stage, dataset, variants, sizes, needs, group=None, name=None,
                  tag=RUN_TAG, seeds=SEEDS, task=None):
        out = self.P.results(f"stage{stage}", f"lowdata-test-{name or dataset}.json")
        cmd = self.script("lowdata_test.py", "--results_base",
                          self.results(group or f"lowdata-{dataset}"),
                          "--data_dir", self.data(dataset), "--seeds", *seeds,
                          "--per_class_sizes", *sizes, "--variants", *variants,
                          "--run_tag", tag, "--device", self.device, "--output", out)
        return self.add("score", f"score/{os.path.basename(out)[:-5]}", cmd, out,
                        needs=[j.run_dir for j in needs], datasets=[dataset], task=task)

    def score_gen(self, stage, variants, needs):
        out = self.P.results(f"stage{stage}", "generation-test-20ng.json")
        cmd = self.script("generation_test.py", "--results_base", self.results("gen-20ng"),
                          "--data_dir", self.data("20ng"), "--seeds", *SEEDS,
                          "--variants", *variants, "--run_tag", RUN_TAG,
                          "--device", self.device, "--output", out)
        return self.add("score", "score/generation-test-20ng", cmd, out,
                        needs=[j.run_dir for j in needs], datasets=["20ng"])

    def run_path(self, group, variant, seed, per_class=None, tag=RUN_TAG):
        """A run trained in an earlier stage."""
        return os.path.join(self.P.results(group), f"{R.run_prefix(variant, seed, per_class)}-{tag}")

    def controls(self, dataset, sizes, task=None):
        for seed in SEEDS:
            for n in sizes:
                base = self.results(f"controls-{dataset}")
                source = self.run_path(f"lowdata-{dataset}", "baseline", seed, n)
                rd = os.path.join(base, f"controls-n{n}-seed{seed}-{RUN_TAG}")
                cmd = self.script("lowdata_controls.py", "--baseline_dir", source, "--seed", seed,
                                  "--per_class", n, "--data_dir", self.data(dataset),
                                  "--results_base", base, "--run_tag", RUN_TAG,
                                  "--device", self.device)
                self.add("control", f"{dataset}/{os.path.basename(rd)}", cmd, rd,
                         needs=[source], datasets=[dataset], task=task)

    def labeled_diagnostics(self, stage, dataset, sizes, task=None,
                            variants=("hmem", "hpool+hmem")):
        out = self.P.results(f"stage{stage}", f"memory-{dataset}.json")
        cmd = self.script("memory_diagnostics.py", "labeled", "--results_base",
                          self.results(f"lowdata-{dataset}"), "--data_dir", self.data(dataset),
                          "--seeds", *SEEDS, "--per_class_sizes", *sizes,
                          "--variants", *variants, "--run_tag", RUN_TAG,
                          "--device", self.device, "--output", out)
        needs = [self.run_path(f"lowdata-{dataset}", v, s, n)
                 for v in variants for s in SEEDS for n in sizes]
        self.add("diagnostic", f"diagnostic/memory-{dataset}", cmd, out, needs=needs,
                 datasets=[dataset], task=task)


def h1_combos(variants, sizes):
    combos = [(s, n, v) for s in SEEDS for n in sizes for v in variants]
    return combos + [(s, n, v) for s in EXTRA_SEEDS for n in sizes for v in EXTRA_VARIANTS]


# ── stages ───────────────────────────────────────────────────────────────────

def stage1(b):
    cls = {ds: [b.cls(ds, v, n, s) for s, n, v in h1_combos(CLS_VARIANTS, SIZES)]
           for ds in CLS_DATASETS}
    gen = [b.gen(v, s) for v in GEN_STAGE1 for s in SEEDS]
    for ds in CLS_DATASETS:
        b.score_cls(1, ds, CLS_VARIANTS, SIZES, cls[ds], seeds=SEEDS + EXTRA_SEEDS)
    b.score_gen(1, GEN_STAGE1, gen)
    cmd = [PY, os.path.join(HERE, "compare.py"), "--results_dir", b.P["results_dir"],
           "--tag", RUN_TAG, "--out", b.P.results("stage1", "REPRO_REPORT.md")]
    b.add("compare", "compare/REPRO_REPORT", cmd)


def stage2(b):
    wide = {ds: [b.cls(ds, "baseline_wide", n, s) for s in SEEDS for n in SIZES]
            for ds in CLS_DATASETS}
    gen = [b.gen(v, s) for v in GEN_STAGE2 for s in SEEDS]
    for ds in CLS_DATASETS:
        b.controls(ds, SIZES)
    for ds in CLS_DATASETS:
        b.score_cls(2, ds, ["baseline_wide"], SIZES, wide[ds])
    b.score_gen(2, GEN_STAGE2, gen)


def stage3(b):
    for ds in CLS_DATASETS:
        b.labeled_diagnostics(3, ds, SIZES)
    variants = [v for v in GEN_STAGE1 + GEN_STAGE2 if R.get(v).flags["bank_size"]]
    out = b.P.results("stage3", "slots-20ng.json")
    cmd = b.script("memory_diagnostics.py", "slots", "--results_base", b.results("gen-20ng"),
                   "--data_dir", b.data("20ng"), "--seeds", *SEEDS, "--run_tag", RUN_TAG,
                   "--device", b.device, "--output", out)
    b.add("diagnostic", "diagnostic/slots-20ng", cmd, out, datasets=["20ng"],
          needs=[b.run_path("gen-20ng", v, s) for v in variants for s in SEEDS])


def stage4(b):
    out = b.P.results("stage4", "recurrent-check.json")
    cmd = [PY, os.path.join(HERE, "check_recurrent.py"), "--device", b.device,
           "--paths", b.P["_config_file"]]
    if b.smoke:
        cmd += ["--steps", "5", "--embed_dim", "32", "--num_layers", "1", "--report_only"]
    b.add("check", "check/learns-128-examples", cmd, out, datasets=["agnews"])
    # the replication keeps the work log's budget, so no pivot rule applies to it
    agnews = [b.full_data("agnews", v, SEEDS[0], NO_EARLY_STOP, compare=False, needs=[out])
              for v in RNN_VARIANTS]
    score = b.score_cls(4, "agnews", RNN_VARIANTS, [0], agnews, seeds=SEEDS[:1])
    # S1 and S5 wait for both checks; a person still has to judge the AG News result
    checks = [out, score.run_dir]
    cls = {ds: [b.cls(ds, v, n, s, needs=checks) for s in SEEDS for n in SIZES for v in RNN_VARIANTS]
           for ds in CLS_DATASETS}
    gen = [b.gen(v, s, needs=checks) for s in SEEDS for v in RNN_VARIANTS]
    for ds in CLS_DATASETS:
        b.score_cls(4, ds, RNN_VARIANTS, SIZES, cls[ds])
    b.score_gen(4, RNN_VARIANTS, gen)


def stage5(b):
    _clinc150(b)
    _open_intents(b)
    _sentiment(b)
    _corruption(b)
    _recall(b)
    _long_inputs(b)
    _streaming(b)


def _clinc150(b):
    variants, sizes = CLS_VARIANTS + ["baseline_wide"], [CLINC_SIZE]
    runs = [b.cls("clinc150", v, n, s, task="H1") for s, n, v in h1_combos(variants, sizes)]
    b.controls("clinc150", sizes, task="H1")
    b.score_cls(5, "clinc150", variants, sizes, runs, seeds=SEEDS + EXTRA_SEEDS, task="H1")
    b.labeled_diagnostics(5, "clinc150", sizes, task="H1")


def _open_intents(b):
    runs = [b.cls("banking77-seen", v, H2_SIZE, s, task="H2") for s in SEEDS for v in OPEN_VARIANTS]
    out = b.P.results("stage5", "open-intents.json")
    cmd = b.script("open_intents_test.py", "--results_base", b.results("lowdata-banking77-seen"),
                   "--seen_dir", b.data("banking77-seen"), "--full_dir", b.data("banking77"),
                   "--seeds", *SEEDS, "--per_class", H2_SIZE, "--run_tag", RUN_TAG,
                   "--device", b.device, "--output", out)
    b.add("score", "score/open-intents", cmd + (["--finetune_steps", "2"] if b.smoke else []), out,
          needs=[j.run_dir for j in runs], datasets=["banking77", "banking77-seen"], task="H2")


def _sentiment(b):
    for ds in S2_DATASETS:
        variants = ["baseline"] + RNN_VARIANTS
        runs = [b.full_data(ds, v, s, S2_PATIENCE, task="S2") for s in SEEDS for v in variants]
        b.score_cls(5, ds, variants, [0], runs, task="S2")
        for theta in S2_SWEEP_THETAS:
            tag = f"{RUN_TAG}-theta{theta}"
            run = b.full_data(ds, "spiking", S2_SWEEP_SEED, S2_PATIENCE, task="S2", tag=tag,
                              flags=["--theta", theta], compare=False)
            b.score_cls(5, ds, ["spiking"], [0], [run], name=f"{ds}-theta{theta}", tag=tag,
                        seeds=[S2_SWEEP_SEED], task="S2")


def _corruption(b):
    for ds in CLS_DATASETS:
        out = b.P.results("stage5", f"corruption-{ds}.json")
        cmd = b.script("corruption_test.py", "--results_base", b.results(f"lowdata-{ds}"),
                       "--data_dir", b.data(ds), "--seeds", *SEEDS, "--per_class_sizes", *SIZES,
                       "--run_tag", RUN_TAG, "--device", b.device, "--output", out)
        needs = [b.run_path(f"lowdata-{ds}", v, s, n) for v in ("baseline", "baseline_wide", "hmem")
                 for s in SEEDS for n in SIZES]
        b.add("score", f"score/corruption-{ds}", cmd, out, needs=needs, datasets=[ds], task="H3")


def _recall(b):
    base = b.results("recall")
    for s in SEEDS:
        for v in RECALL_VARIANTS:
            rd = os.path.join(base, f"recall-{v}-seed{s}-{RUN_TAG}")
            cmd = b.script("train_recall.py", "--variant", v, "--seed", s, "--results_base", base,
                           "--run_tag", RUN_TAG, "--max_steps", RECALL_MAX_STEPS, "--resume",
                           "--device", b.device)
            b.add("recall", f"recall/{os.path.basename(rd)}",
                  cmd + (SMOKE_RECALL if b.smoke else []), rd, group=base, task="H4",
                  comparison="recall", variant=v, seed=s, budget="other", cap=RECALL_MAX_STEPS)


def _long_inputs(b):
    out = b.P.results("stage5", "scaling.json")
    cmd = b.script("cost_tests.py", "scaling", "--device", b.device, "--output", out)
    if b.smoke:
        cmd += ["--lengths", "1024", "2048", "--batch_size", "2", "--embed_dim", "32",
                "--num_layers", "1"]
    b.add("bench", "bench/scaling", cmd, out, task="S3")
    for length, micro_batch in S3_MICRO_BATCH.items():
        group = f"lowdata-imdb-bytes-{length}"
        epoch = math.ceil(prepare_data.EXPECTED["imdb-bytes"][0] / BATCH)
        # in the smoke test, 8-byte texts keep the recurrent models fast
        flags = ["--max_len", 8 if b.smoke else length, "--micro_batch", micro_batch, "--record_oom"]
        runs = [b.full_data("imdb-bytes", v, S3_SEED, NO_EARLY_STOP, group=group, cap=epoch,
                            save_every=S3_SAVE_EVERY,
                            task="S3", flags=flags, compare=False)
                for v in ["baseline"] + RNN_VARIANTS]
        b.score_cls(5, "imdb-bytes", ["baseline"] + RNN_VARIANTS, [0], runs, group=group,
                    name=f"imdb-bytes-{length}", seeds=[S3_SEED], task="S3")


def _streaming(b):
    for ds, n in (("banking77", max(SIZES)), ("imdb", 0)):
        out = b.P.results("stage5", f"streaming-{ds}.json")
        cmd = b.script("cost_tests.py", "streaming", "--results_base", b.results(f"lowdata-{ds}"),
                       "--data_dir", b.data(ds), "--per_class", n, "--seeds", *SEEDS,
                       "--run_tag", RUN_TAG, "--tuned_tag", TUNED_TAG, "--device", b.device,
                       "--output", out)
        needs = [b.run_path(f"lowdata-{ds}", v, s, n) for v in ["baseline"] + RNN_VARIANTS
                 for s in SEEDS]
        tuned = [b.run_path(f"lowdata-{ds}", v, s, n, TUNED_TAG) for v in RNN_VARIANTS for s in SEEDS]
        b.add("bench", f"bench/streaming-{ds}", cmd, out, needs=needs, optional=tuned,
              datasets=[ds], task="S4")


def stage6(b):
    configs = [(ds, "cls", max(SIZES)) for ds in CLS_DATASETS]
    configs += [("clinc150", "cls", CLINC_SIZE), ("imdb", "cls", None), ("sst2", "cls", None),
                ("20ng", "gen", None)]
    for ds, family, per_class in configs:
        vocab, classes = prepare_data.EXPECTED_VOCAB[ds], prepare_data.NUM_CLASSES[ds]
        out = b.P.results("stage6", f"bench-{family}-{ds}.csv")
        cmd = b.script("bench.py", "--family", family, "--vocab_size", vocab,
                       "--n_examples", prepare_data.EXPECTED[ds][2], "--device", b.device,
                       "--out", out)
        if family == "cls":
            cmd += ["--num_classes", str(classes)]
            if per_class is None:
                cmd += ["--variants", "baseline", *RNN_VARIANTS]
            else:
                cmd += ["--per_class", str(per_class)]
        b.add("bench", f"bench/{family}-{ds}", cmd + (SMOKE_BENCH if b.smoke else []), out)


def stage7(b):
    for script in ("decide_pivot.py", "collect.py"):
        cmd = [PY, os.path.join(HERE, script), "--paths", b.P["_config_file"]]
        b.add("report", f"report/{script[:-3]}", cmd)


def kwta_choice_path(P):
    return P.results(f"stage{EXPLORATORY_STAGE}", "kwta-choice.json")


def _sparsity_sweep(b, per_class):
    return [b.cls(EXPLORATORY_DATASET, v, per_class, s,
                  comparison=f"kwta-{EXPLORATORY_DATASET}/n{per_class}")
            for v in ("baseline", *R.KWTA_VARIANTS) for s in SEEDS]


def stage8(b):
    """Run this stage twice: the first run saves the choice that the remaining jobs need."""
    runs = _sparsity_sweep(b, HYBRID_SIZE)
    choice = kwta_choice_path(b.P)
    b.add("report", "report/kwta-choice", b.script("choose_sparsity.py", "--paths", b.P["_config_file"]),
          choice, needs=[j.run_dir for j in runs if j.variant in R.KWTA_VARIANTS])
    if not os.path.exists(choice):
        return
    with open(choice) as f:
        sparse = json.load(f)["chosen"]
    hybrid = f"{sparse}+hmem"
    runs += [b.cls(EXPLORATORY_DATASET, v, HYBRID_SIZE, s,
                   comparison=f"hybrid-{EXPLORATORY_DATASET}/n{HYBRID_SIZE}")
             for v in ("baseline", "hmem", sparse, hybrid) for s in SEEDS]
    runs += _sparsity_sweep(b, 25)
    b.score_cls(EXPLORATORY_STAGE, EXPLORATORY_DATASET,
                ["baseline", *R.KWTA_VARIANTS, "hmem", hybrid], SIZES, runs)
    b.labeled_diagnostics(EXPLORATORY_STAGE, EXPLORATORY_DATASET, [HYBRID_SIZE],
                          variants=("hmem", hybrid))
    b.add("report", "report/collect",
          b.script("collect.py", "--exploratory", "--paths", b.P["_config_file"]))


STAGES = {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5, 6: stage6, 7: stage7,
          EXPLORATORY_STAGE: stage8}


def pivots_dir(P, stage):
    """Stage 8 has its own rerun decisions, so it can't change the Phase 2 ones."""
    return P.results(f"stage{stage}") if stage == EXPLORATORY_STAGE else P["results_dir"]


def jobs_for(stage, P, device="auto", smoke=False):
    b = Builder(P, device, smoke)
    STAGES[stage](b)
    return b.jobs


# ── reruns asked for by decide_pivot.py ──────────────────────────────────────

def pivot_jobs(jobs, reruns):
    """Copies of `jobs` for each rerun entry, in separate run folders, plus their test scoring."""
    out, scores = [], {}
    for entry in reruns:
        tag, copies = entry["tag"], {}
        for job in jobs:
            if (job.comparison is None or job.comparison != entry["comparison"]
                    or (entry["seeds"] and job.seed not in entry["seeds"])
                    or (entry["variants"] and job.variant not in entry["variants"])):
                continue
            run_dir = job.run_dir[:-len(RUN_TAG)] + tag
            copies[job.run_dir] = Job(job.part, f"{job.name[:-len(RUN_TAG)]}{tag}",
                                      job.cmd + [*entry["flags"], "--run_tag", tag], run_dir,
                                      group=job.group, datasets=job.datasets, task=job.task)
        out += copies.values()
        if not entry["score"]:
            continue
        for job in jobs:
            if job.part == "score" and "--run_tag" in job.cmd and set(job.needs) & set(copies):
                path = f"{job.run_dir[:-len('.json')]}-{tag}.json"
                needs = [copies[p].run_dir for p in job.needs if p in copies]
                if path in scores:
                    scores[path].needs += needs
                else:
                    scores[path] = Job("score", f"{job.name}-{tag}",
                                       job.cmd + ["--run_tag", tag, "--output", path], path,
                                       needs=needs, datasets=job.datasets, task=job.task)
    return out + list(scores.values())
