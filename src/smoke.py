"""
CPU smoke test on tiny synthetic data. Must pass before any real run, and the tested stage (not the
stages it needs) must finish in < 15 min.

    python src/smoke.py --stage 0          # setup: unit tests + every Phase 1 script end to end
    python src/smoke.py --stage 0 --keep   # keep the temp folder to inspect outputs
    python src/smoke.py --stage 5          # tiny versions of the stages it needs, then Stage 5
    python src/smoke.py --stage 7          # the whole project: Stages 1-7
    python src/smoke.py --stage 8          # the exploratory extras

Stages 2-8 train in parallel shards to save time. The numbers produced mean nothing; the smoke test
only shows that every script runs, finds its inputs and writes its outputs.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
BUDGET_S = 15 * 60


class Smoke:
    def __init__(self, work):
        self.work, self.t0, self.rows = work, time.time(), []
        self.budget_start = self.t0   # later stages reset this after the stages they need

    def run(self, label, cmd, cwd=None, expect=None):
        t = time.time()
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4"),
               "CUDA_VISIBLE_DEVICES": ""}            # CPU only, as the spec requires
        res = subprocess.run(cmd, cwd=cwd or ROOT, env=env, capture_output=True, text=True)
        dt = time.time() - t
        ok = res.returncode == 0
        missing = [p for p in (expect or []) if not glob.glob(p)]
        ok = ok and not missing
        self.rows.append((label, ok, dt))
        print(f"[{'PASS' if ok else 'FAIL'}] {label:55s} {dt:6.1f}s", flush=True)
        if not ok:
            print("---- stdout (tail) ----\n" + "\n".join(res.stdout.splitlines()[-30:]))
            print("---- stderr (tail) ----\n" + "\n".join(res.stderr.splitlines()[-30:]))
            if missing:
                print("missing expected outputs:", missing)
            raise SystemExit(f"smoke failed at: {label}")
        return res


def stage0(s: Smoke):
    w = s.work
    data = os.path.join(w, "data", "tiny")
    res_cls = os.path.join(w, "results", "lowdata-tiny")
    res_gen = os.path.join(w, "results", "gen-tiny")
    s.run("pytest (all unit tests)", [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"])
    s.run("tiny synthetic data", [PY, "src/make_tiny_data.py", "--out_dir", data,
                                  "--num_classes", "5", "--per_class_train", "30"],
          expect=[os.path.join(data, "config.json")])
    s.run("train_lowdata.py: 4 variants x 1 seed, 20 steps",
          [PY, "src/train_lowdata.py", "--seed", "27", "--per_class", "10", "--variant", "all",
           "--max_steps", "20", "--eval_every", "10", "--data_dir", data + "/", "--results_base", res_cls + "/"],
          expect=[os.path.join(res_cls, f"lowdata-{v}-n10-seed27-local", "summary.json")
                  for v in ("baseline", "hpool", "hmem", "hpool+hmem")])
    s.run("lowdata_test.py: test-set scoring of all 4",
          [PY, "src/lowdata_test.py", "--results_base", res_cls + "/", "--data_dir", data + "/",
           "--seeds", "27", "--per_class_sizes", "10", "--output", os.path.join(w, "results", "lowdata-test-tiny.json")],
          expect=[os.path.join(w, "results", "lowdata-test-tiny.json")])
    base_dir = glob.glob(os.path.join(res_cls, "lowdata-baseline-n10-seed27-*"))[0]
    s.run("lowdata_controls.py: kNN, soft lookup, TF-IDF",
          [PY, "src/lowdata_controls.py", "--baseline_dir", base_dir, "--seed", "27", "--per_class", "10",
           "--data_dir", data + "/", "--results_base", os.path.join(w, "results", "controls-tiny") + "/"],
          expect=[os.path.join(w, "results", "controls-tiny", "*", "summary.json")])
    import registry as R
    for v in ("attn", "bank0", "bank64+beta"):
        s.run(f"train_generation.py: {v}, 1 epoch",
              [PY, "src/train_generation.py", "--seed", "27", *R.train_flags(v), "--max_epochs", "1",
               "--embed_dim", "64", "--ffn_dim", "128", "--data_dir", data + "/", "--results_base", res_gen + "/"],
              expect=[os.path.join(res_gen, f"gen-{v}-seed27-local", "summary.json")])
    out = s.run("generation_test.py: finds and scores all 3",
                [PY, "src/generation_test.py", "--results_base", res_gen + "/", "--data_dir", data + "/",
                 "--seeds", "27", "--output", os.path.join(w, "results", "gen-test-tiny.json")],
                expect=[os.path.join(w, "results", "gen-test-tiny.json")])
    found = set(json.load(open(os.path.join(w, "results", "gen-test-tiny.json")))["summary"])
    if found != {"attn", "bank0", "bank64+beta"}:
        raise SystemExit(f"generation_test found {found}")
    s.run("bench.py: classifiers on CPU (tiny vocab)",
          [PY, "src/bench.py", "--family", "cls", "--vocab_size", "302", "--num_classes", "5",
           "--n_examples", "64", "--device", "cpu", "--out", os.path.join(w, "results", "bench-cls.csv")],
          expect=[os.path.join(w, "results", "bench-cls.csv")])
    s.run("bench.py: decoders on CPU (tiny vocab)",
          [PY, "src/bench.py", "--family", "gen", "--vocab_size", "302", "--n_examples", "64",
           "--device", "cpu", "--out", os.path.join(w, "results", "bench-gen.csv")],
          expect=[os.path.join(w, "results", "bench-gen.csv")])
    s.run("runinfo.py header", [PY, "src/runinfo.py"])
    s.run("provenance + NAMES.md check", [PY, "src/provenance.py", "check"])
    s.run("gen_names.py --check", [PY, "src/gen_names.py", "--check"])


SHARDS = 4
# what to run first; Stage 8 lists itself because its second run needs the first run's choice
NEEDS = {2: (1,), 3: (1, 2), 4: (), 5: (1, 2, 4), 6: (), 7: (1, 2, 3, 4, 5, 6), 8: (1, 8)}


def _write_paths(w):
    cfg = os.path.join(w, "paths.yaml")
    with open(cfg, "w") as f:
        dirs = {"data_dir": "data", "results_dir": "results", "logs_dir": "logs",
                "hf_cache": "hf_cache", "final_results_dir": "final-results"}
        f.write("".join(f"{k}: {os.path.join(w, v)}\n" for k, v in dirs.items()))
    return cfg


def _make_all_data(w):
    import prepare_data
    from make_tiny_data import make
    data = lambda name: os.path.join(w, "data", name)
    for ds, classes in (("banking77", 6), ("20ng", 4), ("agnews", 4), ("clinc150", 5),
                        ("sst2", 2), ("imdb", 2)):
        make(data(ds), num_classes=classes, per_class_train=40)
    prepare_data.derive_imdb_bytes(data("imdb"), data("imdb-bytes"))
    prepare_data.derive_banking77_seen(data("banking77"), data("banking77-seen"), num_unseen=2)


def _run_shards(s, stage, cfg):
    """Train one stage's runs in parallel, one CPU thread per shard."""
    t = time.time()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    ok = True
    for part in ("cls", "gen", "recall"):
        procs = [subprocess.Popen(
            [PY, "src/run_all.py", "--stage", str(stage), "--paths", cfg, "--device", "cpu",
             "--smoke", "--part", part, "--shard", f"{k}/{SHARDS}"], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for k in range(1, SHARDS + 1)]
        for p in procs:
            out, _ = p.communicate()
            if p.returncode:
                ok = False
                print(out[-2000:])
    label = f"stage {stage}: training runs in {SHARDS} shards"
    s.rows.append((label, ok, time.time() - t))
    print(f"[{'PASS' if ok else 'FAIL'}] {label:55s} {time.time() - t:6.1f}s", flush=True)
    if not ok:
        raise SystemExit(f"smoke failed at: {label}")


def later_stage(s: Smoke, stage: int):
    import results_analysis
    import stage_jobs
    from paths import load_paths
    cfg = _write_paths(s.work)
    _make_all_data(s.work)
    P = load_paths(cfg)
    for n in (*NEEDS[stage], stage):
        s.budget_start = time.time()
        jobs = stage_jobs.jobs_for(n, P, "cpu", smoke=True)
        cmd = [PY, "src/run_all.py", "--stage", str(n), "--paths", cfg, "--device", "cpu", "--smoke"]
        if n == 4:
            _check_stage4_waits(s, cmd, P)
        if any(j.part in stage_jobs.TRAIN_PARTS for j in jobs):
            _run_shards(s, n, cfg)
        s.run(f"stage {n}: everything else", cmd, expect=[j.run_dir for j in jobs if j.run_dir])
    out = s.run(f"stage {stage} again: finished work is skipped", cmd)
    repeatable = sum(j.run_dir is not None for j in jobs)
    if out.stdout.count("skip (done)") != repeatable:
        raise SystemExit(f"expected {repeatable} skips:\n{out.stdout[-2000:]}")
    if stage == 7:
        _check_final_results(results_analysis.analyse(P), P["final_results_dir"])
    if stage == stage_jobs.EXPLORATORY_STAGE:
        _check_final_results(results_analysis.analyse_exploratory(P),
                             P.final_results("exploratory"))


def _check_stage4_waits(s, cmd, P):
    """Stage 4 training waits for its two checks; then this runs them."""
    out = s.run("stage 4: training waits for the checks", cmd + ["--part", "cls"])
    if "run  " in out.stdout or glob.glob(P.results("lowdata-agnews", "*")):
        raise SystemExit("Stage 4 training started before the learning check passed")
    s.run("stage 4: learning check", cmd + ["--part", "check"])
    s.run("stage 4: AG News check", cmd + ["--dataset", "agnews"],
          expect=[P.results("stage4", "lowdata-test-agnews.json")])


def _check_final_results(reports, out):
    import results_analysis
    pending = [(task, c["label"]) for task, report in reports.items()
               # CPUs have no peak-memory counter, so S3's memory slopes stay pending
               for c in report["cells"] if c["verdict"] == results_analysis.PENDING
               and "peak memory slope" not in c["label"]]
    if pending:
        raise SystemExit(f"comparisons with no result: {pending}")
    for task in reports:
        if not os.path.exists(os.path.join(out, f"{task}.png")):
            raise SystemExit(f"no figure for {task}")


def stage1(s: Smoke):
    """run_all.py end to end on tiny data: train all 73 runs, score, compare, skip, guard."""
    from make_tiny_data import make
    w = s.work
    for ds, nc in (("banking77", 6), ("20ng", 4)):
        make(os.path.join(w, "data", ds), num_classes=nc, per_class_train=30)
    cfg = _write_paths(w)
    ra = [PY, "src/run_all.py", "--stage", "1", "--paths", cfg, "--device", "cpu", "--smoke"]
    s.run("run_all --list (77 jobs)", ra + ["--list"])
    s.run("run_all cls, shard 1/2 (half the classification runs)", ra + ["--part", "cls", "--shard", "1/2"])
    s.run("run_all score before training finishes: waits, no output", ra + ["--part", "score"])
    if glob.glob(os.path.join(w, "results", "stage1", "lowdata-test-*.json")):
        raise SystemExit("scoring ran before training finished")
    s.run("run_all all: rest of training, scoring, compare", ra)
    done = glob.glob(os.path.join(w, "results", "*", "*-p2", "summary.json"))
    if len(done) != 73:
        raise SystemExit(f"expected 73 finished runs, found {len(done)}")
    for f in ("lowdata-test-banking77.json", "lowdata-test-20ng.json", "generation-test-20ng.json", "REPRO_REPORT.md"):
        if not os.path.exists(os.path.join(w, "results", "stage1", f)):
            raise SystemExit(f"missing {f}")
    t = json.load(open(os.path.join(w, "results", "stage1", "lowdata-test-banking77.json")))
    hm = t["by_per_class"]["10"]["variants"]["hmem"]
    if hm["seeds"] != [27, 28, 29, 30, 31] or "baseline" not in hm["vs"]:
        raise SystemExit("scoring output incomplete")
    out = s.run("run_all again: everything skipped", ra)
    if out.stdout.count("skip (done)") != 76:      # compare always re-runs (cheap)
        raise SystemExit(f"expected 76 skips, got {out.stdout.count('skip (done)')}")
    # hardware guard: pretend one banking77 run was trained on another GPU, then add a new run
    victim = glob.glob(os.path.join(w, "results", "lowdata-banking77", "*-p2"))[0]
    c = json.load(open(os.path.join(victim, "run_config.json"))); c["device_name"] = "Tesla P100-PCIE-16GB"
    json.dump(c, open(os.path.join(victim, "run_config.json"), "w"))
    shutil.rmtree(glob.glob(os.path.join(w, "results", "lowdata-banking77", "lowdata-hpool-n25-seed29-p2"))[0])
    res = subprocess.run(ra + ["--part", "cls", "--dataset", "banking77"], cwd=ROOT, capture_output=True, text=True)
    ok = res.returncode != 0 and "REFUSED" in res.stdout
    s.rows.append(("run_all refuses to mix hardware in a comparison", ok, 0.0))
    print(f"[{'PASS' if ok else 'FAIL'}] {'run_all refuses to mix hardware in a comparison':55s}", flush=True)
    if not ok:
        raise SystemExit(res.stdout[-2000:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=0, choices=range(9))
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    work = tempfile.mkdtemp(prefix="brainswap-smoke-")
    s = Smoke(work)
    try:
        if a.stage in NEEDS:
            later_stage(s, a.stage)
        else:
            {0: stage0, 1: stage1}[a.stage](s)
    finally:
        total, timed = time.time() - s.t0, time.time() - s.budget_start
        print(f"\n{sum(ok for _, ok, _ in s.rows)}/{len(s.rows)} steps passed in {total:.0f}s "
              f"({timed:.0f}s of it counts towards the {BUDGET_S}s budget); work dir {work}{'' if a.keep else ' (deleted)'}")
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    if timed > BUDGET_S:
        raise SystemExit("smoke test exceeded the 15-minute budget")


if __name__ == "__main__":
    main()
