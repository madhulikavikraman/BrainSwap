"""
One launcher for every platform (laptop, Colab, CARC). It loops over a stage's experiments,
skips finished runs (summary.json present), resumes partial ones (ckpt.pt present), and refuses
to mix hardware inside one comparison group.

    python scripts/run_all.py --stage 1 --list                  # what will run, and what is done
    python scripts/run_all.py --stage 1 --part cls --device cpu # all classification training
    python scripts/run_all.py --stage 1 --part gen --device cuda
    python scripts/run_all.py --stage 1 --part score            # test scoring (after training)
    python scripts/run_all.py --stage 1 --part compare          # reproduction report vs Phase 1
    python scripts/run_all.py --stage 1 --part cls --shard 2/8  # this machine's share (k of n)

Safe to stop and rerun at any time: rerunning the same command continues where it stopped.
Splitting work across people/machines: give each a different --shard k/n with the same n,
but keep every shard of one --part on the SAME hardware type.
"""
import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
SRC = os.path.join(PHASE2, "src")
sys.path.insert(0, SRC)

from paths import add_paths_arg, load_paths  # noqa: E402

RUN_TAG = "p2"
CLS_DATASETS = ["banking77", "20ng"]
CLS_VARIANTS = ["baseline", "hpool", "hmem", "hpool+hmem"]
SEEDS = [27, 28, 29]
EXTRA_SEEDS = [30, 31]            # baseline vs hmem headline only
EXTRA_VARIANTS = ["baseline", "hmem"]
SIZES = [10, 25]
GEN_STAGE1 = ["attn", "bank0+beta", "bank64"]   # the three Phase 1 generation configs

SMOKE_CLS = ["--max_steps", "20", "--eval_every", "10", "--embed_dim", "32", "--num_layers", "1",
             "--ffn_dim", "64"]
SMOKE_GEN = ["--max_epochs", "1", "--embed_dim", "32", "--num_layers", "1", "--ffn_dim", "64",
             "--num_workers", "0"]


class Job:
    def __init__(self, part, name, cmd, run_dir=None, group=None, needs=None, datasets=()):
        self.part, self.name, self.cmd, self.run_dir, self.group = part, name, cmd, run_dir, group
        self.datasets = tuple(datasets)   # prepared data this job reads
        self.needs = needs or []   # run dirs that must be complete first (scoring)

    def status(self):
        if self.run_dir is None:
            return "todo"
        if os.path.exists(os.path.join(self.run_dir, "summary.json")):
            return "done"
        if os.path.exists(os.path.join(self.run_dir, "ckpt.pt")):
            return "partial"
        return "todo"


def stage1_jobs(P, device, smoke=False):
    py = sys.executable
    jobs = []
    for ds in CLS_DATASETS:
        data = P.dataset_dir(ds) + "/"
        base = P.results(f"lowdata-{ds}") + "/"
        combos = [(s, n, v) for s in SEEDS for n in SIZES for v in CLS_VARIANTS]
        combos += [(s, n, v) for s in EXTRA_SEEDS for n in SIZES for v in EXTRA_VARIANTS]
        for s, n, v in combos:
            rd = os.path.join(base, f"lowdata-{v}-n{n}-seed{s}-{RUN_TAG}")
            cmd = [py, os.path.join(SRC, "train_lowdata.py"), "--variant", v, "--seed", str(s),
                   "--per_class", str(n), "--data_dir", data, "--results_base", base,
                   "--run_tag", RUN_TAG, "--resume", "--device", device] + (SMOKE_CLS if smoke else [])
            jobs.append(Job("cls", f"{ds}/{os.path.basename(rd)}", cmd, rd, group=base, datasets=[ds]))
    import registry as R
    data = P.dataset_dir("20ng") + "/"
    base = P.results("gen-20ng") + "/"
    for v in GEN_STAGE1:
        for s in SEEDS:
            rd = os.path.join(base, f"gen-{v}-seed{s}-{RUN_TAG}")
            cmd = [py, os.path.join(SRC, "train_generation.py"), "--seed", str(s), *R.train_flags(v),
                   "--data_dir", data, "--results_base", base, "--run_tag", RUN_TAG, "--resume",
                   "--device", device] + (SMOKE_GEN if smoke else [])
            jobs.append(Job("gen", f"20ng/{os.path.basename(rd)}", cmd, rd, group=base, datasets=["20ng"]))
    out = P.results("stage1")
    for ds in CLS_DATASETS:
        needs = [j.run_dir for j in jobs if j.part == "cls" and j.group.endswith(f"lowdata-{ds}/")]
        cmd = [py, os.path.join(SRC, "lowdata_test.py"), "--results_base", P.results(f"lowdata-{ds}") + "/",
               "--data_dir", P.dataset_dir(ds) + "/", "--seeds", *map(str, SEEDS + EXTRA_SEEDS),
               "--per_class_sizes", *map(str, SIZES), "--run_tag", RUN_TAG, "--device", device,
               "--output", os.path.join(out, f"lowdata-test-{ds}.json")]
        jobs.append(Job("score", f"score/lowdata-test-{ds}", cmd, os.path.join(out, f"lowdata-test-{ds}.json"),
                        needs=needs, datasets=[ds]))
    needs = [j.run_dir for j in jobs if j.part == "gen"]
    cmd = [py, os.path.join(SRC, "generation_test.py"), "--results_base", P.results("gen-20ng") + "/",
           "--data_dir", P.dataset_dir("20ng") + "/", "--seeds", *map(str, SEEDS), "--device", device,
           "--output", os.path.join(out, "generation-test-20ng.json")]
    jobs.append(Job("score", "score/generation-test-20ng", cmd, os.path.join(out, "generation-test-20ng.json"),
                    needs=needs, datasets=["20ng"]))
    cmd = [py, os.path.join(HERE, "compare.py"), "--results_dir", P["results_dir"], "--tag", RUN_TAG,
           "--out", os.path.join(out, "REPRO_REPORT.md")]
    jobs.append(Job("compare", "compare/REPRO_REPORT", cmd, None))
    return jobs


STAGES = {1: stage1_jobs}


def _score_status(job):
    """Scoring outputs are files, not run dirs: done if the file is newer than every input run."""
    if job.part not in ("score",):
        return job.status()
    if not os.path.exists(job.run_dir):
        return "todo"
    t = os.path.getmtime(job.run_dir)
    newer = [d for d in job.needs if os.path.exists(os.path.join(d, "summary.json"))
             and os.path.getmtime(os.path.join(d, "summary.json")) > t]
    return "stale" if newer else "done"


def _device_name(device):
    from device import get_device
    from runinfo import gpu_name
    return gpu_name(get_device(device)) or "cpu"


def _group_devices(group):
    names = set()
    for cfg in glob.glob(os.path.join(group, f"*-{RUN_TAG}", "run_config.json")):
        try:
            names.add(json.load(open(cfg)).get("device_name"))
        except (OSError, json.JSONDecodeError):
            pass
    return {n for n in names if n}


def _check_data(P, datasets, prepare):
    for ds in datasets:
        if os.path.exists(os.path.join(P.dataset_dir(ds), "config.json")):
            continue
        cmd = [sys.executable, os.path.join(HERE, "prepare_data.py"), "--dataset", ds,
               "--paths", P["_config_file"]]
        if not prepare:
            sys.exit(f"dataset {ds} not prepared at {P.dataset_dir(ds)}.\n  run: {shlex.join(cmd)}\n"
                     "  (or add --prepare; needs internet, so not on CARC compute nodes)")
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, required=True, choices=sorted(STAGES))
    ap.add_argument("--part", default="all", choices=["all", "cls", "gen", "score", "compare"])
    ap.add_argument("--dataset", nargs="*", default=None, help="restrict cls/score jobs to these datasets")
    ap.add_argument("--shard", default="1/1", help="k/n: run every n-th job starting at k (1-based)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--list", action="store_true", help="show jobs and their status, run nothing")
    ap.add_argument("--dry_run", action="store_true", help="print commands, run nothing")
    ap.add_argument("--prepare", action="store_true", help="prepare missing datasets first")
    ap.add_argument("--allow_mixed_hardware", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny budgets/models (smoke test only)")
    ap.add_argument("--stop_on_error", action="store_true")
    add_paths_arg(ap)
    a = ap.parse_args()

    P = load_paths(a.paths, create=True)
    k, n = (int(x) for x in a.shard.split("/"))
    if not 1 <= k <= n:
        ap.error("--shard must be k/n with 1 <= k <= n")
    jobs = STAGES[a.stage](P, a.device, smoke=a.smoke)
    if a.part != "all":
        jobs = [j for j in jobs if j.part == a.part]
    if a.dataset:
        jobs = [j for j in jobs if not j.datasets or set(j.datasets) & set(a.dataset)]
    train = [j for j in jobs if j.part in ("cls", "gen")]
    mine = set(id(j) for j in train[k - 1::n]) | set(id(j) for j in jobs if j.part not in ("cls", "gen"))
    jobs = [j for j in jobs if id(j) in mine]

    if a.list or a.dry_run:
        counts = {}
        for j in jobs:
            s = _score_status(j)
            counts[s] = counts.get(s, 0) + 1
            print(f"  [{s:7s}] {j.name}" + (f"\n            {shlex.join(j.cmd)}" if a.dry_run else ""))
        print(f"\nstage {a.stage}, part {a.part}, shard {k}/{n}, profile {P.profile}: "
              + ", ".join(f"{v} {s}" for s, v in sorted(counts.items())))
        return

    _check_data(P, sorted({d for j in jobs for d in j.datasets}), a.prepare)
    dev_name = _device_name(a.device)
    logs = os.path.join(P["logs_dir"], f"stage{a.stage}")
    os.makedirs(logs, exist_ok=True)
    failed, t_start = [], time.time()
    for i, j in enumerate(jobs, 1):
        s = _score_status(j)
        if s == "done":
            print(f"[{i}/{len(jobs)}] skip (done)  {j.name}")
            continue
        if j.part in ("score",) and any(not os.path.exists(os.path.join(d, "summary.json")) for d in j.needs):
            left = sum(not os.path.exists(os.path.join(d, "summary.json")) for d in j.needs)
            print(f"[{i}/{len(jobs)}] wait         {j.name}: {left} training runs not finished yet")
            continue
        if j.group and not a.allow_mixed_hardware:
            seen = _group_devices(j.group) - {dev_name}
            if seen:
                msg = (f"{j.name}: this comparison group already has runs on {sorted(seen)}, this machine is "
                       f"{dev_name!r}. Never mix hardware in a paired comparison (PIVOTS.md P7).")
                print("REFUSED " + msg)
                failed.append(j.name)
                if a.stop_on_error:
                    break
                continue
        log = os.path.join(logs, j.name.replace("/", "__") + ".log")
        print(f"[{i}/{len(jobs)}] {'resume' if s == 'partial' else 'run   '}       {j.name}  (log: {log})", flush=True)
        t = time.time()
        with open(log, "a") as f:
            f.write(f"\n#### {time.strftime('%Y-%m-%d %H:%M:%S')} {shlex.join(j.cmd)}\n")
            f.flush()
            r = subprocess.run(j.cmd, cwd=PHASE2, stdout=f, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONUNBUFFERED": "1"})
        ok = r.returncode == 0
        print(f"           {'ok' if ok else 'FAILED (see log)'} in {(time.time() - t) / 60:.1f} min", flush=True)
        if not ok:
            failed.append(j.name)
            if a.stop_on_error:
                break
    print(f"\nfinished in {(time.time() - t_start) / 60:.1f} min; {len(failed)} failed"
          + (": " + ", ".join(failed) if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
