"""
One launcher for every platform (laptop, Colab). It loops over a stage's experiments,
skips finished work (summary.json or an up-to-date result file), resumes partial ones (ckpt.pt present), and refuses
to mix hardware inside one comparison group.

    python src/run_all.py --stage 1 --list                  # what will run, and what is done
    python src/run_all.py --stage 1 --part cls --device cpu # all classification training
    python src/run_all.py --stage 1 --part gen --device cuda
    python src/run_all.py --stage 1 --part score            # test scoring (after training)
    python src/run_all.py --stage 1 --part compare          # reproduction report vs Phase 1
    python src/run_all.py --stage 1 --part cls --shard 2/8  # this machine's share (k of n)
    python src/run_all.py --stage 5 --task H1 H2 S2         # only these Stage 5 tasks
    python src/run_all.py --stage 1 --pivots                # reruns from decide_pivot.py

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
ROOT = os.path.dirname(HERE)

import stage_jobs  # noqa: E402
from paths import add_paths_arg, load_paths  # noqa: E402

PARTS = ["all", "check", "cls", "gen", "recall", "control", "score", "diagnostic", "bench",
         "compare", "report"]


def _device_name(device):
    from device import get_device
    from runinfo import gpu_name
    return gpu_name(get_device(device)) or "cpu"


def _group_devices(group):
    names = set()
    for cfg in glob.glob(os.path.join(group, f"*-{stage_jobs.RUN_TAG}*", "run_config.json")):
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
                     "  (or add --prepare; needs internet)")
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, required=True, choices=sorted(stage_jobs.STAGES))
    ap.add_argument("--part", default="all", choices=PARTS)
    ap.add_argument("--task", nargs="+", default=None,
                    choices=stage_jobs.REQUIRED_TASKS + stage_jobs.EXTRA_TASKS,
                    help="Stage 5 only: restrict to these tasks")
    ap.add_argument("--pivots", action="store_true",
                    help="run this stage's reruns from decide_pivot.py instead")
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
    if a.task and a.stage != 5:
        ap.error("--task only applies to --stage 5")
    jobs = stage_jobs.jobs_for(a.stage, P, a.device, smoke=a.smoke)
    if a.pivots:
        decisions = os.path.join(stage_jobs.pivots_dir(P, a.stage), "pivots.json")
        if not os.path.exists(decisions):
            flag = " --exploratory" if a.stage == stage_jobs.EXPLORATORY_STAGE else ""
            ap.error(f"no {decisions} yet: run python src/decide_pivot.py{flag} first")
        with open(decisions) as f:
            jobs = stage_jobs.pivot_jobs(jobs, json.load(f)["reruns"])
    if a.task:
        jobs = [j for j in jobs if j.task in a.task]
    if a.part != "all":
        jobs = [j for j in jobs if j.part == a.part]
    if a.dataset:
        jobs = [j for j in jobs if not j.datasets or set(j.datasets) & set(a.dataset)]
    train = [j for j in jobs if j.part in stage_jobs.TRAIN_PARTS]
    mine = set(id(j) for j in train[k - 1::n]) | set(
        id(j) for j in jobs if j.part not in stage_jobs.TRAIN_PARTS)
    jobs = [j for j in jobs if id(j) in mine]

    if a.list or a.dry_run:
        counts = {}
        for j in jobs:
            s = j.status()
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
        s = j.status()
        if s == "done":
            print(f"[{i}/{len(jobs)}] skip (done)  {j.name}")
            continue
        left = sum(not stage_jobs.is_finished(d) for d in j.needs)
        if left:
            print(f"[{i}/{len(jobs)}] wait         {j.name}: {left} inputs not finished yet")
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
            r = subprocess.run(j.cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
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
