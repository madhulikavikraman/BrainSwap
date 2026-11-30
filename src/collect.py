"""Entry point: rebuild results/ledger.jsonl from configs, scheduler states and run summaries."""

import glob
import json
import os

import provenance

_RESULTS = os.path.join(provenance.REPO, "results")


def _sacct(path: str) -> dict[tuple[str, int], dict]:
    """Map (array job id, task id) to the scheduler state of its main step."""
    states = {}
    if not os.path.exists(path):
        return states
    with open(path) as f:
        for line in f:
            job_id, state, elapsed, exit_code = line.strip().split("|")
            if "_" not in job_id or "." in job_id:
                continue
            array_id, task = job_id.split("_")
            if task.isdigit():
                states[(array_id, int(task))] = {"state": state, "elapsed": elapsed, "exit_code": exit_code}
    return states


def _status(config: dict, sched: dict | None, summary: dict | None) -> str:
    if sched is None:
        return "unknown"
    if sched["state"] != "COMPLETED":
        return sched["state"].lower()
    if summary is None or summary.get("status") != "completed":
        return "missing_summary"
    if summary["config_sha256"] != provenance.sha256_json(config):
        return "config_mismatch"
    return "completed"


def _batch_lines(batch_dir: str) -> list[dict]:
    with open(os.path.join(batch_dir, "configs.jsonl")) as f:
        configs = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(batch_dir, "job_ids.txt")) as f:
        job_ids = [line.strip() for line in f if line.strip()]
    states = _sacct(os.path.join(batch_dir, "sacct.txt"))
    lines = []
    for attempt, job_id in enumerate(job_ids):
        for task, config in enumerate(configs):
            summary_path = os.path.join(batch_dir, config["run_id"], "summary.json")
            summary = None
            if os.path.exists(summary_path):
                with open(summary_path) as f:
                    summary = json.load(f)
            if summary and summary["provenance"]["slurm_array_job_id"] != job_id:
                summary = None
            sched = states.get((job_id, task))
            lines.append({
                "batch": config["batch"], "run_id": config["run_id"], "attempt": attempt,
                "slurm_job_id": job_id, "task_id": task, "status": _status(config, sched, summary),
                "scheduler": sched, "config": config,
                "provenance": summary["provenance"] if summary else None,
                "elapsed_seconds": summary["elapsed_seconds"] if summary else None,
            })
    return lines


def main() -> None:
    lines = []
    for batch_dir in sorted(glob.glob(os.path.join(_RESULTS, "batch_*"))):
        if not batch_dir.endswith("_smoke") and os.path.exists(os.path.join(batch_dir, "job_ids.txt")):
            lines.extend(_batch_lines(batch_dir))
    with open(os.path.join(_RESULTS, "ledger.jsonl"), "w") as f:
        f.writelines(json.dumps(line, sort_keys=True) + "\n" for line in lines)
    counts = {}
    for line in lines:
        counts[line["status"]] = counts.get(line["status"], 0) + 1
    print(f"{len(lines)} attempts: {counts}")


if __name__ == "__main__":
    main()
