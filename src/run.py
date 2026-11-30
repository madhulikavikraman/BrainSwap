"""Entry point: run one configuration line and write summary.json and metrics.jsonl."""

import argparse
import json
import os
import time

import torch

import constants
import evaluate
import lm
import provenance
import records
import stream as stream_lib


def _load_config(path: str, task_id: int) -> dict:
    with open(path) as f:
        lines = [json.loads(line) for line in f if line.strip()]
    return lines[task_id]


def _device() -> tuple[str, str]:
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0)
    return "cpu", "cpu"


def run(config: dict, out_root: str, freeze_path: str | None) -> str:
    manifest, manifest_sha = stream_lib.load_manifest(os.path.join(provenance.REPO, config["manifest"]))
    source_sha = provenance.source_hash()
    config_sha = provenance.sha256_json(config)
    provenance.check_split_access(manifest["split"], manifest_sha, config_sha, freeze_path, source_sha)
    device, device_name = _device()
    model = config.get("model", constants.DEFAULT_MODEL)
    meta = provenance.record(device_name, model)
    if meta["dirty_sources"] and not config["smoke"]:
        raise RuntimeError(f"modified sources in a scored run: {meta['dirty_sources']}")
    out_dir = os.path.join(out_root, config["batch"], config["run_id"])
    os.makedirs(out_dir, exist_ok=True)
    start = time.perf_counter()
    backbone = lm.Backbone(model, device=device)
    rows, result = _execute(config, manifest, backbone)
    summary = {
        "status": "completed", "config": config, "config_sha256": config_sha,
        "manifest_sha256": manifest_sha, "split": manifest["split"], "provenance": meta,
        "elapsed_seconds": time.perf_counter() - start,
        "peak_device_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    } | result
    with open(os.path.join(out_dir, "metrics.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return out_dir


def _execute(config: dict, manifest: dict, backbone) -> tuple[list[dict], dict]:
    if config["kind"] == "retrieval":
        return [], {"retrieval": evaluate.retrieval_diagnostic(manifest, backbone, config["seed"],
                                                               config["n_stores"])}
    stream_config = stream_lib.default_config(config["n_observations"], config["min_corrected_queries"])
    regime = records.Regime(*config["regime"])
    generated = stream_lib.generate_stream(manifest, config["stream_index"], regime, stream_config)
    capped, truncated = evaluate.cap_stream(generated, backbone)
    rows, policies = evaluate.evaluate_stream(capped, backbone, config["prompt_format"], config["seed"],
                                              config["include_full"])
    return rows, {"stream_id": capped.stream_id, "stream_stats": capped.stats,
                  "token_truncated_observations": truncated, "policies": policies}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", required=True, help="configs.jsonl written by make_batch.py")
    parser.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--out", default=os.path.join(provenance.REPO, "results"))
    parser.add_argument("--freeze", help="frozen test manifest; required for test splits")
    args = parser.parse_args()
    print(run(_load_config(args.configs, args.task_id), args.out, args.freeze))


if __name__ == "__main__":
    main()
