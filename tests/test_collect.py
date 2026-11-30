"""Ledger contracts: scheduler state and summaries decide status; retries stay separate attempts."""

import json

import collect
import provenance


def test_failed_attempt_and_retry_are_both_recorded(tmp_path):
    config = {"batch": "batch_x", "run_id": "r0", "smoke": False}
    (tmp_path / "configs.jsonl").write_text(json.dumps(config) + "\n")
    (tmp_path / "job_ids.txt").write_text("100\n200\n")
    (tmp_path / "sacct.txt").write_text("100_0|FAILED|00:01:00|1:0\n100_0.batch|FAILED|00:01:00|1:0\n"
                                        "200_0|COMPLETED|00:02:00|0:0\n")
    (tmp_path / "r0").mkdir()
    (tmp_path / "r0" / "summary.json").write_text(json.dumps({
        "status": "completed", "config_sha256": provenance.sha256_json(config),
        "provenance": {"slurm_array_job_id": "200"}, "elapsed_seconds": 5.0}))
    lines = collect._batch_lines(str(tmp_path))
    assert [(l["slurm_job_id"], l["status"]) for l in lines] == [("100", "failed"), ("200", "completed")]
