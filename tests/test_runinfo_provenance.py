"""Run metadata fields, provenance of copied code, and NAMES.md in sync with the registry."""
import subprocess
import sys

import provenance
import runinfo
from conftest import ROOT


def test_run_info_has_required_fields():
    info = runinfo.collect_run_info("cpu")
    for k in ("device", "gpu_name", "hostname", "git_hash", "git_dirty", "torch", "utc_time"):
        assert k in info
    assert info["device"] == "cpu" and info["hostname"]
    assert info["git_hash"] is None or len(info["git_hash"]) == 40


def test_readonly_phase1_unchanged_and_copies_traceable():
    assert provenance.check(verbose=False) == []


def test_names_md_in_sync():
    out = subprocess.run([sys.executable, f"{ROOT}/scripts/gen_names.py", "--check"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_pivots_yaml_block_parses():
    import re
    import yaml
    text = open(f"{ROOT}/docs/PIVOTS.md").read()
    block = re.search(r"```yaml\n(.*?)```", text, re.S).group(1)
    piv = yaml.safe_load(block)["pivots"]
    assert set(piv) == {"P1_unstable_pooling", "P2_spiking_fails", "P3_budget_cap",
                        "P4_open_memory_not_better_than_lookup", "P5_compute_short",
                        "P6_all_negative", "P7_mixed_hardware"}


def test_dirty_flag_ignores_results_but_not_code(tmp_path):
    import subprocess
    from runinfo import CODE_PATHS, git_info

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init")
    for name in CODE_PATHS:
        path = tmp_path / name
        if path.suffix:
            path.write_text("x")
        else:
            path.mkdir()
            (path / "a.py").write_text("x")
    git("add", ".")
    git("commit", "-m", "x")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "summary.json").write_text("{}")
    assert git_info(str(tmp_path))["git_dirty"] is False
    (tmp_path / "src" / "new.py").write_text("x")
    assert git_info(str(tmp_path))["git_dirty"] is True
