"""Path profiles: every profile loads, nothing is hard-coded, TODO values fail loudly."""
import os

import pytest

import paths as P


def test_local_profile_resolves_inside_repo():
    p = P.load_paths("local")
    for k in P.REQUIRED_KEYS:
        assert os.path.isabs(p[k]) and p[k].startswith(P.ROOT_DIR)
    assert p.dataset_dir("banking77").endswith(os.path.join("data", "banking77"))


def test_colab_profile_uses_drive(monkeypatch):
    monkeypatch.delenv("BRAINSWAP_DRIVE", raising=False)
    p = P.load_paths("colab")
    assert p["results_dir"].startswith("/content/drive/MyDrive/brainswap")
    monkeypatch.setenv("BRAINSWAP_DRIVE", "/content/drive/MyDrive/other")
    assert P.load_paths("colab")["results_dir"] == "/content/drive/MyDrive/other/results"


def test_unset_variable_is_rejected(tmp_path, monkeypatch):
    cfg = tmp_path / "p.yaml"
    cfg.write_text("data_dir: ${BS_ROOT}/data\nresults_dir: r\nfinal_results_dir: f\n"
                   "logs_dir: l\nhf_cache: h\n")
    monkeypatch.delenv("BS_ROOT", raising=False)
    with pytest.raises(KeyError):
        P.load_paths(str(cfg))
    monkeypatch.setenv("BS_ROOT", "/x/y")
    assert P.load_paths(str(cfg))["data_dir"] == "/x/y/data"


def test_todo_value_is_rejected(tmp_path):
    cfg = tmp_path / "p.yaml"
    cfg.write_text("data_dir: TODO\nresults_dir: r\nfinal_results_dir: f\nlogs_dir: l\nhf_cache: h\n")
    with pytest.raises(ValueError):
        P.load_paths(str(cfg))


def test_env_override_selects_profile(monkeypatch):
    monkeypatch.setenv("BRAINSWAP_PATHS", "local")
    assert P.detect_profile() == "local"
