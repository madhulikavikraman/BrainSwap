"""
All filesystem locations come from configs/paths_{profile}.yaml. Nothing is hard-coded.

    from paths import load_paths, add_paths_arg
    add_paths_arg(parser)                 # --paths {auto,local,colab} or a yaml path
    P = load_paths(args.paths)            # P["data_dir"], P["results_dir"], ...
    P.dataset_dir("banking77")            # <data_dir>/banking77/

Profile resolution (auto): $BRAINSWAP_PATHS if set; Colab if running in Colab;
else local.

Values may use ${ENV_VAR} and ~. Relative paths are relative to the repository root.
A value still containing "TODO" raises, so an unedited config fails loudly.
"""
import os
import re
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT_DIR, "configs")
PROFILES = ("local", "colab")
REQUIRED_KEYS = ("data_dir", "results_dir", "final_results_dir", "logs_dir", "hf_cache")
_ENV_RE = re.compile(r"\$\{([^}:]+)(?::-([^}]*))?\}")


class Paths(dict):
    @property
    def profile(self):
        return self["_profile"]

    def dataset_dir(self, name: str) -> str:
        return os.path.join(self["data_dir"], name)

    def results(self, *parts) -> str:
        return os.path.join(self["results_dir"], *parts)

    def final_results(self, *parts) -> str:
        return os.path.join(self["final_results_dir"], *parts)


def detect_profile() -> str:
    env = os.environ.get("BRAINSWAP_PATHS")
    if env:
        return env
    if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    return "local"


def _expand(value: str) -> str:
    def sub(m):
        name, default = m.group(1), m.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise KeyError(f"paths config uses ${{{name}}} but it is not set (export it)")
    value = _ENV_RE.sub(sub, str(value))
    value = os.path.expanduser(value)
    if not os.path.isabs(value):
        value = os.path.normpath(os.path.join(ROOT_DIR, value))
    return value


def _read_yaml(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_paths(profile_or_file: str = "auto", create: bool = False) -> Paths:
    prof = profile_or_file or "auto"
    if prof == "auto":
        prof = detect_profile()
    if prof in PROFILES:
        cfg_path = os.path.join(CONFIG_DIR, f"paths_{prof}.yaml")
    else:
        cfg_path = prof
        prof = os.path.splitext(os.path.basename(cfg_path))[0]
    raw = _read_yaml(cfg_path)
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise KeyError(f"{cfg_path} is missing keys {missing}")
    out = Paths(_profile=prof, _config_file=cfg_path)
    for k, v in raw.items():
        if isinstance(v, str):
            if "TODO" in v:
                raise ValueError(f"{cfg_path}: '{k}' still contains TODO ({v}); edit it first")
            out[k] = _expand(v)
        else:
            out[k] = v
    if create:
        for k in REQUIRED_KEYS:
            os.makedirs(out[k], exist_ok=True)
    return out


def add_paths_arg(parser, default: str = "auto"):
    parser.add_argument("--paths", default=default,
                        help="paths profile (local/colab/auto) or a yaml file")
    return parser


if __name__ == "__main__":
    import json
    p = load_paths(sys.argv[1] if len(sys.argv) > 1 else "auto")
    print(json.dumps(p, indent=2))
