"""Entry point: write a named development batch's configs.jsonl; refuses test manifests."""

import argparse
import json
import os

import constants
import provenance
import stream

_DEV_MANIFEST = "manifests/dev.json"


_MODEL = "pythia-410m"
_PROMPT_FORMAT = "context_demos_framed"


def _stream_config(batch, index, regime, n_obs, min_corrected, include_full, smoke):
    name = f"s{index:02d}-{regime.name}-n{n_obs}"
    return {"batch": batch, "run_id": name, "kind": "stream", "manifest": _DEV_MANIFEST, "model": _MODEL,
            "stream_index": index, "regime": [regime.correction_rate, regime.noise_share],
            "n_observations": n_obs, "min_corrected_queries": min_corrected,
            "prompt_format": _PROMPT_FORMAT, "include_full": include_full, "seed": index, "smoke": smoke}


def p1_pilot(batch: str, smoke: bool) -> list[dict]:
    """Dev capability gate and timing pilot: two full streams per cell, eight short full-context streams."""
    configs = []
    for index in range(2):
        for regime in stream.regimes():
            configs.append(_stream_config(batch, index, regime, constants.N_OBSERVATIONS,
                                          constants.MIN_CORRECTED_QUERIES, False, smoke))
    for index in range(8):
        for regime in stream.regimes()[::2]:
            configs.append(_stream_config(batch, index, regime, constants.SHORT_N_OBSERVATIONS, 0, True, smoke))
    configs.append({"batch": batch, "run_id": "retrieval", "kind": "retrieval", "manifest": _DEV_MANIFEST,
                    "model": _MODEL, "seed": 0, "n_stores": 8, "smoke": smoke})
    return configs


_BATCHES = {"p1_1": p1_pilot}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=sorted(_BATCHES))
    parser.add_argument("--smoke", action="store_true", help="label runs as smoke; never efficacy data")
    args = parser.parse_args()
    batch = f"batch_{args.batch}" + ("_smoke" if args.smoke else "")
    configs = _BATCHES[args.batch](batch, args.smoke)
    for config in configs:
        manifest, _ = stream.load_manifest(os.path.join(provenance.REPO, config["manifest"]))
        if manifest["split"] not in constants.DEVELOPMENT_SPLITS:
            raise PermissionError("development batches accept only Dev/Val manifests")
    out = os.path.join(provenance.REPO, "results", batch)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "configs.jsonl"), "w") as f:
        f.writelines(json.dumps(c, sort_keys=True) + "\n" for c in configs)
    print(os.path.join(out, "configs.jsonl"), len(configs))


if __name__ == "__main__":
    main()
