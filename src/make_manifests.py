"""Entry point: download the pinned text source and write split manifests with SHA256SUMS."""

import argparse
import hashlib
import json
import os

import huggingface_hub
import pyarrow.parquet

import constants
import provenance
import stream


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.path.join(provenance.REPO, "manifests"))
    args = parser.parse_args()
    path = huggingface_hub.hf_hub_download(constants.TEXT_DATASET, constants.TEXT_DATASET_FILE,
                                           repo_type="dataset", revision=constants.TEXT_DATASET_REVISION)
    lines = pyarrow.parquet.read_table(path, columns=["text"]).column("text").to_pylist()
    passages = stream.prepare_passages(lines)
    source = {"dataset": constants.TEXT_DATASET, "file": constants.TEXT_DATASET_FILE,
              "revision": constants.TEXT_DATASET_REVISION}
    os.makedirs(args.out, exist_ok=True)
    sums = []
    for split in constants.SPLITS:
        manifest = stream.build_manifest(split, stream.all_names(), passages, source)
        raw = json.dumps(manifest, indent=1, sort_keys=True).encode() + b"\n"
        with open(os.path.join(args.out, f"{split}.json"), "wb") as f:
            f.write(raw)
        sums.append(f"{hashlib.sha256(raw).hexdigest()}  {split}.json\n")
        print(split, len(manifest["names"]), "names", len(manifest["passages"]), "passages")
    with open(os.path.join(args.out, "SHA256SUMS"), "w") as f:
        f.writelines(sums)


if __name__ == "__main__":
    main()
