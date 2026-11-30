"""
Prepare a dataset once, verify its split sizes, and write data_manifest.json with hashes.

    python scripts/prepare_data.py --dataset 20ng                 # sklearn bydate (Phase 1 default)
    python scripts/prepare_data.py --dataset 20ng --source mirror # qwone archive, checksum-checked
    python scripts/prepare_data.py --dataset banking77 --source csv
    python scripts/prepare_data.py --dataset banking77 --source hf

The tokenizer, vocabulary, split seed (544) and file format are Phase 1's, unchanged: this
script only calls the Phase 1 prepare() functions with the right raw-data loader.

Sources
  20ng      sklearn  fetch_20newsgroups(bydate, remove headers/footers/quotes)  [setup_phase2.sh]
            mirror   original qwone.com archive, SHA-256 checked against sklearn's  [prep_20ng_mirror.py]
  banking77 hf       PolyAI/banking77 on the HF Hub, label ids in the Hub's order  [setup_phase2.sh]
            csv      PolyAI GitHub CSVs, label ids = sorted(category names)        [prep_banking77_csv.py]
  The two Banking77 sources give DIFFERENT label ids (the Hub order is not sorted), which
  changes the stratified val split and the per-seed subsets. See PROVENANCE.md.

Output: <data_dir>/<dataset>/ (or --out_dir) with Phase 1's pickles + vocab.json + config.json,
plus data_manifest.json: source, versions, raw-file checksums, split sizes, per-file SHA-256
and an order-sensitive content hash per split.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import types
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)

from paths import add_paths_arg, load_paths  # noqa: E402

# Fact sheet (PHASE2_HANDOFF.md §3): train / val / test
EXPECTED = {
    "20ng": (10191, 1123, 7532),
    "banking77": (9038, 965, 3080),
}
EXPECTED_VOCAB = {"20ng": 20000, "banking77": 2260}   # banking77: implied by Phase 1 param counts
SOURCES = {"20ng": ("sklearn", "mirror"), "banking77": ("csv", "hf")}
B77_CSV_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/{}.csv"
B77_HUB_ID = "PolyAI/banking77"
QWONE_URL = "http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── loaders ──────────────────────────────────────────────────────────────────

def prep_20ng(out_dir: str, source: str) -> dict:
    import sklearn
    from sklearn.datasets import _twenty_newsgroups as tn
    import prep_real_data
    info = {"sklearn": sklearn.__version__, "sklearn_archive_sha256": tn.ARCHIVE.checksum}
    if source == "mirror":
        from sklearn.datasets._base import RemoteFileMetadata
        os.makedirs(out_dir, exist_ok=True)
        tgz = os.path.abspath(os.path.join(out_dir, "20news-bydate-mirror.tar.gz"))
        if not os.path.exists(tgz):
            urllib.request.urlretrieve(QWONE_URL, tgz)
        sha = sha256_file(tgz)
        if sha != tn.ARCHIVE.checksum:
            sys.exit(f"ABORT: qwone archive SHA-256 {sha} != sklearn's {tn.ARCHIVE.checksum}")
        tn.ARCHIVE = RemoteFileMetadata(filename=tn.ARCHIVE.filename, url="file://" + tgz, checksum=None)
        info.update(raw_url=QWONE_URL, raw_sha256=sha)
    prep_real_data.prepare(out_dir)
    return info


def _b77_csv():
    raw, out = {}, {}
    for split in ("train", "test"):
        b = urllib.request.urlopen(B77_CSV_URL.format(split), timeout=60).read()
        raw[split] = sha256_bytes(b)
        rows = list(csv.DictReader(io.StringIO(b.decode("utf-8"))))
        out[split] = ([r["text"] for r in rows], [r["category"] for r in rows])
    names = sorted(set(out["train"][1]))
    idx = {n: i for i, n in enumerate(names)}
    tr, te = out["train"], out["test"]
    data = (tr[0], [idx[c] for c in tr[1]], te[0], [idx[c] for c in te[1]])
    return data, names, {"raw_url": B77_CSV_URL, "raw_sha256": raw}


def _b77_hub():
    import datasets
    from datasets import load_dataset
    ds = load_dataset(B77_HUB_ID)
    names = ds["train"].features["label"].names
    data = ([e["text"] for e in ds["train"]], [e["label"] for e in ds["train"]],
            [e["text"] for e in ds["test"]], [e["label"] for e in ds["test"]])
    rev = None
    try:
        from huggingface_hub import HfApi
        rev = HfApi().dataset_info(B77_HUB_ID).sha
    except Exception as e:  # offline or API change: record why
        rev = f"unavailable ({type(e).__name__})"
    return data, names, {"hub_id": B77_HUB_ID, "hub_revision": rev, "datasets": datasets.__version__}


def prep_banking77(out_dir: str, source: str) -> dict:
    import datasets
    import data_pipeline_banking77 as b77
    data, names, info = _b77_csv() if source == "csv" else _b77_hub()
    n_tr, n_te = len(data[0]), len(data[2])
    if len(names) != 77 or n_tr != 10003 or n_te != 3080:
        sys.exit(f"ABORT: unexpected Banking77 download ({len(names)} classes, {n_tr}/{n_te})")
    # Phase 1's prepare() calls _load_banking77() and load_dataset("banking77") for the names.
    b77._load_banking77 = lambda: data
    fake = {"train": types.SimpleNamespace(features={"label": types.SimpleNamespace(names=names)})}
    orig = datasets.load_dataset
    datasets.load_dataset = lambda *a, **k: fake
    try:
        b77.prepare(out_dir)
    finally:
        datasets.load_dataset = orig
    info["label_order"] = "sorted(category names)" if source == "csv" else "HF Hub feature order"
    return info


# ── manifest ─────────────────────────────────────────────────────────────────

def content_hash(texts, labels) -> str:
    h = hashlib.sha256()
    for t, l in zip(texts, labels):
        h.update(json.dumps([t, int(l)], ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def write_manifest(out_dir: str, dataset: str, source: str, info: dict) -> dict:
    from data_pipeline import load_split, load_config, load_vocab
    cfg, vocab = load_config(out_dir), load_vocab(out_dir)
    splits = {}
    for s in ("train", "val", "test"):
        t, l, ids = load_split(out_dir, s)
        splits[s] = {"n": len(t), "content_sha256": content_hash(t, l),
                     "ids_sha256": sha256_bytes(json.dumps(list(map(int, ids))).encode())}
    files = {f: sha256_file(os.path.join(out_dir, f)) for f in sorted(os.listdir(out_dir))
             if f.endswith((".pkl", ".json")) and f != "data_manifest.json"}
    man = {
        "dataset": dataset, "source": source, "source_info": info,
        "split_seed": cfg.get("split_seed"), "num_classes": cfg["num_classes"],
        "classes_sha256": sha256_bytes(json.dumps(cfg["classes"]).encode()),
        "vocab_size": len(vocab), "vocab_sha256": files.get("vocab.json"),
        "splits": splits, "files_sha256": files,
    }
    with open(os.path.join(out_dir, "data_manifest.json"), "w") as f:
        json.dump(man, f, indent=2)
    return man


def verify(man: dict, dataset: str) -> list:
    problems = []
    got = tuple(man["splits"][s]["n"] for s in ("train", "val", "test"))
    if dataset in EXPECTED and got != EXPECTED[dataset]:
        problems.append(f"split sizes {got} != fact sheet {EXPECTED[dataset]}")
    if dataset in EXPECTED_VOCAB and man["vocab_size"] != EXPECTED_VOCAB[dataset]:
        problems.append(f"vocab size {man['vocab_size']} != {EXPECTED_VOCAB[dataset]} implied by Phase 1")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(SOURCES), required=True)
    ap.add_argument("--source", default=None, help="see module docstring; default = first listed")
    ap.add_argument("--out_dir", default=None, help="default <data_dir>/<dataset>")
    ap.add_argument("--force", action="store_true", help="re-prepare even if config.json exists")
    add_paths_arg(ap)
    a = ap.parse_args()
    source = a.source or SOURCES[a.dataset][0]
    if source not in SOURCES[a.dataset]:
        ap.error(f"--source for {a.dataset} must be one of {SOURCES[a.dataset]}")
    P = load_paths(a.paths)
    os.environ.setdefault("HF_HOME", P["hf_cache"])
    out = a.out_dir or P.dataset_dir(a.dataset)
    if os.path.exists(os.path.join(out, "config.json")) and not a.force:
        print(f"{out} already prepared (use --force to redo); refreshing manifest only")
        old = os.path.join(out, "data_manifest.json")
        info = json.load(open(old))["source_info"] if os.path.exists(old) else {"note": "prepared earlier"}
    else:
        info = prep_20ng(out, source) if a.dataset == "20ng" else prep_banking77(out, source)
    man = write_manifest(out, a.dataset, source, info)
    sizes = {s: man["splits"][s]["n"] for s in ("train", "val", "test")}
    print(f"{a.dataset} [{source}] -> {out}: {sizes}, vocab {man['vocab_size']}, "
          f"classes {man['num_classes']}")
    for s in ("train", "val", "test"):
        print(f"  {s:5s} content sha256 {man['splits'][s]['content_sha256'][:16]}…")
    problems = verify(man, a.dataset)
    for p in problems:
        print("  MISMATCH:", p)
    if problems:
        sys.exit(1)
    print("  split sizes and vocab size match Phase 1")


if __name__ == "__main__":
    main()
