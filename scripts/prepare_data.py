"""
Prepare a dataset once, verify its split sizes, and write data_manifest.json with hashes.

    python scripts/prepare_data.py --dataset 20ng                 # sklearn bydate (Phase 1 default)
    python scripts/prepare_data.py --dataset 20ng --source mirror # qwone archive, checksum-checked
    python scripts/prepare_data.py --dataset banking77 --source csv
    python scripts/prepare_data.py --dataset banking77 --source hf

The split seed (544), split rule and file format are Phase 1's. 20ng and banking77 also use
Phase 1's own prepare() functions, unchanged, with the right raw-data loader.

Sources
  20ng      sklearn  fetch_20newsgroups(bydate, remove headers/footers/quotes)
            mirror   original qwone.com archive, SHA-256 checked against sklearn's
  banking77 hf       PolyAI/banking77 on the HF Hub, label ids in the Hub's order
            csv      PolyAI GitHub CSVs, label ids = sorted(category names)
  The two Banking77 sources give DIFFERENT label ids (the Hub order is not sorted), which
  changes the stratified val split and the per-seed subsets. See PROVENANCE.md.
  agnews          csv      work-log data: title + " " + description, tokenizer that keeps digits
  clinc150        json     official splits, out-of-scope examples removed
  sst2            glue     the official validation set is our test set (its test labels are hidden)
  imdb            stanford official test set; unlabeled reviews ignored
  imdb-bytes      imdb     the same IMDB splits read as bytes (the Long Range Arena text task)
  banking77-seen  banking77  the 50 seen intents for H2, relabeled 0-49, same vocabulary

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
import pickle
import random
import subprocess
import sys
import tarfile
import types
import urllib.request
import zipfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)

from paths import add_paths_arg, load_paths  # noqa: E402

# Split sizes (PLAN.md): train / val / test
EXPECTED = {
    "20ng": (10191, 1123, 7532),
    "banking77": (9038, 965, 3080),
    "agnews": (108000, 12000, 7600),
    "clinc150": (15000, 3000, 4500),
    "sst2": (60615, 6734, 872),
    "imdb": (22500, 2500, 25000),
    "imdb-bytes": (22500, 2500, 25000),
    "banking77-seen": (6025, 646, 2000),
}
EXPECTED_VOCAB = {"20ng": 20000, "banking77": 2260,   # banking77: implied by Phase 1 param counts
                  "agnews": 20000, "clinc150": 4865, "sst2": 13636, "imdb": 20000,
                  "imdb-bytes": 258, "banking77-seen": 2260}
NUM_CLASSES = {"20ng": 20, "banking77": 77, "agnews": 4, "clinc150": 150, "sst2": 2, "imdb": 2,
               "imdb-bytes": 2, "banking77-seen": 50}
SOURCES = {"20ng": ("sklearn", "mirror"), "banking77": ("csv", "hf"), "agnews": ("csv",),
           "clinc150": ("json",), "sst2": ("glue",), "imdb": ("stanford",),
           "imdb-bytes": ("imdb",), "banking77-seen": ("banking77",)}
PARENTS = {"imdb-bytes": "imdb", "banking77-seen": "banking77"}   # built from another dataset
AGNEWS_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/{}.csv"
CLINC_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
SST2_URL = "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip"
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
RAW_SHA256 = {
    AGNEWS_URL.format("train"): "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e",
    AGNEWS_URL.format("test"): "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699",
    CLINC_URL: "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    SST2_URL: "d67e16fb55739c1b32cdce9877596db1c127dc322d93c082281f64057c16deaa",
    IMDB_URL: "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe",
}
SPLITS = ("train", "val", "test")
SPLIT_SEED = 544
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


# ── datasets added in Phase 2 ────────────────────────────────────────────────

def _download(url: str) -> bytes:
    raw = urllib.request.urlopen(url, timeout=300).read()
    if sha256_bytes(raw) != RAW_SHA256[url]:
        sys.exit(f"ABORT: {url} has SHA-256 {sha256_bytes(raw)}, expected {RAW_SHA256[url]}")
    return raw


def split_train(texts, labels):
    """Phase 1's stratified 90/10 rule; returns {"train"/"val": (texts, labels, ids)}."""
    rng = random.Random(SPLIT_SEED)
    by_class = {}
    for i, label in enumerate(labels):
        by_class.setdefault(label, []).append(i)
    ids = {"train": [], "val": []}
    for label in sorted(by_class):
        rows = by_class[label]
        rng.shuffle(rows)
        n_val = max(1, int(len(rows) * 0.10))
        ids["val"] += rows[:n_val]
        ids["train"] += rows[n_val:]
    return {s: ([texts[i] for i in sorted(rows)], [labels[i] for i in sorted(rows)], sorted(rows))
            for s, rows in ids.items()}


def write_dataset(out_dir, name, splits, classes, vocab, tokenizer="words", **extra):
    """Write {split: (texts, labels, ids)} in Phase 1's format."""
    import ckpt
    import data_pipeline
    os.makedirs(out_dir, exist_ok=True)
    for split in SPLITS:
        for part, values in zip(("texts", "labels", "ids"), splits[split]):
            with open(os.path.join(out_dir, f"{split}_{part}.pkl"), "wb") as f:
                pickle.dump(list(values), f)
    with open(os.path.join(out_dir, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    config = {"dataset": name, "split_seed": SPLIT_SEED, "vocab_size": len(vocab),
              "max_len": data_pipeline.MAX_LEN, "num_classes": len(classes),
              "classes": list(classes), "tokenizer": tokenizer,
              **{f"n_{s}": len(splits[s][0]) for s in SPLITS}, **extra}
    with ckpt.atomic_open(os.path.join(out_dir, "config.json")) as f:   # marks the data as ready
        json.dump(config, f, indent=2)


def _with_ids(texts, labels):
    return texts, labels, list(range(len(texts)))


def agnews_vocab(texts):
    """Work-log vocabulary: most frequent words, ties broken alphabetically."""
    import data_pipeline
    import text_data
    counts = Counter()
    for text in texts:
        counts.update(text_data.tokenize_with_digits(text))
    words = sorted(counts, key=lambda w: (-counts[w], w))[:data_pipeline.VOCAB_SIZE - 2]
    return {w: i for i, w in enumerate(["<pad>", "<unk>", *words])}


def prep_agnews(out_dir: str, source: str) -> dict:
    data, raw_sha = {}, {}
    for split in ("train", "test"):
        raw = _download(AGNEWS_URL.format(split))
        raw_sha[split] = sha256_bytes(raw)
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8"), newline="")))
        data[split] = [f"{r[1]} {r[2]}" for r in rows], [int(r[0]) - 1 for r in rows]
    splits = {**split_train(*data["train"]), "test": _with_ids(*data["test"])}
    write_dataset(out_dir, "agnews", splits, ("World", "Sports", "Business", "Sci/Tech"),
                  agnews_vocab(splits["train"][0]), tokenizer="words_digits")
    return {"raw_url": AGNEWS_URL, "raw_sha256": raw_sha}


def prep_clinc150(out_dir: str, source: str) -> dict:
    import data_pipeline
    raw = _download(CLINC_URL)
    data = json.loads(raw)
    classes = sorted({intent for _, intent in data["train"]})
    index = {name: i for i, name in enumerate(classes)}
    splits = {s: _with_ids([t for t, _ in data[s]], [index[c] for _, c in data[s]])
              for s in SPLITS}
    write_dataset(out_dir, "clinc150", splits, classes,
                  data_pipeline.build_vocab(splits["train"][0]))
    return {"raw_url": CLINC_URL, "raw_sha256": sha256_bytes(raw)}


def prep_sst2(out_dir: str, source: str) -> dict:
    import data_pipeline
    raw = _download(SST2_URL)
    data = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for split in ("train", "dev"):
            text = z.read(f"SST-2/{split}.tsv").decode("utf-8")
            rows = list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))
            data[split] = [r["sentence"] for r in rows], [int(r["label"]) for r in rows]
    splits = {**split_train(*data["train"]), "test": _with_ids(*data["dev"])}
    write_dataset(out_dir, "sst2", splits, ("negative", "positive"),
                  data_pipeline.build_vocab(splits["train"][0]), test_source="official validation set")
    return {"raw_url": SST2_URL, "raw_sha256": sha256_bytes(raw)}


def prep_imdb(out_dir: str, source: str) -> dict:
    import data_pipeline
    raw = _download(IMDB_URL)
    files = {"train": {}, "test": {}}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if len(parts) == 4 and parts[1] in files and parts[2] in ("neg", "pos") and member.isfile():
                files[parts[1]][parts[2], parts[3]] = tar.extractfile(member).read().decode("utf-8")
    data = {s: ([files[s][k] for k in sorted(files[s])],
                [int(k[0] == "pos") for k in sorted(files[s])]) for s in files}
    splits = {**split_train(*data["train"]), "test": _with_ids(*data["test"])}
    write_dataset(out_dir, "imdb", splits, ("negative", "positive"),
                  data_pipeline.build_vocab(splits["train"][0]))
    return {"raw_url": IMDB_URL, "raw_sha256": sha256_bytes(raw)}


def _parent_manifest_sha(parent_dir: str):
    path = os.path.join(parent_dir, "data_manifest.json")
    return sha256_file(path) if os.path.exists(path) else None


def derive_imdb_bytes(parent_dir: str, out_dir: str) -> dict:
    import data_pipeline
    import text_data
    splits = {s: data_pipeline.load_split(parent_dir, s) for s in SPLITS}
    names = ["<pad>", "<unk>"] + [f"byte{b}" for b in range(256)]
    assert len(names) == text_data.BYTE_VOCAB_SIZE
    write_dataset(out_dir, "imdb-bytes", splits, data_pipeline.load_config(parent_dir)["classes"],
                  {n: i for i, n in enumerate(names)}, tokenizer="bytes")
    return {"derived_from": "imdb", "parent_manifest_sha256": _parent_manifest_sha(parent_dir),
            "task": "Long Range Arena text classification (Tay et al., 2021): IMDB read as bytes"}


def derive_banking77_seen(parent_dir: str, out_dir: str, num_unseen: int = None) -> dict:
    import data_pipeline
    import open_intents
    config = data_pipeline.load_config(parent_dir)
    seen, unseen = open_intents.split_classes(config["num_classes"],
                                              num_unseen or open_intents.NUM_UNSEEN)
    new_label = {c: i for i, c in enumerate(seen)}
    splits = {}
    for s in SPLITS:
        rows = [row for row in zip(*data_pipeline.load_split(parent_dir, s)) if row[1] in new_label]
        splits[s] = ([t for t, _, _ in rows], [new_label[c] for _, c, _ in rows], [i for _, _, i in rows])
    write_dataset(out_dir, "banking77-seen", splits, [config["classes"][c] for c in seen],
                  data_pipeline.load_vocab(parent_dir), seen_classes=seen, unseen_classes=unseen)
    return {"derived_from": "banking77", "parent_manifest_sha256": _parent_manifest_sha(parent_dir)}


PREPARERS = {"20ng": prep_20ng, "banking77": prep_banking77, "agnews": prep_agnews,
             "clinc150": prep_clinc150, "sst2": prep_sst2, "imdb": prep_imdb}
DERIVERS = {"imdb-bytes": derive_imdb_bytes, "banking77-seen": derive_banking77_seen}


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
        problems.append(f"vocab size {man['vocab_size']} != expected {EXPECTED_VOCAB[dataset]}")
    if man["num_classes"] != NUM_CLASSES[dataset]:
        problems.append(f"{man['num_classes']} classes != expected {NUM_CLASSES[dataset]}")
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
    elif a.dataset in DERIVERS:
        parent = P.dataset_dir(PARENTS[a.dataset])
        if not os.path.exists(os.path.join(parent, "config.json")):
            subprocess.run([sys.executable, os.path.abspath(__file__), "--dataset",
                            PARENTS[a.dataset], "--paths", a.paths], check=True)
        info = DERIVERS[a.dataset](parent, out)
    else:
        info = PREPARERS[a.dataset](out, source)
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
    print("  split sizes and vocab size are as expected")


if __name__ == "__main__":
    main()
