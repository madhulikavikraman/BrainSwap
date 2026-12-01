"""
Provenance of src/: where each file came from, and a hash snapshot of the read-only
Phase 1 folder so an accidental edit there is caught by tests/test_provenance.py.

    python src/provenance.py record   # Stage 0 only: write checksums/provenance.json
    python src/provenance.py check    # verify (also run by pytest)
    python src/provenance.py mark src/train_lowdata.py "stage1: resume support"
                                          # record a deliberate later change to a copied file
"""
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "checksums", "provenance.json")
P1 = "phase1/code"
HANDOFF = "phase1/code_update"
READONLY_DIRS = ["phase1"]
OVERLAY = ["generation_models.py", "train_generation.py", "generation_test.py", "hopfield_layers.py"]
DROPPED = {
    f"{P1}/make_smoke_data.py": "replaced by src/make_tiny_data.py (Phase 1 version hard-codes data/)",
    f"{P1}/train.py": "unused in Phase 2 (train_lowdata.py trains every classifier); copied in Stage 0, removed later",
    f"{P1}/train_lowdata.py.orig": "pre-LOO-patch backup; the patched file is the one that ran",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _readonly_files():
    """Git-tracked files only, so the snapshot holds on any fresh clone (laptop, Colab)."""
    import subprocess
    try:
        res = subprocess.run(["git", "ls-files", "-z", "--", *READONLY_DIRS], cwd=ROOT,
                             capture_output=True, check=True)
        files = [f for f in res.stdout.decode().split("\0") if f and not f.endswith(".DS_Store")]
        if files:
            return sorted(files)
    except (OSError, subprocess.CalledProcessError):
        pass
    out = []
    for d in READONLY_DIRS:
        for p in sorted(glob.glob(os.path.join(ROOT, d, "**", "*"), recursive=True)):
            if os.path.isfile(p) and not p.endswith(".DS_Store") and "__pycache__" not in p:
                out.append(os.path.relpath(p, ROOT))
    return out


def record():
    copied = []
    for p in sorted(glob.glob(os.path.join(ROOT, "src", "*.py"))):
        b = os.path.basename(p)
        origin = f"{HANDOFF}/{b}" if b in OVERLAY else f"{P1}/{b}"
        if not os.path.exists(os.path.join(ROOT, origin)):
            continue   # new Phase 2 module
        o_sha = sha(os.path.join(ROOT, origin))
        c_sha = sha(p)
        copied.append({"file": os.path.relpath(p, ROOT), "origin": origin, "origin_sha256": o_sha,
                       "stage0_sha256": c_sha, "status": "unmodified" if o_sha == c_sha else "DIFFERS"})
    test = {"file": "tests/test_bank_zero.py", "origin": f"{HANDOFF}/test_bank_zero.py",
            "origin_sha256": sha(os.path.join(ROOT, HANDOFF, "test_bank_zero.py")),
            "stage0_sha256": sha(os.path.join(ROOT, "tests", "test_bank_zero.py"))}
    test["status"] = "unmodified" if test["origin_sha256"] == test["stage0_sha256"] else "DIFFERS"
    copied.append(test)
    data = {
        "note": "Stage 0 snapshot. src = phase1/code with the 4 handoff "
                "generation files overlaid. Later deliberate changes are recorded with `mark`.",
        "copied": copied,
        "dropped": DROPPED,
        "readonly_snapshot": {p: sha(os.path.join(ROOT, p)) for p in _readonly_files()},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(data, f, indent=2)
    bad = [c for c in copied if c["status"] != "unmodified"]
    print(f"recorded {len(copied)} copied files, {len(data['readonly_snapshot'])} read-only files")
    if bad:
        sys.exit(f"copies differ from origin at Stage 0: {[c['file'] for c in bad]}")


def check(verbose=True):
    data = json.load(open(OUT))
    problems = []
    for p, h in data["readonly_snapshot"].items():
        full = os.path.join(ROOT, p)
        if not os.path.exists(full):
            problems.append(f"read-only file missing: {p}")
        elif sha(full) != h:
            problems.append(f"read-only file CHANGED: {p}")
    for c in data["copied"]:
        cur = sha(os.path.join(ROOT, c["file"]))
        if c["status"] == "unmodified" and cur != c["origin_sha256"]:
            problems.append(f"{c['file']} differs from {c['origin']} but is not marked as modified")
        elif c["status"] != "unmodified" and cur != c.get("current_sha256"):
            problems.append(f"{c['file']} changed after it was marked; run `mark` again")
    if verbose:
        print("provenance OK" if not problems else "\n".join(problems))
    return problems


def mark(file, reason):
    data = json.load(open(OUT))
    for c in data["copied"]:
        if c["file"] == file:
            c["status"] = f"modified: {reason}"
            c["current_sha256"] = sha(os.path.join(ROOT, file))
            break
    else:
        sys.exit(f"{file} is not a copied file")
    with open(OUT, "w") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "record":
        record()
    elif cmd == "mark":
        mark(sys.argv[2], " ".join(sys.argv[3:]))
    else:
        sys.exit(1 if check() else 0)
