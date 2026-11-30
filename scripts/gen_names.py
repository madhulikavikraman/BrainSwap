"""
Generate NAMES.md (code name -> plain-language name) from src/registry.py.

    python scripts/gen_names.py           # rewrite NAMES.md
    python scripts/gen_names.py --check   # exit 1 if NAMES.md is out of date (used by tests)

collect.py uses registry.plain() directly; NAMES.md is the human-readable copy for the
report writers. Edit names in registry.py, never in NAMES.md.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import registry as R  # noqa: E402

OUT = os.path.join(ROOT, "docs", "NAMES.md")
FAMILY_TITLES = {
    "cls": "Classifiers (memory experiments)",
    "gen": "Next-word models (memory experiments)",
    "rnn": "Spiking experiments",
    "control": "Controls and reference baselines",
}


def render() -> str:
    lines = [
        "# Names used in tables and figures",
        "",
        "Generated from `src/registry.py` by `scripts/gen_names.py`. Do not edit by hand.",
        "Every table and figure uses the **plain name**; code names appear only in file names and the technical appendix.",
        "",
    ]
    for fam, title in FAMILY_TITLES.items():
        lines += [f"## {title}", "", "| Code name | Plain name | What is different | Tasks | Status |",
                  "| --- | --- | --- | --- | --- |"]
        for n in R.names(fam, ready_only=False):
            v = R.get(n)
            lines.append(f"| `{n}` | {v.plain} | {v.what} | {', '.join(v.tasks)} | {v.status} |")
        lines.append("")
    lines += ["## Tasks", "", "| Id | Plain description |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in R.TASKS.items()]
    lines += ["", "## Terms", "", "| Term | Plain meaning |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in R.GLOSSARY.items()]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = render()
    if a.check:
        cur = open(OUT).read() if os.path.exists(OUT) else ""
        if cur != text:
            sys.exit("NAMES.md is out of date: run python scripts/gen_names.py")
        print("NAMES.md up to date")
        return
    with open(OUT, "w") as f:
        f.write(text)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
