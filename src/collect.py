"""
Create every final table, figure and summary from the saved results.

    python src/collect.py
    python src/collect.py --exploratory   # Stage 8 only, saved in final-results/exploratory/

The first command writes to final-results/:
  <task>.md, <task>-comparisons.csv, <task>-scores.csv and <task>.png for each task
  MAIN_TABLE.md            each main comparison: prediction, result, interval and verdict
  RESULTS_SUMMARY.md       what was tested, what happened, controls, diagnostics and sources
  PLANNED_VS_COMPLETED.md  what is finished, pending or dropped, and why
  EFFICIENCY.md            size, speed and peak memory, from one GPU type
  ENERGY.md                firing rates and estimated energy

You can run this before everything finishes: missing results are marked "pending", and no
numbers are made up. Explanations and dropped tasks come from docs/report_notes.yaml.
"""
import argparse
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

import energy  # noqa: E402
import report_figures  # noqa: E402
import results_analysis as RA  # noqa: E402
from paths import add_paths_arg, load_paths  # noqa: E402
from registry import EXPLORATORY_TASKS, GLOSSARY, TASKS  # noqa: E402

NOTES_FILE = os.path.join(ROOT, "docs", "report_notes.yaml")
REQUIRED = ("H1", "H2", "H5", "S1", "S2", "S5")
STANDARD = ("H1", "H5", "S1", "S5")
BLANK = "pending"
NEGATIVE = ("not supported", "opposite")
TITLES = {**TASKS, **EXPLORATORY_TASKS}
EXPLORATORY_NOTE = ("These results are exploratory and don't change any Phase 2 verdict. Scores come "
                    "from the test set. Energy values are estimates and were not measured. Nothing is "
                    "corrected for multiple comparisons.")


def load_notes(path=NOTES_FILE):
    import yaml
    with open(path) as f:
        notes = yaml.safe_load(f)
    for section in ("explanations", "dropped"):
        unknown = set(notes[section]) - set(TITLES)
        if unknown:
            sys.exit(f"unknown tasks in {path}: {sorted(unknown)}")
    needed = set(REQUIRED) & set(notes["dropped"])
    if needed:
        sys.exit(f"required tasks can't be dropped: {sorted(needed)}")
    return notes


def task_status(task, report, notes):
    return "dropped" if task in notes["dropped"] else report["verdict"]


def _number(x, digits=2):
    return BLANK if x is None else f"{x:.{digits}f}"


def _interval(row, low="lo", high="hi"):
    if row.get("single_value") and "diff" in row:
        return "n/a"
    if row.get(low) is None:
        return BLANK if "diff" not in row else "n/a"
    return f"[{row[low]:+.2f}, {row[high]:+.2f}]"


def _prediction(row):
    if row["kind"] in ("decomposition", "exploratory"):
        return "no prediction"
    if row["direction"] == "≈":
        return f"within {row['target'] - row['margin']:+g} to {row['target'] + row['margin']:+g}"
    return f"{'above' if row['direction'] == '>' else 'below'} {row['target']:g}"


def _verdict(row):
    if row["kind"] in ("decomposition", "exploratory") and "diff" in row:
        text = "descriptive"
    else:
        text = row["verdict"]
    if row.get("negligible"):
        text += " (negligible size)"
    return text + (f" ({row['note']})" if row.get("note") else "")


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    return lines + ["| " + " | ".join(str(x).replace("|", "/") for x in row) + " |" for row in rows]


def _sources(row):
    return ", ".join(row["sources"]) or BLANK


def _seeds(row):
    return row["seeds"] if isinstance(row["seeds"], str) else len(row["seeds"])


def _wilcoxon(row):
    return "n/a" if row.get("single_value") and "diff" in row else _number(row.get("wilcoxon_p"), 3)


def comparison_rows(cells):
    return [[c["label"], c["kind"], c["unit"], _prediction(c), _number(c.get("diff")), _interval(c),
             _interval(c, "boot_lo", "boot_hi"), _wilcoxon(c), _seeds(c),
             _verdict(c), _sources(c)] for c in cells]


COMPARISON_HEADERS = ["Comparison", "Kind", "Unit", "Prediction", "Result", "95% interval (seeds)",
                      "95% interval (test examples)", "Wilcoxon p", "Seeds", "Verdict", "Source"]
SCORE_HEADERS = ["Setting", "Model", "Metric", "Mean", "SD", "Seeds", "Source"]


def score_rows(scores):
    return [[s["setting"], s["model"], s["metric"], _number(s["mean"], 3), _number(s["sd"], 3),
             s["n_seeds"], _sources(s)] for s in scores]


def write_lines(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_csv(path, headers, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def kind_sentence(task):
    if task in EXPLORATORY_TASKS:
        return EXPLORATORY_NOTE
    return f"This is a {'standard benchmark' if task in STANDARD else 'targeted capability test'}."


def write_task(out, task, report, notes):
    title = f"{task}. {TITLES[task]}"
    comparisons, scores = comparison_rows(report["cells"]), score_rows(report["scores"])
    write_csv(os.path.join(out, f"{task}-comparisons.csv"), COMPARISON_HEADERS, comparisons)
    write_csv(os.path.join(out, f"{task}-scores.csv"), SCORE_HEADERS, scores)
    lines = [f"# {title}", "", f"{kind_sentence(task)} Verdict: **{task_status(task, report, notes)}**", ""]
    figure = os.path.join(out, f"{task}.png")
    if report_figures.draw_task(title, report, figure):
        lines += [f"![{title}]({task}.png)", ""]
    elif os.path.exists(figure):
        os.remove(figure)   # left over from results that are gone
    lines += ["## Comparisons", "", *table(COMPARISON_HEADERS, comparisons), "",
              "## Scores", "", *table(SCORE_HEADERS, scores), "",
              "## Diagnostics", "", *([f"- {x}" for x in report["facts"]] or [BLANK])]
    write_lines(os.path.join(out, f"{task}.md"), lines)


def write_main_table(out, reports, notes):
    headers = ["Task", "Kind of task", *COMPARISON_HEADERS[:1], *COMPARISON_HEADERS[2:], "Task verdict"]
    rows = []
    for task, report in reports.items():
        primary = [c for c in report["cells"] if c["kind"] == "primary"]
        for row in comparison_rows(primary):
            rows.append([task, "standard" if task in STANDARD else "targeted", row[0], *row[2:],
                         task_status(task, report, notes)])
    footnote = ("All numbers come from the test set, except time and memory measurements. "
                "Energy values are estimates and were not measured. Nothing is corrected for "
                "multiple comparisons, so every main comparison is listed.")
    write_lines(os.path.join(out, "MAIN_TABLE.md"),
                ["# Main results", "", *table(headers, rows), "", footnote])


def _overview(reports, notes):
    """Rule P6: say so plainly if every finished task came out negative."""
    verdicts = [task_status(t, r, notes) for t, r in reports.items()]
    kept = [v for v in verdicts if v != "dropped"]
    if any(v in (RA.PENDING, RA.MIXED) for v in kept):
        return f"{sum(v not in (RA.PENDING, RA.MIXED) for v in kept)} of {len(kept)} tasks have a verdict so far."
    if all(v in NEGATIVE for v in kept):
        return ("No task's prediction was supported (rule P6). This is a valid negative result, and "
                "the diagnostics below help explain it.")
    return "Every task that wasn't dropped has a verdict."


def write_summary(path, title, overview, reports, notes):
    lines = [f"# {title}", "", overview, ""]
    for task, report in reports.items():
        lines += [f"## {task}. {TITLES[task]}", "", f"{kind_sentence(task)} "
                  f"Verdict: **{task_status(task, report, notes)}**", ""]
        if task in notes["dropped"]:
            lines += [f"Dropped: {notes['dropped'][task]['reason']}", ""]
            continue
        for heading, kinds in (("What happened", ("primary",)), ("Controls", ("control",)),
                               ("Other comparisons", ("secondary", "decomposition", "exploratory"))):
            cells = [c for c in report["cells"] if c["kind"] in kinds]
            if cells:
                lines += [f"**{heading}**", ""]
                lines += [f"- {c['label']}: {_number(c.get('diff'))} {c['unit']}, "
                          f"95% interval {_interval(c)}. {_verdict(c)}. Source: {_sources(c)}" for c in cells]
                lines.append("")
        lines += ["**Diagnostics**", "", *([f"- {x}" for x in report["facts"]] or [BLANK]), "",
                  f"**Why:** {notes['explanations'].get(task, 'not written yet (docs/report_notes.yaml)')}",
                  "", f"Full results: [{task}.md]({task}.md)", ""]
    lines += ["## Terms", "", *(f"- **{term}:** {meaning}" for term, meaning in GLOSSARY.items())]
    write_lines(path, lines)


def write_planned(out, reports, notes):
    rows = []
    for task, report in reports.items():
        dropped = notes["dropped"].get(task, {})
        status = task_status(task, report, notes)
        done = status not in ("dropped", RA.PENDING, RA.MIXED)
        rows.append([task, TASKS[task], "required" if task in REQUIRED else "extra",
                     "completed" if done else status, dropped.get("date", ""), dropped.get("reason", "")])
    write_lines(os.path.join(out, "PLANNED_VS_COMPLETED.md"), [
        "# Planned vs completed", "",
        *table(["Task", "What it tests", "Type", "Status", "Date dropped", "Reason"], rows)])


def write_efficiency(out, P):
    rows, devices = [], set()
    for path in sorted(glob.glob(P.results("stage6", "bench-*.csv"))):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                devices.add(row["device_name"])
                rows.append([os.path.basename(path)[len("bench-"):-len(".csv")], row["plain_name"],
                             f"{int(row['n_params']):,}", f"{float(row['examples_per_s']):.1f}",
                             f"{float(row['peak_mem_mib']):.0f}" if row["peak_mem_mib"] else "n/a",
                             os.path.relpath(path, P["results_dir"])])
    if len(devices) > 1:
        sys.exit(f"stage6 benchmarks ran on different hardware: {sorted(devices)}")
    headers = ["Setup", "Model", "Parameters", "Examples per second", "Peak memory (MiB)", "Source"]
    write_lines(os.path.join(out, "EFFICIENCY.md"), [
        "# Size, speed and memory", "", f"Hardware: {', '.join(devices) or BLANK}. Batch of 64, "
        "one warm-up pass, then the mean of three timed passes.", "",
        *(table(headers, rows) if rows else [BLANK])])


def _energy_row(dataset, n, variant, runs, note):
    rates = [x["activity_rates"] for x in runs]
    layers = sorted(rates[0])
    means = [100 * sum(x[layer] for x in rates) / len(rates) for layer in layers]
    micro = [RA.estimated_energy(x, variant) / 1e6 for x in runs]
    return [RA.DATASET_NAMES[dataset], n or "all", RA.registry.plain(variant) + note, len(runs),
            # the twin's outputs are graded values, so it has no firing rate
            " / ".join(f"{x:.1f}" for x in means) if variant == "spiking" else "n/a",
            f"{sum(micro) / len(micro):.2f}", ", ".join(sorted({x["source"] for x in runs}))]


def write_energy(out, P):
    results, rows = RA.Results(P), []
    for dataset, n in (*RA.S1_SETTINGS, ("sst2", 0), ("imdb", 0)):
        tag = RA.recurrent_tag(lambda v, t: results.classifier(dataset, v, n, tag=t))
        for variant in ("spiking", "analog"):
            runs = list(results.classifier_runs(dataset, variant, n, tag).values())
            if runs:
                rows.append(_energy_row(dataset, n, variant, runs, RA.tag_note(tag)))
    headers = ["Dataset", "Examples per class", "Model", "Seeds", "Firing rate by layer (%)",
               "Estimated energy per text (µJ)", "Source"]
    write_lines(os.path.join(out, "ENERGY.md"), [
        "# Firing rates and estimated energy", "",
        f"These are estimates and were not measured: {energy.LABEL}. Costs: {energy.SOURCE}. "
        "Not counted: element-wise operations, normalisation and memory traffic. Padding is excluded.",
        "", *(table(headers, rows) if rows else [BLANK])])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exploratory", action="store_true", help="Stage 8 instead of Stages 1-7")
    add_paths_arg(ap)
    a = ap.parse_args()
    P, notes = load_paths(a.paths, create=True), load_notes()
    out = P.final_results("exploratory") if a.exploratory else P["final_results_dir"]
    os.makedirs(out, exist_ok=True)
    reports = RA.analyse_exploratory(P) if a.exploratory else RA.analyse(P)
    for task, report in reports.items():
        write_task(out, task, report, notes)
        print(f"  {task}: {task_status(task, report, notes)}")
    if a.exploratory:
        write_summary(os.path.join(out, "EXPLORATORY_SUMMARY.md"), "Exploratory summary",
                      EXPLORATORY_NOTE, reports, notes)
        print(f"written: {out}")
        return
    write_main_table(out, reports, notes)
    write_summary(os.path.join(out, "RESULTS_SUMMARY.md"), "Results summary",
                  _overview(reports, notes), reports, notes)
    write_planned(out, reports, notes)
    write_efficiency(out, P)
    write_energy(out, P)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
