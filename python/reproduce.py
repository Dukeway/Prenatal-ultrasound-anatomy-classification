"""Reproduce the manuscript analyses from the four supplementary workbooks."""

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter

import numpy as np
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "outputs/analysis_inputs"
EVAL = ROOT / "outputs/rag_evaluation_full"
SHEETS = {
    "predictions_predictions": "predictions/predictions.csv",
    "metrics_internal_5fold_mean_sd": "metrics/internal_5fold_mean_sd.csv",
    "metrics_external_holdout_summar": "metrics/external_holdout_summary.csv",
    "metrics_per_case_metrics": "metrics/per_case_metrics.csv",
}


def workbook_paths(folder):
    paths = {}
    for i in range(1, 5):
        pattern = re.compile(rf"multimedia[ _-]+appendix[ _-]+{i}\.xlsx", re.I)
        hits = [file for file in folder.iterdir() if pattern.fullmatch(file.name)]
        if len(hits) != 1:
            raise ValueError(f"Expected exactly one Multimedia Appendix {i}.xlsx in {folder}")
        paths[i] = hits[0]
    return paths


def records(sheet):
    rows = iter(sheet.values)
    header = next(rows)
    return (dict(zip(header, row)) for row in rows if row[0] is not None)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_inputs(paths):
    INPUTS.mkdir(parents=True, exist_ok=True)
    for number, path in paths.items():
        shutil.copyfile(path, INPUTS / f"appendix{number}.xlsx")
    workbook = load_workbook(paths[4], read_only=True, data_only=True)
    try:
        for sheet, destination in SHEETS.items():
            write_csv(EVAL / destination, list(records(workbook[sheet])))
    finally:
        workbook.close()


def cohort_audit(paths):
    workbook = load_workbook(paths[1], read_only=True, data_only=True)
    try:
        gold = {cohort: list(records(workbook[f"{cohort} annotations"])) for cohort in ("Internal", "External")}
    finally:
        workbook.close()
    with (EVAL / SHEETS["predictions_predictions"]).open(encoding="utf-8", newline="") as file:
        seen = {}
        counts = Counter()
        retrieved = {}
        configurations = set()
        for row in csv.DictReader(file):
            split, fold, cid = (row[k] for k in ("validation_split", "fold", "case_id"))
            key = (split, row["method"], row["model"], row["mode"], cid)
            assert key not in configurations
            configurations.add(key)
            value = (split, fold, row["raw_text"].strip())
            assert seen.setdefault(cid, value) == value
            counts[cid] += 1
            ids = tuple(x.strip() for x in row["retrieved_case_ids"].split(";") if x.strip())
            assert retrieved.setdefault((split, row["method"], cid), ids) == ids
    assert len(seen) == 504 and set(counts.values()) == {25}
    for (split, method, cid), refs in retrieved.items():
        assert len(set(refs)) == len(refs) <= 3
        assert all(seen[r][0] == "internal_5fold" for r in refs)
        if split == "internal_5fold":
            assert all(seen[r][1] != seen[cid][1] for r in refs)

    def normalize(text):
        return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))

    summary = []
    support = []
    for cohort, cases in gold.items():
        ids = [r["case_id"] for r in cases]
        lengths = [len(seen[cid][2]) for cid in ids]
        q1, median, q3 = np.quantile(lengths, [0.25, 0.50, 0.75])
        summary.append({"cohort": cohort, "cases": len(ids), "minimum": min(lengths),
                        "q1": q1, "median": median, "q3": q3, "maximum": max(lengths),
                        "at_most_20": sum(n <= 20 for n in lengths)})
        local = {cid: seen[cid][2] for cid in ids}
        support.append({"cohort": cohort, "cases": len(ids),
                        "distinct_excerpts": len(set(local.values())),
                        "distinct_normalized_excerpts": len({normalize(x) for x in local.values()})})
    assert [(row["cases"], row["at_most_20"]) for row in summary] == [(254, 222), (250, 215)]
    write_csv(ROOT / "outputs/cohorts/excerpt_length.csv", summary)
    write_csv(ROOT / "outputs/cohorts/text_overlap.csv", support)
    folds = Counter(fold for split, fold, _ in seen.values() if split == "internal_5fold")
    shared = ({seen[r["case_id"]][2] for r in gold["Internal"]}
              & {seen[r["case_id"]][2] for r in gold["External"]})
    sizes = Counter(("Internal" if split == "internal_5fold" else "External", len(refs))
                    for (split, method, _), refs in retrieved.items() if method == "D_similarity_rag")
    write_csv(ROOT / "outputs/cohorts/retrieval_counts.csv", [
        {"cohort": cohort, "references": n, "cases": sizes[cohort, n]}
        for cohort in ("Internal", "External") for n in range(4)
    ])
    nt = re.compile(r"(?<![A-Za-z])NT(?![A-Za-z])", re.I)
    cv = [row for row in gold["External"] if "cardiovascular_system" in
          {c.strip() for c in row["anatomical_categories"].split(";")}]
    eif = sum(any(f["anatomical_category"] == "cardiovascular_system" and
                  "\u5ba4" in f["original_text"] and "\u5f3a\u56de\u58f0" in f["original_text"]
                  for f in json.loads(row["annotation_json"])["abnormalities"]) for row in cv)
    report = {"internal_fold_sizes": dict(sorted(folds.items())), "shared_excerpts": len(shared),
              "internal_nt_cases": sum(bool(nt.search(row["raw_text"])) for row in gold["Internal"]),
              "external_cardiovascular_cases": len(cv), "external_eif_cases": eif}
    assert (report["internal_nt_cases"], len(cv), eif) == (89, 136, 109)
    (ROOT / "outputs/cohorts/summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--appendices", required=True, type=Path)
    parser.add_argument("--rscript", help="Rscript executable; omit to run only the Python analyses")
    args = parser.parse_args()
    paths = workbook_paths(args.appendices)
    export_inputs(paths)
    cohort_audit(paths)
    for name in ("analyze_category_performance", "analyze_paired_results", "analyze_physician_agreement",
                 "audit_output_failures", "analyze_exact_text_sensitivity", "analyze_zero_shot_qwen35_fast_errors"):
        subprocess.run([sys.executable, str(ROOT / "python" / f"{name}.py")], cwd=ROOT, check=True)
    if args.rscript:
        for name in ("generate_figure2_summary.R", "generate_figure3_performance.R"):
            subprocess.run([args.rscript, "--vanilla", str(ROOT / "R" / name)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
