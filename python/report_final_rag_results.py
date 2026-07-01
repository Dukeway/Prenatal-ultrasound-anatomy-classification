#!/usr/bin/env python
"""Print concise final comparisons for the completed RAG evaluation."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs/rag_evaluation_full/metrics"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def fmt(value: float) -> str:
    return f"{value:.3f}"


def print_external() -> None:
    rows = read_csv(METRICS / "external_holdout_summary.csv")
    print("EXTERNAL HOLDOUT RANKED BY MICRO JOINT F1")
    for row in sorted(rows, key=lambda r: f(r, "micro_joint_f1"), reverse=True):
        print(
            "\t".join(
                [
                    row["method"],
                    row["model"],
                    row["mode"],
                    f"n={row['n_cases']}",
                    f"catF1={fmt(f(row, 'micro_category_f1'))}",
                    f"jointF1={fmt(f(row, 'micro_joint_f1'))}",
                    f"catExact={fmt(f(row, 'mean_category_exact_match'))}",
                    f"jointExact={fmt(f(row, 'mean_joint_exact_match'))}",
                    f"certAcc={fmt(f(row, 'micro_certainty_accuracy'))}",
                ]
            )
        )

    print("\nEXTERNAL METHOD WEIGHTED MEANS")
    for method in sorted(set(row["method"] for row in rows)):
        group = [row for row in rows if row["method"] == method]
        total = sum(int(row["n_cases"]) for row in group)
        def wavg(key: str) -> float:
            return sum(f(row, key) * int(row["n_cases"]) for row in group) / total
        print(
            "\t".join(
                [
                    method,
                    f"n={total}",
                    f"catF1={fmt(wavg('micro_category_f1'))}",
                    f"jointF1={fmt(wavg('micro_joint_f1'))}",
                    f"catExact={fmt(wavg('mean_category_exact_match'))}",
                    f"jointExact={fmt(wavg('mean_joint_exact_match'))}",
                ]
            )
        )


def print_internal() -> None:
    rows = read_csv(METRICS / "internal_5fold_mean_sd.csv")
    print("\nINTERNAL 5-FOLD RANKED BY MICRO JOINT F1 MEAN")
    for row in sorted(rows, key=lambda r: f(r, "micro_joint_f1_across_folds_mean"), reverse=True):
        print(
            "\t".join(
                [
                    row["method"],
                    row["model"],
                    row["mode"],
                    f"n={row['n_cases_total']}",
                    f"catF1={fmt(f(row, 'micro_category_f1_across_folds_mean'))}+/-{fmt(f(row, 'micro_category_f1_across_folds_sd'))}",
                    f"jointF1={fmt(f(row, 'micro_joint_f1_across_folds_mean'))}+/-{fmt(f(row, 'micro_joint_f1_across_folds_sd'))}",
                    f"catExact={fmt(f(row, 'mean_category_exact_match_across_folds_mean'))}+/-{fmt(f(row, 'mean_category_exact_match_across_folds_sd'))}",
                    f"jointExact={fmt(f(row, 'mean_joint_exact_match_across_folds_mean'))}+/-{fmt(f(row, 'mean_joint_exact_match_across_folds_sd'))}",
                    f"certAcc={fmt(f(row, 'micro_certainty_accuracy_across_folds_mean'))}+/-{fmt(f(row, 'micro_certainty_accuracy_across_folds_sd'))}",
                ]
            )
        )

    print("\nINTERNAL METHOD WEIGHTED MEANS")
    for method in sorted(set(row["method"] for row in rows)):
        group = [row for row in rows if row["method"] == method]
        total = sum(int(row["n_cases_total"]) for row in group)
        def wavg(key: str) -> float:
            return sum(f(row, key) * int(row["n_cases_total"]) for row in group) / total
        print(
            "\t".join(
                [
                    method,
                    f"n={total}",
                    f"catF1={fmt(wavg('micro_category_f1_across_folds_mean'))}",
                    f"jointF1={fmt(wavg('micro_joint_f1_across_folds_mean'))}",
                    f"catExact={fmt(wavg('mean_category_exact_match_across_folds_mean'))}",
                    f"jointExact={fmt(wavg('mean_joint_exact_match_across_folds_mean'))}",
                ]
            )
        )


if __name__ == "__main__":
    print_external()
    print_internal()
