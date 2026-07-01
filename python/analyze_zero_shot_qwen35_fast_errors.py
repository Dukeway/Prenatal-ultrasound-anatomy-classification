#!/usr/bin/env python
"""Error analysis for A zero-shot + Qwen3.5-9B fast joint-exact failures."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs/rag_evaluation_full"
PRED_PATH = OUT_ROOT / "predictions/predictions.csv"
METRIC_PATH = OUT_ROOT / "metrics/per_case_metrics.csv"
OUT_DIR = OUT_ROOT / "error_analysis"
TARGET_METHOD = "A_zero_shot"
TARGET_MODEL = "Qwen/Qwen3.5-9B"
TARGET_MODE = "fast"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def split_set(value: str) -> set[str]:
    return {item.strip() for item in value.split(";") if item.strip()}


def pair_map(value: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in split_set(value):
        if "|" not in item:
            continue
        category, certainty = item.split("|", 1)
        result[category.strip()] = certainty.strip()
    return result


def label(value: str) -> str:
    return value.replace("_", " ")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    predictions = read_csv(PRED_PATH)
    metrics = read_csv(METRIC_PATH)
    metric_by_key = {
        (row["validation_split"], row["fold"], row["method"], row["model"], row["mode"], row["case_id"]): row
        for row in metrics
    }

    target_rows = [
        row
        for row in predictions
        if row["method"] == TARGET_METHOD and row["model"] == TARGET_MODEL and row["mode"] == TARGET_MODE
    ]

    extracted: list[dict[str, object]] = []
    error_code_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    false_negative_categories: Counter[str] = Counter()
    false_positive_categories: Counter[str] = Counter()
    missing_pairs: Counter[str] = Counter()
    extra_pairs: Counter[str] = Counter()
    certainty_confusions: Counter[tuple[str, str, str]] = Counter()
    certainty_confusions_simple: Counter[tuple[str, str]] = Counter()
    error_by_gold_category: Counter[str] = Counter()
    total_by_gold_category: Counter[str] = Counter()
    error_by_gold_pair: Counter[str] = Counter()

    for row in target_rows:
        key = (row["validation_split"], row["fold"], row["method"], row["model"], row["mode"], row["case_id"])
        metric = metric_by_key[key]
        gold_categories = split_set(row["gold_categories"])
        pred_categories = split_set(row["pred_categories"])
        gold_pairs = split_set(row["gold_pairs"])
        pred_pairs = split_set(row["pred_pairs"])
        gold_map = pair_map(row["gold_pairs"])
        pred_map = pair_map(row["pred_pairs"])
        for category in gold_categories:
            total_by_gold_category[category] += 1

        if metric["joint_exact_match"] == "1":
            continue

        split_counts[row["validation_split"]] += 1
        error_code_counts[row["error_code"] or "mismatch"] += 1
        for category in gold_categories:
            error_by_gold_category[category] += 1
        for pair in gold_pairs:
            error_by_gold_pair[pair] += 1

        fn_categories = sorted(gold_categories - pred_categories)
        fp_categories = sorted(pred_categories - gold_categories)
        missing = sorted(gold_pairs - pred_pairs)
        extra = sorted(pred_pairs - gold_pairs)
        shared_categories = sorted(set(gold_map) & set(pred_map))
        certainty_only = []

        for category in fn_categories:
            false_negative_categories[category] += 1
        for category in fp_categories:
            false_positive_categories[category] += 1
        for pair in missing:
            missing_pairs[pair] += 1
        for pair in extra:
            extra_pairs[pair] += 1
        for category in shared_categories:
            if gold_map[category] != pred_map[category]:
                certainty_confusions[(category, gold_map[category], pred_map[category])] += 1
                certainty_confusions_simple[(gold_map[category], pred_map[category])] += 1
                certainty_only.append(f"{category}: {gold_map[category]} -> {pred_map[category]}")

        extracted.append(
            {
                "validation_split": row["validation_split"],
                "fold": row["fold"],
                "case_id": row["case_id"],
                "error_code": row["error_code"],
                "category_exact_match": metric["category_exact_match"],
                "joint_exact_match": metric["joint_exact_match"],
                "category_f1": metric["category_f1"],
                "joint_f1": metric["joint_f1"],
                "raw_text": row["raw_text"],
                "gold_categories": row["gold_categories"],
                "pred_categories": row["pred_categories"],
                "gold_pairs": row["gold_pairs"],
                "pred_pairs": row["pred_pairs"],
                "false_negative_categories": "; ".join(fn_categories),
                "false_positive_categories": "; ".join(fp_categories),
                "missing_pairs": "; ".join(missing),
                "extra_pairs": "; ".join(extra),
                "certainty_confusions": "; ".join(certainty_only),
                "prediction_json": row["prediction_json"],
                "raw_output": row["raw_output"],
            }
        )

    summary_rows = []
    for key, value in error_code_counts.most_common():
        summary_rows.append({"section": "error_code", "item": key, "n": value})
    for key, value in split_counts.most_common():
        summary_rows.append({"section": "validation_split", "item": key, "n": value})
    for key, value in false_negative_categories.most_common():
        summary_rows.append({"section": "false_negative_category", "item": label(key), "n": value})
    for key, value in false_positive_categories.most_common():
        summary_rows.append({"section": "false_positive_category", "item": label(key), "n": value})
    for (gold, pred), value in certainty_confusions_simple.most_common():
        summary_rows.append({"section": "certainty_confusion", "item": f"{gold} -> {pred}", "n": value})
    for (category, gold, pred), value in certainty_confusions.most_common():
        summary_rows.append({"section": "certainty_confusion_by_category", "item": f"{label(category)}: {gold} -> {pred}", "n": value})
    for key, value in error_by_gold_category.most_common():
        denom = total_by_gold_category[key]
        summary_rows.append({"section": "error_rate_by_gold_category", "item": label(key), "n": f"{value}/{denom} ({value / denom:.1%})"})
    for key, value in error_by_gold_pair.most_common():
        summary_rows.append({"section": "error_by_gold_pair", "item": key.replace("_", " "), "n": value})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "A_zero_shot_Qwen3.5-9B_fast_joint_exact_errors.csv", extracted)
    write_csv(OUT_DIR / "A_zero_shot_Qwen3.5-9B_fast_error_summary.csv", summary_rows)

    total = len(target_rows)
    errors = len(extracted)
    rates = []
    for category, errors_for_category in error_by_gold_category.items():
        denom = total_by_gold_category[category]
        rates.append((errors_for_category / denom, errors_for_category, denom, category))

    external_errors = split_counts["external_holdout"]
    internal_errors = split_counts["internal_5fold"]
    report = [
        "# Error analysis: A zero-shot + Qwen3.5-9B fast",
        "",
        "Target endpoint: joint exact match for `category_certainty_pairs`.",
        "",
        "## Overall",
        "",
        f"- Total evaluated rows: {total}",
        f"- Joint-exact error rows: {errors}",
        f"- Joint-exact accuracy: {(total - errors) / total:.3f}",
        f"- External holdout errors: {external_errors}/250 ({external_errors / 250:.1%})",
        f"- Internal 5-fold errors: {internal_errors}/254 ({internal_errors / 254:.1%})",
        "",
        "## Error types",
        "",
    ]
    for key, value in error_code_counts.most_common():
        report.append(f"- {key}: {value}")
    report.extend(["", "## Main certainty confusions", ""])
    for (gold, pred), value in certainty_confusions_simple.most_common():
        report.append(f"- {gold} -> {pred}: {value}")
    report.extend(["", "## Top false-negative anatomical categories", ""])
    for key, value in false_negative_categories.most_common(10):
        report.append(f"- {label(key)}: {value}")
    report.extend(["", "## Top false-positive anatomical categories", ""])
    for key, value in false_positive_categories.most_common(10):
        report.append(f"- {label(key)}: {value}")
    report.extend(["", "## Highest gold-category error rates", ""])
    for rate, errors_for_category, denom, category in sorted(rates, reverse=True)[:10]:
        report.append(f"- {label(category)}: {errors_for_category}/{denom} ({rate:.1%})")
    report.extend(["", "## Top category-specific certainty confusions", ""])
    for (category, gold, pred), value in certainty_confusions.most_common(12):
        report.append(f"- {label(category)}: {gold} -> {pred}: {value}")
    report.extend(
        [
            "",
            "## Interpretation",
            "",
            "Most joint-exact failures are certainty-label errors rather than anatomical-category errors. "
            "The dominant direction is over-cautious downgrading from `present` to `suspected`, followed by "
            "`suspected` to `uncertain`. Anatomical false negatives are concentrated in cardiovascular findings, "
            "whereas false positives most often involve placenta and umbilical cord labels.",
            "",
        ]
    )
    (OUT_DIR / "A_zero_shot_Qwen3.5-9B_fast_error_analysis.md").write_text("\n".join(report), encoding="utf-8")

    print(f"target_rows={total}")
    print(f"joint_exact_errors={errors}")
    print(f"joint_exact_accuracy={(total - errors) / total:.3f}")
    print(f"error_file={OUT_DIR / 'A_zero_shot_Qwen3.5-9B_fast_joint_exact_errors.csv'}")
    print(f"summary_file={OUT_DIR / 'A_zero_shot_Qwen3.5-9B_fast_error_summary.csv'}")
    print(f"report_file={OUT_DIR / 'A_zero_shot_Qwen3.5-9B_fast_error_analysis.md'}")
    print("\nERROR CODES")
    for key, value in error_code_counts.most_common():
        print(f"{key}\t{value}")
    print("\nSPLITS")
    for key, value in split_counts.most_common():
        print(f"{key}\t{value}")
    print("\nTOP FALSE NEGATIVE CATEGORIES")
    for key, value in false_negative_categories.most_common(12):
        print(f"{label(key)}\t{value}")
    print("\nTOP FALSE POSITIVE CATEGORIES")
    for key, value in false_positive_categories.most_common(12):
        print(f"{label(key)}\t{value}")
    print("\nCERTAINTY CONFUSIONS")
    for (gold, pred), value in certainty_confusions_simple.most_common():
        print(f"{gold} -> {pred}\t{value}")
    print("\nTOP GOLD CATEGORY ERROR RATES")
    for rate, errors_for_category, denom, category in sorted(rates, reverse=True)[:12]:
        print(f"{label(category)}\t{errors_for_category}/{denom}\t{rate:.1%}")


if __name__ == "__main__":
    main()
