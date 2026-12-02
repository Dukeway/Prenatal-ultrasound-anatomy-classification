"""Summarize anatomical-category performance from saved model predictions."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_ultrasound_rag_evaluation import ALLOWED_CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/rag_evaluation_full"
OUT = ROOT / "outputs/category_performance"
N_BOOT = 10000
SEED = 20260919
MIN_CI_SUPPORT = 10
METHODS = {
    "A_zero_shot": "Zero-shot",
    "B_nearest_neighbor": "Nearest-neighbor",
    "C_random_case_rag": "Random-case RAG",
    "D_similarity_rag": "Similarity-based RAG",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def labels(text):
    return {x.strip() for x in text.split(";") if x.strip()}


def f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.zeros_like(den, dtype=float), where=den > 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    categories = sorted(ALLOWED_CATEGORIES)
    rows = read_csv(INPUT / "predictions/predictions.csv")
    assert len(categories) == 12 and len(rows) == 12600
    groups = defaultdict(list)
    truth = {}
    for row in rows:
        key = tuple(row[k] for k in ("validation_split", "method", "model", "mode"))
        groups[key].append(row)
        ck = (row["validation_split"], row["case_id"])
        value = (labels(row["gold_categories"]), labels(row["gold_pairs"]), row["fold"])
        assert truth.setdefault(ck, value) == value
        assert (labels(row["gold_categories"]) | labels(row["pred_categories"])) <= set(categories)
    assert len(groups) == 50 and len(truth) == 504
    rng = np.random.default_rng(SEED)
    weights, case_order = {}, {}
    for split in ("internal_5fold", "external_holdout"):
        ids = sorted(k[1] for k in truth if k[0] == split)
        case_order[split] = ids
        w = np.zeros((N_BOOT, len(ids)), dtype=np.float32)
        folds = sorted({truth[(split, i)][2] for i in ids})
        for fold in folds:
            idx = [j for j, i in enumerate(ids) if truth[(split, i)][2] == fold]
            w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=N_BOOT)
        assert np.all(w.sum(axis=1) == len(ids))
        weights[split] = w

    supports, detailed, joint_detailed, summaries = [], [], [], []
    for split, ids in case_order.items():
        for category in categories:
            support = sum(category in truth[(split, i)][0] for i in ids)
            supports.append({"Cohort": "Internal" if split == "internal_5fold" else "External",
                             "Category": category.replace("_", " "), "Cohort reports": len(ids),
                             "Gold positive reports": support, "Prevalence": support / len(ids),
                             "Status": "Not observed" if support == 0 else "Sparse (n < 10)" if support < 10 else "Observed"})

    for key, group in sorted(groups.items()):
        split, method, model, mode = key
        by_id = {r["case_id"]: r for r in group}
        assert len(group) == len(by_id) == len(case_order[split])
        ordered = [by_id[i] for i in case_order[split]]
        cat_counts = np.zeros((len(group), len(categories), 3), dtype=np.int32)
        joint_counts = np.zeros_like(cat_counts)
        for i, row in enumerate(ordered):
            gold, pred = labels(row["gold_categories"]), labels(row["pred_categories"])
            gold_pairs, pred_pairs = labels(row["gold_pairs"]), labels(row["pred_pairs"])
            for j, cat in enumerate(categories):
                cat_counts[i, j] = (int(cat in gold & pred), int(cat in pred - gold), int(cat in gold - pred))
                gp = {p for p in gold_pairs if p.split("|", 1)[0] == cat}
                pp = {p for p in pred_pairs if p.split("|", 1)[0] == cat}
                joint_counts[i, j] = (len(gp & pp), len(pp - gp), len(gp - pp))
            assert joint_counts[i, :, 0].sum() == len(gold_pairs & pred_pairs)
        totals = cat_counts.sum(axis=0)
        support = totals[:, 0] + totals[:, 2]
        included = support > 0
        scores = f1(totals[:, 0], totals[:, 1], totals[:, 2])
        macro = float(scores[included].mean())
        summaries.append({"validation_split": split, "method": method, "model": model, "mode": mode,
                          "n_cases": len(group), "n_categories_in_macro": int(included.sum()),
                          "macro_category_f1": macro,
                          "macro_category_f1_fixed12_zero_division0": float(scores.mean()),
                          "pooled_micro_category_f1": float(f1(*totals.sum(axis=0))),
                          "absent_category_false_positives": int(totals[~included, 1].sum())})
        for counts, destination in ((cat_counts, detailed), (joint_counts, joint_detailed)):
            total = counts.sum(axis=0)
            bt = (weights[split] @ counts.reshape(len(group), -1).astype(np.float32)).reshape(N_BOOT, 12, 3)
            boot_f1 = f1(bt[:, :, 0], bt[:, :, 1], bt[:, :, 2])
            ci = np.quantile(boot_f1, [0.025, 0.975], axis=0)
            for j, cat in enumerate(categories):
                tp, fp, fn = map(int, total[j])
                observed = support[j] > 0
                destination.append({
                    "Cohort": "Internal" if split == "internal_5fold" else "External",
                    "Framework": METHODS[method], "Model": model.split("/")[-1] if model != "none" else "BAAI/bge-m3",
                    "Mode": mode if mode != "none" else "Top-1", "Category": cat.replace("_", " "),
                    "Cohort reports": len(group), "Gold positive reports": int(support[j]),
                    "Gold labels": tp + fn, "Predicted labels": tp + fp,
                    "TP": tp, "FP": fp, "FN": fn,
                    "Precision": tp / (tp + fp) if observed and tp + fp else None,
                    "Recall": tp / (tp + fn) if observed and tp + fn else None,
                    "F1": float(f1(np.array(tp), np.array(fp), np.array(fn))) if observed else None,
                    "F1 CI lower": float(ci[0, j]) if support[j] >= MIN_CI_SUPPORT else None,
                    "F1 CI upper": float(ci[1, j]) if support[j] >= MIN_CI_SUPPORT else None,
                    "Interpretation": "Not estimable: no gold-positive reports" if not observed else
                        "Descriptive only: fewer than 10 gold-positive reports; CI not reported" if support[j] < 10 else
                        "Case-bootstrap CI; conditional on saved predictions",
                })
        print(f"Completed {split} {method} {model} {mode}: macro={macro:.6f}", flush=True)

    lookup = {(r["validation_split"], r["method"], r["model"], r["mode"]): r for r in summaries}
    tables = {}
    for split, filename in (("internal_5fold", "internal_5fold_mean_sd.csv"), ("external_holdout", "external_holdout_summary.csv")):
        table = []
        for r in read_csv(INPUT / "metrics" / filename):
            suffix = "_across_folds_mean" if split == "internal_5fold" else ""
            s = lookup[(split, r["method"], r["model"], r["mode"])]
            table.append({"Method": METHODS[r["method"]], "Model": r["model"].split("/")[-1], "Mode": r["mode"] if r["mode"] != "none" else "-",
                          "Micro category F1": float(r["micro_category_f1" + suffix]),
                          "Macro category F1": s["macro_category_f1"],
                          "Micro joint F1": float(r["micro_joint_f1" + suffix]),
                          "Category exact": float(r["mean_category_exact_match" + suffix]),
                          "Joint exact": float(r["mean_joint_exact_match" + suffix])})
        tables[split] = table
    write_csv("macro_category_summary.csv", summaries)
    write_csv("category_support.csv", supports)
    write_csv("category_performance.csv", detailed)
    write_csv("category_joint_performance.csv", joint_detailed)
    for split, table in tables.items():
        write_csv(f"{split}_table.csv", table)
    payload = {"categories": categories, "supports": supports, "summaries": summaries,
               "category_performance": detailed, "category_joint_performance": joint_detailed, "tables": tables,
               "bootstrap_replicates": N_BOOT, "seed": SEED, "minimum_ci_support": MIN_CI_SUPPORT,
               "prediction_sha256": hashlib.sha256((INPUT / "predictions/predictions.csv").read_bytes()).hexdigest()}
    (OUT / "analysis.json").write_text(json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False), encoding="utf-8")
    print("Category metrics saved.", flush=True)


if __name__ == "__main__":
    main()
