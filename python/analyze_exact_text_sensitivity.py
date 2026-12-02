"""Reevaluate stored internal predictions after excluding exact retrieval matches."""

import csv
import hashlib
import json
from collections import Counter

import numpy as np
from openpyxl import load_workbook

from analyze_paired_results import (
    ROOT, METHODS, N_BOOT, N_PERM, SEED, exact_mcnemar, holm, interval,
    labels, permutation_p, prf,
)

SOURCE = ROOT / "outputs/analysis_inputs"
OUT = ROOT / "outputs/exact_text_sensitivity"
PREDICTIONS = SOURCE / "appendix4.xlsx"
AUDIT = SOURCE / "appendix2.xlsx"
A, C, D = "A_zero_shot", "C_random_case_rag", "D_similarity_rag"
MODEL = "Qwen/Qwen3.5-9B"


def rows(book, sheet):
    records = iter(book[sheet].values)
    columns = next(records)
    return (dict(zip(columns, row)) for row in records if row[0] is not None)


def unique_index(records, key):
    result = {}
    for row in records:
        index = key(row)
        assert index not in result, index
        result[index] = row
    return result


def selected(row):
    return (row["validation_split"] == "internal_5fold" and row["model"] == MODEL
            and row["mode"] == "fast" and row["method"] in (A, C, D))


def write_csv(name, records):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    workbook = load_workbook(PREDICTIONS, read_only=True, data_only=True)
    try:
        predictions = unique_index(filter(selected, rows(workbook, "predictions_predictions")),
                                   lambda r: (r["method"], r["case_id"]))
        metrics = unique_index(filter(selected, rows(workbook, "metrics_per_case_metrics")),
                               lambda r: (r["method"], r["case_id"]))
    finally:
        workbook.close()
    workbook = load_workbook(AUDIT, read_only=True, data_only=True)
    try:
        audit = unique_index((r for r in rows(workbook, "Case fold audit") if r["Cohort"] == "Internal"),
                             lambda r: r["Case ID"])
        baseline = {r["Comparison"]: r for r in rows(workbook, "Qwen9B paired comparisons")
                    if r["Cohort"] == "Internal" and r["Metric"] == "Micro joint F1"}
    finally:
        workbook.close()

    ids = sorted(audit)
    assert len(ids) == 254 and predictions.keys() == metrics.keys()
    assert predictions.keys() == {(m, i) for m in (A, C, D) for i in ids}
    fold = {i: predictions[D, i]["fold"] for i in ids}
    text = {i: predictions[D, i]["raw_text"] for i in ids}
    counts, exact = {}, {}
    case_rows = []
    for i in ids:
        assert fold[i] == audit[i]["Test fold"]
        eligible_exact = {j for j in ids if fold[j] != fold[i] and text[j] == text[i]}
        assert eligible_exact == labels(audit[i]["Exact-text reference IDs"] or "")
        assert len(eligible_exact) == audit[i]["Exact-text cases in eligible knowledge base"]
        refs = labels(predictions[D, i]["retrieved_case_ids"] or "")
        assert refs <= fold.keys() and all(fold[j] != fold[i] for j in refs)
        matched = eligible_exact & refs
        assert bool(matched) == bool(eligible_exact), i
        case_rows.append({"case_id": i, "fold": fold[i], "excluded": bool(matched),
                          "exact_retrieved_reference_ids": "; ".join(sorted(matched))})
        gold = labels(predictions[D, i]["gold_pairs"])
        for method in (A, C, D):
            pred, metric = predictions[method, i], metrics[method, i]
            assert pred["fold"] == metric["fold"] == fold[i] and pred["raw_text"] == text[i]
            assert labels(pred["gold_pairs"]) == gold
            predicted = labels(pred["pred_pairs"] or "")
            vector = (len(gold & predicted), len(predicted - gold), len(gold - predicted))
            saved_vector = tuple(int(metric[f"joint_{k}"]) for k in ("tp", "fp", "fn"))
            assert vector == saved_vector, (method, i, vector, saved_vector)
            assert int(gold == predicted) == int(metric["joint_exact_match"]), (method, i)
            counts[method, i] = vector
            exact[method, i] = int(gold == predicted)
    keep = [r["case_id"] for r in case_rows if not r["excluded"]]
    assert len(keep) == 160
    fold_names = sorted(set(fold.values()))

    def masks(case_ids):
        return [np.array([fold[i] == f for i in case_ids]) for f in fold_names]

    def f1(array, groups):
        return float(np.mean([prf(array[g].sum(axis=0))[2] for g in groups]))

    full_groups, groups = masks(ids), masks(keep)
    assert len(groups) == 5 and all(g.any() for g in groups)
    full = {m: f1(np.array([counts[m, i] for i in ids]), full_groups) for m in (A, C, D)}
    rng = np.random.default_rng(SEED)
    weights = np.zeros((N_BOOT, len(keep)))
    for g in groups:
        n = int(g.sum())
        weights[:, g] = rng.multinomial(n, np.full(n, 1 / n), N_BOOT)
    arrays = {m: np.array([counts[m, i] for i in keep]) for m in (A, C, D)}
    hits = {m: np.array([exact[m, i] for i in keep]) for m in (A, C, D)}
    points = {m: f1(array, groups) for m, array in arrays.items()}
    boots = {m: np.mean([prf(weights[:, g] @ array[g])[:, 2] for g in groups], axis=0)
             for m, array in arrays.items()}
    summary = []
    for m in (A, C, D):
        lo, hi = interval(boots[m])
        summary.append({"Framework": METHODS[m], "Cases": len(keep),
                        "Full cohort joint F1": full[m], "Subset joint F1": points[m],
                        "CI lower": lo, "CI upper": hi,
                        "Subset joint exact matches": int(hits[m].sum()),
                        "Subset pooled joint exact accuracy": float(hits[m].mean())})
    contrasts = []
    for m, n in ((D, A), (C, A), (D, C)):
        name = f"{METHODS[m]} vs {METHODS[n]}"
        previous = baseline[name]
        assert np.allclose([full[m], full[n]], [previous["Estimate A"], previous["Estimate B"]],
                           rtol=0, atol=1e-12)
        lo, hi = interval(boots[m] - boots[n])
        p, test, trials, different = permutation_p(arrays[m], arrays[n], groups, rng)
        contrasts.append({"Analysis": "Internal no identical retrieved excerpt", "Comparison": name,
                          "Metric": "Micro joint F1", "Cases": len(keep),
                          "Difference": points[m] - points[n], "CI lower": lo, "CI upper": hi,
                          "P value": p, "Test": test, "Trials": trials, "Discordant cases": different,
                          "Full cohort difference": previous["Difference A minus B"],
                          "Full cohort CI lower": previous["CI lower"],
                          "Full cohort CI upper": previous["CI upper"],
                          "Full cohort Holm P": previous["Holm P"]})
        delta = hits[m] - hits[n]
        improved, worsened = int((delta == 1).sum()), int((delta == -1).sum())
        lo, hi = interval(weights @ delta / len(keep))
        contrasts.append({"Analysis": "Internal no identical retrieved excerpt", "Comparison": name,
                          "Metric": "Joint exact accuracy", "Cases": len(keep),
                          "Difference": float(delta.mean()), "CI lower": lo, "CI upper": hi,
                          "P value": exact_mcnemar(improved, worsened), "Test": "Exact McNemar",
                          "Trials": None, "Discordant cases": improved + worsened,
                          "Full cohort difference": None, "Full cohort CI lower": None,
                          "Full cohort CI upper": None, "Full cohort Holm P": None})
    holm(contrasts)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv("framework_scores.csv", summary)
    write_csv("paired_contrasts.csv", contrasts)
    write_csv("case_selection.csv", case_rows)
    provenance = {
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (PREDICTIONS, AUDIT)},
        "full_fold_sizes": dict(Counter(fold.values())),
        "retained_fold_sizes": dict(Counter(fold[i] for i in keep)),
        "excluded": len(ids) - len(keep),
        "seed": SEED, "bootstrap_resamples": N_BOOT, "monte_carlo_swaps": N_PERM,
        "aggregation": "Micro joint F1 within each original fold, then equal mean across folds.",
        "bootstrap": "Paired case resampling within original folds; pointwise percentile intervals.",
        "multiplicity": "Holm within the three internal contrasts, separately per endpoint.",
        "checks": "Exact text and eligible folds checked against case audit; case counts checked against saved metrics; full joint F1 reproduced.",
        "scope": "Saved predictions only.",
    }
    (OUT / "analysis_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"provenance": provenance, "scores": summary, "contrasts": contrasts}, indent=2))


if __name__ == "__main__":
    main()
