"""Paired inference and label-stratified metrics from saved predictions."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/paired_statistics"
SOURCE = ROOT / "outputs/rag_evaluation_full/predictions/predictions.csv"
SEED = 20260920
N_BOOT = 10000
N_PERM = 100000
CERTAINTIES = ("present", "suspected", "uncertain")
METHODS = {"A_zero_shot": "Zero-shot", "B_nearest_neighbor": "Nearest-neighbor",
           "C_random_case_rag": "Random-case RAG", "D_similarity_rag": "Similarity-based RAG"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def labels(value):
    return {s.strip() for s in value.split(";") if s.strip()}


def divide(num, den):
    return np.divide(num, den, out=np.zeros_like(np.asarray(num), dtype=float), where=np.asarray(den) != 0)


def prf(counts):
    tp, fp, fn = np.moveaxis(np.asarray(counts), -1, 0)
    return np.stack((divide(tp, tp + fp), divide(tp, tp + fn), divide(2 * tp, 2 * tp + fp + fn)), axis=-1)


def interval(values):
    return [float(v) for v in np.quantile(values, [.025, .975])]


def exact_mcnemar(improved, worsened):
    n = improved + worsened
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(improved, worsened) + 1)) / 2 ** n)


def holm(rows):
    families = defaultdict(list)
    for r in rows:
        if r["P value"] is not None:
            families[(r["Analysis"], r["Metric"])].append(r)
    for group in families.values():
        ordered = sorted(group, key=lambda r: r["P value"])
        running = 0.0
        for i, row in enumerate(ordered):
            running = max(running, min(1., row["P value"] * (len(group) - i)))
            row["Holm P"] = running
            row["Family size"] = len(group)


def permutation_p(a, b, folds, rng):
    changed = np.any(a != b, axis=1)
    m = int(changed.sum())
    observed = float(np.mean([prf(a[ix].sum(0))[2] - prf(b[ix].sum(0))[2] for ix in folds]))
    if m == 0:
        return 1., "Exact paired label swap", 1, 0
    delta = (a - b)[changed]
    subset_folds = [ix[changed] for ix in folds]
    base_a, base_b = [a[ix].sum(0) for ix in folds], [b[ix].sum(0) for ix in folds]
    exact = m <= 16
    total = 2 ** m if exact else N_PERM
    extreme = 0
    for start in range(0, total, 4000):
        size = min(4000, total - start)
        if exact:
            numbers = np.arange(start, start + size, dtype=np.uint64)
            swaps = ((numbers[:, None] >> np.arange(m, dtype=np.uint64)) & 1).astype(float)
        else:
            swaps = rng.integers(0, 2, size=(size, m), dtype=np.int8).astype(float)
        difference = np.zeros(size)
        for mask, aa, bb in zip(subset_folds, base_a, base_b):
            shift = swaps[:, mask] @ delta[mask]
            first, second = bb + shift, aa - shift
            difference += prf(first)[:, 2] - prf(second)[:, 2]
        difference /= len(folds)
        extreme += int(np.count_nonzero(np.abs(difference) >= abs(observed) - 1e-12))
    p = extreme / total if exact else (extreme + 1) / (total + 1)
    return p, "Exact paired label swap" if exact else "Monte Carlo paired label swap", total, m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = read_csv(SOURCE)
    groups, truth = defaultdict(list), {}
    for row in records:
        key = tuple(row[k] for k in ("validation_split", "method", "model", "mode"))
        groups[key].append(row)
        case = (row["validation_split"], row["case_id"])
        gold = (labels(row["gold_categories"]), labels(row["gold_pairs"]), row["fold"])
        assert truth.setdefault(case, gold) == gold
    assert len(records) == 12600 and len(groups) == 50 and len(truth) == 504
    rng = np.random.default_rng(SEED)
    contexts = {}
    for split in ("internal_5fold", "external_holdout"):
        ids = sorted(c for s, c in truth if s == split)
        folds = [np.array([truth[(split, c)][2] == f for c in ids]) for f in sorted({truth[(split, c)][2] for c in ids})]
        w = np.zeros((N_BOOT, len(ids)))
        case_weights = np.zeros(len(ids))
        for mask in folds:
            n = int(mask.sum())
            w[:, mask] = rng.multinomial(n, np.full(n, 1/n), N_BOOT)
            case_weights[mask] = 1 / (n * len(folds))
        contexts[split] = dict(ids=ids, folds=folds, weights=w, case_weights=case_weights)

    details, overall, confusion, saved = [], [], [], {}
    for key, rows in sorted(groups.items()):
        split, method, model, mode = key
        ctx = contexts[split]
        by_id = {r["case_id"]: r for r in rows}
        rows = [by_id[i] for i in ctx["ids"]]
        n = len(rows)
        assert len(by_id) == len(ctx["ids"])
        counts = np.zeros((n, 2, 3))
        exact = np.zeros((n, 2))
        certainty = np.zeros((n, 3, 3))
        cer_case_support = np.zeros((n, 3))
        conf = Counter()
        for i, row in enumerate(rows):
            gs = (labels(row["gold_categories"]), labels(row["gold_pairs"]))
            ps = (labels(row["pred_categories"]), labels(row["pred_pairs"]))
            for j, (g, p) in enumerate(zip(gs, ps)):
                counts[i, j] = len(g & p), len(p - g), len(g - p)
                exact[i, j] = g == p
            for j, label in enumerate(CERTAINTIES):
                g = {x for x in gs[1] if x.endswith("|" + label)}
                p = {x for x in ps[1] if x.endswith("|" + label)}
                certainty[i, j] = len(g & p), len(p - g), len(g - p)
                cer_case_support[i, j] = bool(g)
            gm = dict(x.split("|") for x in gs[1])
            pm = dict(x.split("|") for x in ps[1])
            assert len(gm) == len(gs[1]) and len(pm) == len(ps[1])
            for c in gm.keys() & pm.keys():
                conf[(gm[c], pm[c])] += 1
        assert np.array_equal(certainty.sum(1), counts[:, 1])
        samples = prf(counts)
        micro, boot_micro = np.zeros((2, 3)), np.zeros((N_BOOT, 2, 3))
        for mask in ctx["folds"]:
            micro += prf(counts[mask].sum(0)) / len(ctx["folds"])
            boot_counts = (ctx["weights"][:, mask] @ counts[mask].reshape(mask.sum(), 6)).reshape(N_BOOT, 2, 3)
            boot_micro += prf(boot_counts) / len(ctx["folds"])
        sample_mean = np.einsum("n,ntm->tm", ctx["case_weights"], samples)
        boot_sample = ((ctx["weights"] * ctx["case_weights"]) @ samples.reshape(n, 6)).reshape(N_BOOT, 2, 3)
        exact_mean = ctx["case_weights"] @ exact
        boot_exact = (ctx["weights"] * ctx["case_weights"]) @ exact
        meta = {"Cohort": "Internal" if split == "internal_5fold" else "External", "Framework": METHODS[method],
                "Model": model.split("/")[-1] if model != "none" else "BAAI/bge-m3", "Mode": mode if mode != "none" else "Top-1",
                "Cases": n, "Format failures": sum(r["error_code"] == "ERR-FMT" for r in rows)}
        for j, task in enumerate(("Category", "Joint")):
            for aggregation, point, boots in (("Micro", micro, boot_micro), ("Case mean", sample_mean, boot_sample)):
                for k, metric in enumerate(("Precision", "Recall", "F1")):
                    lo, hi = interval(boots[:, j, k])
                    overall.append({**meta, "Task": task, "Metric": metric, "Aggregation": aggregation,
                                    "Estimate": float(point[j, k]), "CI lower": lo, "CI upper": hi,
                                    "Cohort aggregation": "Mean of five folds" if split == "internal_5fold" else "Whole cohort"})
            lo, hi = interval(boot_exact[:, j])
            overall.append({**meta, "Task": task, "Metric": "Exact accuracy", "Aggregation": "Case mean",
                            "Estimate": float(exact_mean[j]), "CI lower": lo, "CI upper": hi,
                            "Cohort aggregation": "Mean of five folds" if split == "internal_5fold" else "Whole cohort"})
        total = certainty.sum(0)
        bt = (ctx["weights"] @ certainty.reshape(n, 9)).reshape(N_BOOT, 3, 3)
        boot_prf = prf(bt)
        for j, label in enumerate(CERTAINTIES):
            tp, fp, fn = map(int, total[j])
            support = int(cer_case_support[:, j].sum())
            item = {**meta, "Certainty": label, "Gold positive cases": support, "Gold pairs": tp + fn,
                    "Predicted pairs": tp + fp, "TP": tp, "FP": fp, "FN": fn}
            for k, metric in enumerate(("Precision", "Recall", "F1")):
                estimate = float(prf(total[j])[k]) if support > 0 else None
                if k == 0 and tp + fp == 0:
                    estimate = None
                lo, hi = interval(boot_prf[:, j, k]) if support >= 10 and estimate is not None else (None, None)
                item[metric], item[metric + " CI lower"], item[metric + " CI upper"] = estimate, lo, hi
            item["Interpretation"] = "No gold pairs; not estimable" if support == 0 else "Descriptive only; n < 10" if support < 10 else "Conditional case-bootstrap CI"
            details.append(item)
        for gold in CERTAINTIES:
            for pred in CERTAINTIES:
                confusion.append({**meta, "Gold certainty": gold, "Predicted certainty": pred,
                                  "Count": conf[(gold, pred)], "Shared gold pairs": sum(v for (g, p), v in conf.items() if g == gold)})
        saved[key] = dict(counts=counts, exact=exact, micro=micro, boot_micro=boot_micro,
                          exact_mean=exact_mean, boot_exact=boot_exact, meta=meta)
        print(f"Summarized {split} {method} {model} {mode}", flush=True)

    pairs = []
    def compare(analysis, akey, bkey):
        a, b = saved[akey], saved[bkey]
        ctx = contexts[akey[0]]
        name = f"{METHODS[akey[1]]} vs {METHODS[bkey[1]]}" if analysis == "Qwen3.5-9B fast" else "Thinking vs fast"
        base = {"Analysis": analysis, "Cohort": a["meta"]["Cohort"], "Cases": len(ctx["ids"]),
                "Model": a["meta"]["Model"], "Framework A": METHODS[akey[1]], "Mode A": akey[3],
                "Framework B": METHODS[bkey[1]], "Mode B": bkey[3], "Comparison": name}
        improved = int(((a["exact"][:, 1] == 1) & (b["exact"][:, 1] == 0)).sum())
        worsened = int(((a["exact"][:, 1] == 0) & (b["exact"][:, 1] == 1)).sum())
        for j, task in enumerate(("Category", "Joint")):
            lo, hi = interval(a["boot_micro"][:, j, 2] - b["boot_micro"][:, j, 2])
            p, test, resamples, changed = permutation_p(a["counts"][:, j], b["counts"][:, j], ctx["folds"], rng) if task == "Joint" else (None, "Descriptive paired CI", None, None)
            pairs.append({**base, "Metric": f"Micro {task.lower()} F1", "Estimate A": float(a["micro"][j, 2]),
                          "Estimate B": float(b["micro"][j, 2]), "Difference A minus B": float(a["micro"][j, 2] - b["micro"][j, 2]),
                          "CI lower": lo, "CI upper": hi, "P value": p, "Holm P": None, "Family size": None,
                          "Test": test, "Permutations": resamples, "Cases with different counts": changed,
                          "B wrong A correct": None, "B correct A wrong": None})
        pooled_boot_difference = ctx["weights"] @ (a["exact"][:, 1] - b["exact"][:, 1]) / len(ctx["ids"])
        lo, hi = interval(pooled_boot_difference)
        pooled_a, pooled_b = float(a["exact"][:, 1].mean()), float(b["exact"][:, 1].mean())
        pairs.append({**base, "Metric": "Joint exact accuracy", "Estimate A": pooled_a,
                      "Estimate B": pooled_b, "Difference A minus B": pooled_a - pooled_b,
                      "CI lower": lo, "CI upper": hi, "P value": exact_mcnemar(improved, worsened), "Holm P": None,
                      "Family size": None, "Test": "Exact McNemar; pooled cases", "Permutations": None,
                      "Cases with different counts": None, "B wrong A correct": improved, "B correct A wrong": worsened})
        print(f"Compared {analysis} {akey[0]} {name} {akey[2]}", flush=True)

    for split in contexts:
        for a, b in (("D_similarity_rag", "A_zero_shot"), ("C_random_case_rag", "A_zero_shot"), ("D_similarity_rag", "C_random_case_rag")):
            compare("Qwen3.5-9B fast", (split, a, "Qwen/Qwen3.5-9B", "fast"), (split, b, "Qwen/Qwen3.5-9B", "fast"))
        for method in ("A_zero_shot", "C_random_case_rag", "D_similarity_rag"):
            for model in sorted({k[2] for k in groups if k[1] == method}):
                compare("Exploratory modes", (split, method, model, "thinking"), (split, method, model, "fast"))
    holm(pairs)

    framework = []
    for split in contexts:
        for method in METHODS:
            items = [v for k, v in saved.items() if k[0] == split and k[1] == method]
            for j, task in enumerate(("Category", "Joint")):
                point = np.mean([v["micro"][j, 2] for v in items])
                boots = np.mean([v["boot_micro"][:, j, 2] for v in items], axis=0)
                lo, hi = interval(boots)
                framework.append({"Cohort": "Internal" if split == "internal_5fold" else "External", "Framework": METHODS[method],
                                  "Cases": len(contexts[split]["ids"]), "Configurations": len(items), "Metric": f"Mean micro {task.lower()} F1",
                                  "Estimate": float(point), "CI lower": lo, "CI upper": hi,
                                  "Interpretation": "Descriptive mean over fixed configurations; not between-model variability"})

    workbook = load_workbook(ROOT / "outputs/analysis_inputs/appendix1.xlsx", read_only=True, data_only=True)
    supports = []
    for sheet, split in zip(workbook.worksheets[:2], contexts):
        original = Counter()
        for row in list(sheet.values)[1:]:
            original.update(x["certainty"] for x in json.loads(row[2])["abnormalities"])
        for label in CERTAINTIES:
            cases = [v for (s, i), v in truth.items() if s == split]
            supports.append({"Cohort": "Internal" if split == "internal_5fold" else "External", "Certainty": label,
                             "Cases": len(cases), "Original abnormality entries": original[label],
                             "Evaluated gold pairs": sum(p.endswith("|" + label) for v in cases for p in v[1]),
                             "Gold positive cases": sum(any(p.endswith("|" + label) for p in v[1]) for v in cases)})
    assert sum(s["Original abnormality entries"] for s in supports) == 673
    assert sum(s["Evaluated gold pairs"] for s in supports) == 627
    assert sum(s["Original abnormality entries"] for s in supports if s["Certainty"] == "uncertain") == 6
    assert sum(s["Evaluated gold pairs"] for s in supports if s["Certainty"] == "uncertain") == 5

    for split, filename in (("internal_5fold", "internal_5fold_mean_sd.csv"), ("external_holdout", "external_holdout_summary.csv")):
        original = read_csv(ROOT / "outputs/rag_evaluation_full/metrics" / filename)
        suffix = "_across_folds_mean" if split == "internal_5fold" else ""
        for row in original:
            v = saved[(split, row["method"], row["model"], row["mode"])]
            assert abs(v["micro"][1, 2] - float(row["micro_joint_f1" + suffix])) < 1e-12
            assert abs(v["exact_mean"][1] - float(row["mean_joint_exact_match" + suffix])) < 1e-12
    payload = {"overall": overall, "pairs": pairs, "certainty": details, "certainty_confusion": confusion,
               "certainty_support": supports, "framework": framework,
               "configuration": {"seed": SEED, "bootstrap_resamples": N_BOOT, "permutations": N_PERM,
                                 "exact_swap_max_informative_cases": 16, "prediction_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                                 "numpy_version": np.__version__, "new_api_calls": 0}}
    (OUT / "analysis.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    for name in ("overall", "pairs", "certainty", "certainty_confusion", "certainty_support", "framework"):
        with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(payload[name][0]))
            writer.writeheader()
            writer.writerows(payload[name])
    print("Completed paired statistical analysis and original-score verification.", flush=True)


if __name__ == "__main__":
    main()
