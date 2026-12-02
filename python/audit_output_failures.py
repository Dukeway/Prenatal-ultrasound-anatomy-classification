"""Audit saved final outputs without contacting the model service."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/output_failure_audit"
SOURCE = ROOT / "outputs/rag_evaluation_full/predictions/predictions.csv"
from run_ultrasound_rag_evaluation import extract_json_object, normalize_prediction_json
METHODS = {"A_zero_shot": "Zero-shot", "C_random_case_rag": "Random-case RAG", "D_similarity_rag": "Similarity-based RAG"}


def open_json_structure(value):
    stack, quoted, escaped = [], False, False
    for ch in value:
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack or stack.pop() != {"}": "{", "]": "["}[ch]:
                return False
    return value.lstrip().startswith("{") and bool(stack or quoted)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows = [r for r in rows if r["method"] != "B_nearest_neighbor"]
    assert len(rows) == 12096
    keys = [(r["validation_split"], r["method"], r["model"], r["mode"], r["case_id"]) for r in rows]
    assert len(keys) == len(set(keys))
    details, groups = [], defaultdict(list)
    for r in rows:
        raw = r["raw_output"]
        obj, parse_error = extract_json_object(raw)
        if r["error_code"] == "ERR-OTH":
            subtype = "Final request failure"
        elif obj is None:
            subtype = "Empty final content" if not raw.strip() else "Incomplete JSON structure" if open_json_structure(raw) else "Other JSON parse failure"
        else:
            _, categories, pairs, invalid = normalize_prediction_json(obj)
            subtype = "Invalid allowed label or schema" if invalid else "Valid structured output"
            if invalid:
                parse_error = "Valid JSON, but one or more items fail the original allowed-label/schema checks"
        if r["error_code"] != "ERR-OTH":
            assert (subtype != "Valid structured output") == (r["error_code"] == "ERR-FMT"), (r["case_id"], subtype)
        r["subtype"] = subtype
        cohort = "Internal" if r["validation_split"] == "internal_5fold" else "External"
        model = r["model"].split("/")[-1]
        for scope, framework in (("Combined", "All LLM frameworks"), (cohort, "All LLM frameworks"), (cohort, METHODS.get(r["method"], r["method"]))):
            groups[(scope, model, r["mode"], framework)].append(r)
        if r["error_code"] in {"ERR-FMT", "ERR-OTH"}:
            details.append({"Cohort": cohort, "Model": model, "Mode": r["mode"], "Framework": METHODS.get(r["method"], r["method"]),
                            "Case ID": r["case_id"], "Fold": r["fold"], "Error code": r["error_code"],
                            "Output subtype": subtype, "Raw output characters": len(raw), "Parser detail": parse_error,
                            "Retained predicted pairs": r["pred_pairs"],
                            "Confirmed token truncation": "Not ascertainable", "Provider finish reason": "Not saved"})
    summary = []
    for (cohort, model, mode, framework), g in sorted(groups.items()):
        c = Counter(r["error_code"] for r in g)
        s = Counter(r["subtype"] for r in g)
        n = len(g)
        summary.append({"Cohort": cohort, "Model": model, "Mode": mode, "Framework": framework,
                        "Unique cases": len({r["case_id"] for r in g}), "Evaluated outputs": n,
                        "ERR-FMT count": c["ERR-FMT"], "ERR-FMT rate": c["ERR-FMT"] / n,
                        "Empty final content": s["Empty final content"], "Empty content rate": s["Empty final content"] / n,
                        "Incomplete JSON structure": s["Incomplete JSON structure"], "Incomplete JSON rate": s["Incomplete JSON structure"] / n,
                        "Invalid label or schema": s["Invalid allowed label or schema"],
                        "Other JSON parse failure": s["Other JSON parse failure"],
                        "JSON extraction failures": sum(s[x] for x in ("Empty final content", "Incomplete JSON structure", "Other JSON parse failure")),
                        "JSON extraction failure rate": sum(s[x] for x in ("Empty final content", "Incomplete JSON structure", "Other JSON parse failure")) / n,
                        "ERR-OTH final records": c["ERR-OTH"], "ERR-ANA count": c["ERR-ANA"], "ERR-CER count": c["ERR-CER"],
                        "No error code": c[""], "Confirmed truncation rate": "Not ascertainable"})
    assert len(details) == 936
    assert all(not r["Retained predicted pairs"] for r in details)
    for r in summary:
        assert r["ERR-FMT count"] + r["ERR-OTH final records"] + r["ERR-ANA count"] + r["ERR-CER count"] + r["No error code"] == r["Evaluated outputs"]
    for name, records in (("mode_failure_summary", summary), ("format_failure_records", details)):
        with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps({"combined": [r for r in summary if r["Cohort"] == "Combined"],
                      "subtypes": Counter(r["Output subtype"] for r in details), }, indent=2))


if __name__ == "__main__":
    main()
