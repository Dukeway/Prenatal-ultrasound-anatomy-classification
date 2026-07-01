#!/usr/bin/env python
"""
Prenatal ultrasound anatomy-classification evaluation pipeline.

This script implements the four-framework evaluation described in the study
protocol sections 2.5-2.10:

  A. Zero-shot prompting
  B. Nearest-neighbor baseline
  C. Random-case RAG
  D. Similarity-based hybrid RAG

The default `dry-run` mode does not call any API. It validates data loading,
prompt rendering, fold construction, JSON parsing, and metric calculations.
After the SiliconFlow API key is provided, run with `--mode api`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
from openpyxl import load_workbook


# ---------------------------------------------------------------------------
# Study configuration
# ---------------------------------------------------------------------------

ALLOWED_CATEGORIES = {
    "central_nervous_system",
    "craniofacial_and_neck",
    "cardiovascular_system",
    "thoracic_and_respiratory_system",
    "gastrointestinal_and_abdominal_wall",
    "urinary_and_genital_system",
    "musculoskeletal_and_limb_system",
    "placenta_and_umbilical_cord",
    "amniotic_fluid",
    "fetal_growth_and_biometry",
    "hydrops",
    "other_or_uncertain_location",
}

ALLOWED_CERTAINTY = {"present", "suspected", "uncertain"}
CERTAINTY_PRIORITY = {"present": 3, "suspected": 2, "uncertain": 1}

CHAT_MODELS = [
    "deepseek-ai/DeepSeek-V4-Flash",
    "Qwen/Qwen3.6-35B-A3B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3.5-9B",
]

EMBEDDING_MODEL = "BAAI/bge-m3"

CHAT_PARAMS = {
    "temperature": 0.1,
    "top_p": 0.9,
    "max_tokens": 2048,
    "response_format": {"type": "json_object"},
}

# SiliconFlow thinking controls can differ by model/version. These are kept
# deliberately easy to edit after the exact API behavior is confirmed.
MODE_EXTRA_BODY = {
    "fast": {"enable_thinking": False},
    "thinking": {"enable_thinking": True},
}

TOP_K = 3
SEMANTIC_WEIGHT = 0.8
BM25_WEIGHT = 0.2
SIMILARITY_THRESHOLD = 0.6
DEFAULT_SEED = int(os.getenv("EVAL_RANDOM_SEED", "20260621"))


PROMPT_TEMPLATE = """You are an assistant for structured prenatal diagnosis and fetal ultrasound report classification. Your task is to extract all definite, suspected, or uncertain abnormal findings from a prenatal fetal ultrasound anomaly report, and assign each extracted abnormal finding to one mutually exclusive anatomical or ultrasound-finding category and one certainty label.

Follow the rules strictly.

1. Output format

Return valid JSON only. Do not output explanations, comments, Markdown, code fences, or any additional text.

Use the following JSON structure:
{
  "abnormalities": [
    {
      "id": 1,
      "original_text": "",
      "anatomical_category": "",
      "certainty": ""
    }
  ]
}

Field definitions:
1. "abnormalities": a list of extracted abnormal findings. Each abnormal finding should be a separate object.
2. "id": consecutive integer ID starting from 1.
3. "original_text": the abnormal phrase extracted from the original report. Preserve the original wording as much as possible. Do not expand or rewrite it unnecessarily.
4. "anatomical_category": must be selected from the allowed categories below.
5. "certainty": must be one of present, suspected, or uncertain.

If no abnormal, suspected, or uncertain abnormality-related finding is present in the report, return:
{
  "abnormalities": []
}

2. Allowed anatomical_category values

Each abnormal phrase must be assigned to exactly one most appropriate category. Do not output categories outside this list.

1. central_nervous_system
Central nervous system. Includes ventriculomegaly, choroid plexus cyst, absent cavum septi pellucidi, enlarged cisterna magna, Dandy-Walker malformation, agenesis or dysgenesis of the corpus callosum, anencephaly, encephalocele, meningoencephalocele, open spina bifida, and other neural tube defects.

2. craniofacial_and_neck
Craniofacial and neck region. Includes increased NT, increased NF, absent or hypoplastic nasal bone, unclear nasal bone visualization, orbital abnormalities, cleft lip, cleft palate, cyclopia, micrognathia, cystic hygroma, and neck masses.

3. cardiovascular_system
Cardiovascular system. Includes four-chamber view asymmetry, ventricular septal defect, echogenic intracardiac focus, outflow tract abnormality, tetralogy of Fallot, transposition of the great arteries, abnormal three-vessel view, dextrocardia, abnormal cardiac position, and pericardial effusion.

4. thoracic_and_respiratory_system
Thoracic and respiratory system. Includes pleural effusion, congenital pulmonary airway malformation, pulmonary sequestration, diaphragmatic hernia, thoracic mass, and lung mass.

5. gastrointestinal_and_abdominal_wall
Gastrointestinal system and abdominal wall. Includes absent stomach bubble, small stomach bubble, echogenic bowel, bowel dilatation, gastroschisis, omphalocele, liver mass, and biliary abnormality.

6. urinary_and_genital_system
Urinary and genital system. Includes renal pelvic dilatation, hydronephrosis, polycystic kidney, renal agenesis, solitary kidney, enlarged or abnormal bladder, and genital abnormality.

7. musculoskeletal_and_limb_system
Musculoskeletal and limb system. Includes scoliosis, vertebral abnormality, rib abnormality, limb absence, short femur, short humerus, polydactyly, syndactyly, clubfoot, osteogenesis imperfecta, and skeletal dysplasia. Neural tube defects should not be assigned to this category; they should be assigned to central_nervous_system.

8. placenta_and_umbilical_cord
Placenta and umbilical cord. Includes placenta previa, low-lying placenta, abnormal placental adherence, placenta accreta spectrum, placental mass, chorioangioma, single umbilical artery, umbilical cord cyst, abnormal cord insertion, and nuchal cord.

9. amniotic_fluid
Amniotic fluid. Includes polyhydramnios, oligohydramnios, abnormal amniotic fluid index, and abnormal deepest vertical pocket.

10. fetal_growth_and_biometry
Fetal growth and biometry. Includes fetal growth restriction, overall small fetus, overall large fetus, and generalized deviation of multiple fetal biometric parameters. Isolated short femur or short humerus should be assigned to musculoskeletal_and_limb_system, not to this category.

11. hydrops
Fetal hydrops. Use this category only when the report explicitly describes fetal hydrops, non-immune hydrops, generalized fetal edema, or a hydrops-related multisystem presentation that cannot be separated into specific systems. Do not use hydrops for ordinary multiple-system anomalies; instead, extract and classify each involved system separately.

12. other_or_uncertain_location
Other or uncertain location. Use this category only when no specific anatomical source can be determined from the text, such as reports that only state "multiple malformations" or "possible syndrome" without listing specific findings, or when the information is severely insufficient. If a finding can be assigned to any specific system, even with uncertain certainty, use the specific system instead of this category.

3. Certainty rules

present
A definite abnormal finding. The report clearly states that an abnormality is present, such as "increased NT", "ventricular septal defect", "left renal pelvic dilatation", or "polyhydramnios".

suspected
A suspected abnormal finding. The report uses wording such as "suspected", "possible", "consider", "cannot exclude", or "to be ruled out", indicating that an abnormality may be present but is not definitively diagnosed. Examples include "suspected nasal bone hypoplasia", "cannot exclude ventricular septal defect", or "possible cardiac anomaly".

uncertain
Uncertain or limited visualization. The report indicates that fetal position, imaging plane, visualization condition, or insufficient information prevents a clear judgment. Examples include "nasal bone not clearly visualized", "four-chamber view poorly visualized", "spine not clearly visualized", or "suboptimal visualization due to fetal position".
Important: uncertain is not the same as suspected. suspected means the clinician suspects that an abnormality may exist; uncertain means the report cannot determine whether the abnormality exists due to limited visualization or insufficient information.

4. Special rules

Do not extract negated normal findings as abnormalities. For example, "no obvious cardiac structural abnormality", "NT not increased", and "normal amniotic fluid volume" should not be included in abnormalities.

If multiple abnormal findings are present in the same report, extract each finding separately. Do not output only a single summary category.

Each abnormal phrase must be assigned to exactly one anatomical_category. If a report involves multiple systems, output multiple abnormality objects rather than forcing a single primary system.

Neural tube defects should be assigned to central_nervous_system. Non-neural-tube spinal, skeletal, or limb morphological abnormalities should be assigned to musculoskeletal_and_limb_system.

Overall fetal growth abnormalities should be assigned to fetal_growth_and_biometry. Isolated long-bone shortening should be assigned to musculoskeletal_and_limb_system.

Placenta, umbilical cord, amniotic fluid, and fetal growth abnormalities are retained as practical extended categories in this task, although they are not strictly fetal anatomical systems.

If similar annotated cases are provided, use them as references only. The final classification must be based on the target report text. Do not mechanically copy labels from retrieved cases.

Similar annotated cases should not contain case IDs, patient IDs, sample IDs, or any identity-like identifiers. Use only the abnormal report text and expert annotations as references.

5. Input

Similar annotated cases:
{{retrieved_cases}}

Target report:
{{report_text}}

6. Output

Return valid JSON only.
"""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class CaseRecord:
    case_id: str
    split: str
    raw_text: str
    annotation_json: dict[str, Any]
    anatomical_categories: set[str]
    category_certainty_pairs: set[str]
    abnormality_count: int


@dataclass
class PredictionRecord:
    validation_split: str
    fold: str
    method: str
    model: str
    mode: str
    case_id: str
    raw_text: str
    gold_categories: str
    gold_pairs: str
    pred_categories: str
    pred_pairs: str
    prediction_json: str
    raw_output: str
    error_code: str
    retrieved_case_ids: str
    retrieved_scores: str


# ---------------------------------------------------------------------------
# Environment and paths
# ---------------------------------------------------------------------------


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def find_workbook(root: Path, workbook_arg: str | None = None) -> Path:
    if workbook_arg:
        workbook_path = Path(workbook_arg)
        if not workbook_path.is_absolute():
            workbook_path = root / workbook_path
        if not workbook_path.exists():
            raise FileNotFoundError(f"Workbook not found: {workbook_path}")
        return workbook_path

    env_workbook = os.getenv("EVAL_WORKBOOK", "").strip()
    if env_workbook:
        return find_workbook(root, env_workbook)

    search_dirs = [root / "data", root]
    candidates: list[Path] = []
    for search_dir in search_dirs:
        if search_dir.exists():
            candidates.extend(
                p
                for p in search_dir.glob("*.xlsx")
                if not p.name.startswith("~$") and not p.name.startswith("Supplementary")
            )
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one annotation workbook in data/ or the project root; found {len(candidates)}: "
            f"{[p.name for p in candidates]}"
        )
    return candidates[0]


def ensure_output_dirs(output_dir: Path) -> dict[str, Path]:
    paths = {
        "root": output_dir,
        "raw": output_dir / "raw_outputs",
        "predictions": output_dir / "predictions",
        "metrics": output_dir / "metrics",
        "embeddings": output_dir / "cache" / "embeddings",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


# ---------------------------------------------------------------------------
# Excel loading and label normalization
# ---------------------------------------------------------------------------


def parse_label_set(value: Any) -> set[str]:
    if value is None:
        return set()
    text = str(value).strip()
    if not text:
        return set()
    return {part.strip() for part in text.split(";") if part.strip()}


def stable_pair_map(pairs: Iterable[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in pairs:
        if "|" not in pair:
            continue
        cat, certainty = pair.split("|", 1)
        cat = cat.strip()
        certainty = certainty.strip()
        if cat not in ALLOWED_CATEGORIES or certainty not in ALLOWED_CERTAINTY:
            continue
        old = out.get(cat)
        if old is None or CERTAINTY_PRIORITY[certainty] > CERTAINTY_PRIORITY[old]:
            out[cat] = certainty
    return out


def normalize_prediction_json(obj: Any) -> tuple[dict[str, Any], set[str], set[str], str]:
    if not isinstance(obj, dict):
        return {"abnormalities": []}, set(), set(), "ERR-FMT"
    abnormalities = obj.get("abnormalities", [])
    if abnormalities is None:
        abnormalities = []
    if not isinstance(abnormalities, list):
        return {"abnormalities": []}, set(), set(), "ERR-FMT"

    cleaned = []
    error = ""
    pair_by_category: dict[str, str] = {}
    for idx, item in enumerate(abnormalities, start=1):
        if not isinstance(item, dict):
            error = "ERR-FMT"
            continue
        category = str(item.get("anatomical_category", "")).strip()
        certainty = str(item.get("certainty", "")).strip()
        if category not in ALLOWED_CATEGORIES or certainty not in ALLOWED_CERTAINTY:
            error = "ERR-FMT"
            continue
        original_text = str(item.get("original_text", "")).strip()
        cleaned.append(
            {
                "id": len(cleaned) + 1,
                "original_text": original_text,
                "anatomical_category": category,
                "certainty": certainty,
            }
        )
        old = pair_by_category.get(category)
        if old is None or CERTAINTY_PRIORITY[certainty] > CERTAINTY_PRIORITY[old]:
            pair_by_category[category] = certainty
    categories = set(pair_by_category)
    pairs = {f"{cat}|{certainty}" for cat, certainty in pair_by_category.items()}
    return {"abnormalities": cleaned}, categories, pairs, error


def load_sheet(ws: Any, split: str) -> list[CaseRecord]:
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []
    headers = [str(x).strip() if x is not None else "" for x in rows[0]]
    index = {h: i for i, h in enumerate(headers)}
    required = [
        "case_id",
        "raw_text",
        "annotation_json",
        "anatomical_categories",
        "category_certainty_pairs",
        "abnormality_count",
    ]
    missing = [h for h in required if h not in index]
    if missing:
        raise ValueError(f"Missing required columns in {ws.title}: {missing}")

    records: list[CaseRecord] = []
    for row in rows[1:]:
        if not row or row[index["case_id"]] is None:
            continue
        case_id = str(row[index["case_id"]]).strip()
        raw_text = str(row[index["raw_text"]] or "").strip()
        annotation_text = str(row[index["annotation_json"]] or "").strip()
        try:
            annotation_json = json.loads(annotation_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid expert annotation_json for {case_id}: {exc}") from exc
        _, json_categories, json_pairs, error = normalize_prediction_json(annotation_json)
        if error:
            raise ValueError(f"Expert annotation_json has invalid labels for {case_id}: {error}")

        sheet_categories = parse_label_set(row[index["anatomical_categories"]])
        sheet_pairs = parse_label_set(row[index["category_certainty_pairs"]])
        categories = sheet_categories or json_categories
        pairs = sheet_pairs or json_pairs
        abnormality_count = int(row[index["abnormality_count"]] or len(annotation_json.get("abnormalities", [])))
        records.append(
            CaseRecord(
                case_id=case_id,
                split=split,
                raw_text=raw_text,
                annotation_json=annotation_json,
                anatomical_categories=categories,
                category_certainty_pairs=pairs,
                abnormality_count=abnormality_count,
            )
        )
    return records


def load_dataset(workbook_path: Path) -> tuple[list[CaseRecord], list[CaseRecord]]:
    wb = load_workbook(workbook_path, read_only=True, data_only=True)
    if len(wb.worksheets) < 2:
        raise ValueError("Workbook must contain internal and external annotation sheets.")
    internal = load_sheet(wb.worksheets[0], "internal")
    external = load_sheet(wb.worksheets[1], "external")
    return internal, external


# ---------------------------------------------------------------------------
# Prompt rendering and JSON parsing
# ---------------------------------------------------------------------------


def render_retrieved_cases(cases_with_scores: list[tuple[CaseRecord, float]]) -> str:
    if not cases_with_scores:
        return "None."
    chunks = []
    for rank, (case, score) in enumerate(cases_with_scores, start=1):
        safe_label = json.dumps(case.annotation_json, ensure_ascii=False, separators=(",", ":"))
        chunks.append(
            "\n".join(
                [
                    f"Case {rank}",
                    f"Similarity score: {score:.4f}",
                    f"Abnormal report text: {case.raw_text}",
                    f"Expert label JSON: {safe_label}",
                ]
            )
        )
    return "\n\n".join(chunks)


def render_prompt(report_text: str, retrieved_cases: list[tuple[CaseRecord, float]]) -> str:
    return (
        PROMPT_TEMPLATE.replace("{{retrieved_cases}}", render_retrieved_cases(retrieved_cases))
        .replace("{{report_text}}", report_text)
    )


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str]:
    text = (text or "").strip()
    if not text:
        return None, "empty output"
    try:
        obj = json.loads(text)
        return obj, ""
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None, "no JSON object found"
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate), ""
    except json.JSONDecodeError as exc:
        return None, str(exc)


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------


class SiliconFlowClient:
    def __init__(self, api_key: str, base_url: str, timeout: int = 120, retries: int = 5, min_interval: float = 0.0):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.min_interval = max(0.0, float(min_interval))
        self._request_lock = threading.Lock()
        self._last_request_at = 0.0

    def _pace_request(self) -> None:
        if self.min_interval <= 0:
            return
        with self._request_lock:
            now = time.monotonic()
            wait_for = self.min_interval - (now - self._last_request_at)
            if wait_for > 0:
                time.sleep(wait_for)
            self._last_request_at = time.monotonic()

    def _post_json(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                self._pace_request()
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = response.read().decode("utf-8")
                    return json.loads(body)
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt == self.retries:
                    break
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    time.sleep(5.0 * attempt)
                else:
                    time.sleep(1.5 * attempt)
        raise RuntimeError(f"API request failed after {self.retries} attempts: {last_error}") from last_error

    def chat(self, model: str, prompt: str, mode: str) -> str:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            **CHAT_PARAMS,
            **MODE_EXTRA_BODY.get(mode, {}),
        }
        response = self._post_json("/chat/completions", payload)
        try:
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected chat response shape: {response}") from exc

    def embed(self, texts: list[str], model: str = EMBEDDING_MODEL) -> np.ndarray:
        payload = {"model": model, "input": texts}
        response = self._post_json("/embeddings", payload)
        try:
            rows = sorted(response["data"], key=lambda x: x.get("index", 0))
            vectors = [row["embedding"] for row in rows]
            return np.array(vectors, dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Unexpected embedding response shape: {response}") from exc


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    text = text.lower()
    latin = re.findall(r"[a-z0-9]+", text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    bigrams = [a + b for a, b in zip(cjk, cjk[1:])]
    return latin + cjk + bigrams


class BM25Index:
    def __init__(self, cases: list[CaseRecord]):
        self.cases = cases
        self.docs = [tokenize(c.raw_text) for c in cases]
        self.avgdl = sum(len(doc) for doc in self.docs) / max(len(self.docs), 1)
        self.df: Counter[str] = Counter()
        for doc in self.docs:
            self.df.update(set(doc))
        self.n_docs = len(self.docs)

    def score(self, query: str) -> np.ndarray:
        query_terms = tokenize(query)
        if not query_terms or not self.docs:
            return np.zeros(len(self.docs), dtype=np.float32)
        q_counts = Counter(query_terms)
        scores = np.zeros(len(self.docs), dtype=np.float32)
        k1 = 1.5
        b = 0.75
        for term, qtf in q_counts.items():
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
            for i, doc in enumerate(self.docs):
                tf = doc.count(term)
                if tf == 0:
                    continue
                denom = tf + k1 * (1 - b + b * len(doc) / max(self.avgdl, 1e-6))
                scores[i] += idf * (tf * (k1 + 1) / denom) * min(qtf, 3)
        if scores.max() > 0:
            scores = scores / scores.max()
        return scores


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(matrix, axis=1, keepdims=True)
    denom[denom == 0] = 1
    return matrix / denom


def cache_key(parts: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def embed_cases(
    client: SiliconFlowClient,
    cases: list[CaseRecord],
    cache_dir: Path,
    batch_size: int = 32,
    cache_label: str = "kb",
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key([cache_label, EMBEDDING_MODEL, *[c.case_id + c.raw_text for c in cases]])
    npy_path = cache_dir / f"{key}.npy"
    meta_path = cache_dir / f"{key}.json"
    if npy_path.exists() and meta_path.exists():
        return np.load(npy_path)

    vectors = []
    for start in range(0, len(cases), batch_size):
        batch = cases[start : start + batch_size]
        vectors.append(client.embed([c.raw_text for c in batch]))
    matrix = np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
    np.save(npy_path, matrix)
    meta_path.write_text(
        json.dumps(
            {"model": EMBEDDING_MODEL, "case_ids": [c.case_id for c in cases], "shape": list(matrix.shape)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return matrix


def retrieve_semantic(
    query_vec: np.ndarray,
    kb_vectors: np.ndarray,
    kb_cases: list[CaseRecord],
    top_k: int,
    exclude_case_id: str | None = None,
) -> list[tuple[int, float]]:
    if len(kb_cases) == 0:
        return []
    kb_norm = l2_normalize(kb_vectors)
    q = query_vec.reshape(1, -1)
    q_norm = l2_normalize(q)[0]
    scores = kb_norm @ q_norm
    ranked = np.argsort(-scores)
    out: list[tuple[int, float]] = []
    for idx in ranked:
        case = kb_cases[int(idx)]
        if exclude_case_id and case.case_id == exclude_case_id:
            continue
        out.append((int(idx), float(scores[int(idx)])))
        if len(out) >= top_k:
            break
    return out


def retrieve_hybrid(
    query: CaseRecord,
    query_vec: np.ndarray,
    kb_vectors: np.ndarray,
    kb_cases: list[CaseRecord],
    top_k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
    exclude_case_id: str | None = None,
) -> list[tuple[CaseRecord, float]]:
    if len(kb_cases) == 0:
        return []
    kb_norm = l2_normalize(kb_vectors)
    q_norm = l2_normalize(query_vec.reshape(1, -1))[0]
    semantic = kb_norm @ q_norm
    bm25 = BM25Index(kb_cases).score(query.raw_text)
    hybrid = SEMANTIC_WEIGHT * semantic + BM25_WEIGHT * bm25
    ranked = np.argsort(-hybrid)
    out = []
    for idx in ranked:
        idx = int(idx)
        case = kb_cases[idx]
        if exclude_case_id and case.case_id == exclude_case_id:
            continue
        if float(semantic[idx]) < threshold:
            continue
        out.append((case, float(hybrid[idx])))
        if len(out) >= top_k:
            break
    return out


# ---------------------------------------------------------------------------
# Fold construction
# ---------------------------------------------------------------------------


def make_folds(cases: list[CaseRecord], n_splits: int, seed: int) -> list[list[CaseRecord]]:
    labels = sorted(ALLOWED_CATEGORIES)
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedKFold  # type: ignore

        y = np.array([[1 if label in c.anatomical_categories else 0 for label in labels] for c in cases])
        splitter = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = []
        dummy_x = np.zeros((len(cases), 1))
        for _, test_idx in splitter.split(dummy_x, y):
            folds.append([cases[int(i)] for i in test_idx])
        return folds
    except Exception:
        rng = random.Random(seed)
        sorted_cases = cases[:]
        rng.shuffle(sorted_cases)
        fold_bins: list[list[CaseRecord]] = [[] for _ in range(n_splits)]
        # Greedy class-balanced fallback without external dependencies.
        sorted_cases.sort(key=lambda c: len(c.anatomical_categories), reverse=True)
        fold_counts = [Counter() for _ in range(n_splits)]
        for case in sorted_cases:
            best_i = min(
                range(n_splits),
                key=lambda i: (
                    sum(fold_counts[i][label] for label in case.anatomical_categories),
                    len(fold_bins[i]),
                ),
            )
            fold_bins[best_i].append(case)
            fold_counts[best_i].update(case.anatomical_categories)
        return fold_bins


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def set_metrics(gold: set[str], pred: set[str]) -> dict[str, float]:
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def certainty_accuracy(gold_pairs: set[str], pred_pairs: set[str]) -> tuple[float, int, int]:
    gold_map = stable_pair_map(gold_pairs)
    pred_map = stable_pair_map(pred_pairs)
    shared = sorted(set(gold_map) & set(pred_map))
    if not shared:
        return 0.0, 0, 0
    correct = sum(1 for cat in shared if gold_map[cat] == pred_map[cat])
    return correct / len(shared), correct, len(shared)


def error_code_for(gold_categories: set[str], pred_categories: set[str], gold_pairs: set[str], pred_pairs: set[str], parse_error: str) -> str:
    if parse_error:
        return parse_error
    if gold_categories != pred_categories:
        return "ERR-ANA"
    if stable_pair_map(gold_pairs) != stable_pair_map(pred_pairs):
        return "ERR-CER"
    return ""


def per_case_metric_rows(predictions: list[PredictionRecord]) -> list[dict[str, Any]]:
    rows = []
    for p in predictions:
        gold_categories = parse_label_set(p.gold_categories)
        pred_categories = parse_label_set(p.pred_categories)
        gold_pairs = parse_label_set(p.gold_pairs)
        pred_pairs = parse_label_set(p.pred_pairs)
        cat = set_metrics(gold_categories, pred_categories)
        joint = set_metrics(gold_pairs, pred_pairs)
        cer_acc, cer_correct, cer_den = certainty_accuracy(gold_pairs, pred_pairs)
        row = {
            "validation_split": p.validation_split,
            "fold": p.fold,
            "method": p.method,
            "model": p.model,
            "mode": p.mode,
            "case_id": p.case_id,
            "category_precision": cat["precision"],
            "category_recall": cat["recall"],
            "category_f1": cat["f1"],
            "category_tp": cat["tp"],
            "category_fp": cat["fp"],
            "category_fn": cat["fn"],
            "category_exact_match": int(gold_categories == pred_categories),
            "joint_precision": joint["precision"],
            "joint_recall": joint["recall"],
            "joint_f1": joint["f1"],
            "joint_tp": joint["tp"],
            "joint_fp": joint["fp"],
            "joint_fn": joint["fn"],
            "joint_exact_match": int(gold_pairs == pred_pairs),
            "certainty_accuracy": cer_acc,
            "certainty_correct": cer_correct,
            "certainty_denominator": cer_den,
            "error_code": p.error_code,
        }
        rows.append(row)
    return rows


def summarize_metrics(rows: list[dict[str, Any]], group_fields: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    summaries = []
    for key, group in sorted(groups.items()):
        summary = dict(zip(group_fields, key))
        summary["n_cases"] = len(group)
        for field in [
            "category_precision",
            "category_recall",
            "category_f1",
            "category_exact_match",
            "joint_precision",
            "joint_recall",
            "joint_f1",
            "joint_exact_match",
            "certainty_accuracy",
        ]:
            values = [float(r[field]) for r in group]
            summary[f"mean_{field}"] = float(np.mean(values)) if values else 0.0
            summary[f"sd_{field}"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        for prefix in ["category", "joint"]:
            tp = sum(int(r[f"{prefix}_tp"]) for r in group)
            fp = sum(int(r[f"{prefix}_fp"]) for r in group)
            fn = sum(int(r[f"{prefix}_fn"]) for r in group)
            precision = safe_div(tp, tp + fp)
            recall = safe_div(tp, tp + fn)
            f1 = safe_div(2 * precision * recall, precision + recall)
            summary[f"micro_{prefix}_precision"] = precision
            summary[f"micro_{prefix}_recall"] = recall
            summary[f"micro_{prefix}_f1"] = f1
        cer_correct = sum(int(r["certainty_correct"]) for r in group)
        cer_den = sum(int(r["certainty_denominator"]) for r in group)
        summary["micro_certainty_accuracy"] = safe_div(cer_correct, cer_den)
        summaries.append(summary)
    return summaries


# ---------------------------------------------------------------------------
# Evaluation execution
# ---------------------------------------------------------------------------


def labels_from_json(obj: dict[str, Any]) -> tuple[dict[str, Any], set[str], set[str], str]:
    return normalize_prediction_json(obj)


def prediction_from_json(
    *,
    validation_split: str,
    fold: str,
    method: str,
    model: str,
    mode: str,
    case: CaseRecord,
    pred_obj: dict[str, Any],
    raw_output: str,
    parse_error: str,
    retrieved: list[tuple[CaseRecord, float]],
) -> PredictionRecord:
    cleaned, pred_categories, pred_pairs, label_error = labels_from_json(pred_obj)
    error = parse_error or label_error
    final_error = error_code_for(case.anatomical_categories, pred_categories, case.category_certainty_pairs, pred_pairs, error)
    return PredictionRecord(
        validation_split=validation_split,
        fold=fold,
        method=method,
        model=model,
        mode=mode,
        case_id=case.case_id,
        raw_text=case.raw_text,
        gold_categories="; ".join(sorted(case.anatomical_categories)),
        gold_pairs="; ".join(sorted(case.category_certainty_pairs)),
        pred_categories="; ".join(sorted(pred_categories)),
        pred_pairs="; ".join(sorted(pred_pairs)),
        prediction_json=json.dumps(cleaned, ensure_ascii=False, separators=(",", ":")),
        raw_output=raw_output,
        error_code=final_error,
        retrieved_case_ids="; ".join(c.case_id for c, _ in retrieved),
        retrieved_scores="; ".join(f"{score:.6f}" for _, score in retrieved),
    )


def expert_prediction(case: CaseRecord, **kwargs: Any) -> PredictionRecord:
    return prediction_from_json(
        case=case,
        pred_obj=case.annotation_json,
        raw_output=json.dumps(case.annotation_json, ensure_ascii=False),
        parse_error="",
        **kwargs,
    )


def api_prediction(
    client: SiliconFlowClient,
    case: CaseRecord,
    retrieved: list[tuple[CaseRecord, float]],
    model: str,
    mode: str,
    **kwargs: Any,
) -> PredictionRecord:
    prompt = render_prompt(case.raw_text, retrieved)
    try:
        raw_output = client.chat(model=model, prompt=prompt, mode=mode)
    except Exception as exc:
        return prediction_from_json(
            pred_obj={"abnormalities": []},
            raw_output=f"API_ERROR: {type(exc).__name__}: {exc}",
            parse_error="ERR-OTH",
            retrieved=retrieved,
            model=model,
            mode=mode,
            case=case,
            **kwargs,
        )
    obj, parse_error = extract_json_object(raw_output)
    if obj is None:
        obj = {"abnormalities": []}
        parse_error = "ERR-FMT"
    return prediction_from_json(pred_obj=obj, raw_output=raw_output, parse_error=parse_error, retrieved=retrieved, model=model, mode=mode, case=case, **kwargs)


def nearest_neighbor_predictions(
    *,
    client: SiliconFlowClient | None,
    api_mode: bool,
    test_cases: list[CaseRecord],
    kb_cases: list[CaseRecord],
    cache_dir: Path,
    validation_split: str,
    fold: str,
    dry_run_oracle: bool,
    completed_keys: set[tuple[str, str, str, str, str, str]] | None = None,
    checkpoint_path: Path | None = None,
) -> list[PredictionRecord]:
    predictions: list[PredictionRecord] = []
    completed_keys = completed_keys if completed_keys is not None else set()

    def record(prediction: PredictionRecord) -> None:
        predictions.append(prediction)
        completed_keys.add(prediction_key(prediction))
        if checkpoint_path is not None:
            append_prediction_checkpoint(checkpoint_path, prediction)

    if dry_run_oracle:
        for case in test_cases:
            key = prediction_key_from_parts(validation_split, fold, "B_nearest_neighbor", "none", "none", case.case_id)
            if key in completed_keys:
                continue
            record(
                expert_prediction(
                    validation_split=validation_split,
                    fold=fold,
                    method="B_nearest_neighbor",
                    model="none",
                    mode="none",
                    case=case,
                    retrieved=[],
                )
            )
        return predictions

    if not api_mode or client is None:
        raise RuntimeError("Nearest-neighbor baseline requires embeddings in api mode, unless --dry-run-oracle is used.")
    kb_vectors = embed_cases(client, kb_cases, cache_dir, cache_label=f"{validation_split}_{fold}_kb")
    query_vectors = embed_cases(client, test_cases, cache_dir, cache_label=f"{validation_split}_{fold}_query")
    for case, query_vec in zip(test_cases, query_vectors):
        key = prediction_key_from_parts(validation_split, fold, "B_nearest_neighbor", "none", "none", case.case_id)
        if key in completed_keys:
            continue
        idx_scores = retrieve_semantic(query_vec, kb_vectors, kb_cases, top_k=1, exclude_case_id=case.case_id)
        retrieved = [(kb_cases[idx], score) for idx, score in idx_scores]
        pred_obj = retrieved[0][0].annotation_json if retrieved else {"abnormalities": []}
        record(
            prediction_from_json(
                validation_split=validation_split,
                fold=fold,
                method="B_nearest_neighbor",
                model="none",
                mode="none",
                case=case,
                pred_obj=pred_obj,
                raw_output=json.dumps(pred_obj, ensure_ascii=False),
                parse_error="",
                retrieved=retrieved,
            )
        )
    return predictions


def random_cases(kb_cases: list[CaseRecord], case: CaseRecord, k: int, seed: int, fold: str) -> list[tuple[CaseRecord, float]]:
    candidates = [c for c in kb_cases if c.case_id != case.case_id]
    rng = random.Random(f"{seed}-{fold}-{case.case_id}")
    sample = rng.sample(candidates, k=min(k, len(candidates)))
    return [(c, 0.0) for c in sample]


def evaluate_llm_method(
    *,
    client: SiliconFlowClient | None,
    api_mode: bool,
    method: str,
    models: list[str],
    modes: list[str],
    test_cases: list[CaseRecord],
    kb_cases: list[CaseRecord],
    cache_dir: Path,
    validation_split: str,
    fold: str,
    seed: int,
    dry_run_oracle: bool,
    completed_keys: set[tuple[str, str, str, str, str, str]] | None = None,
    checkpoint_path: Path | None = None,
    concurrency: int = 1,
) -> list[PredictionRecord]:
    predictions: list[PredictionRecord] = []
    completed_keys = completed_keys if completed_keys is not None else set()

    def record(prediction: PredictionRecord) -> None:
        predictions.append(prediction)
        completed_keys.add(prediction_key(prediction))
        if checkpoint_path is not None:
            append_prediction_checkpoint(checkpoint_path, prediction)

    kb_vectors = None
    query_vectors = None
    if api_mode and method == "D_similarity_rag":
        assert client is not None
        kb_vectors = embed_cases(client, kb_cases, cache_dir, cache_label=f"{validation_split}_{fold}_kb")
        query_vectors = embed_cases(client, test_cases, cache_dir, cache_label=f"{validation_split}_{fold}_query")

    jobs: list[dict[str, Any]] = []
    for model in models:
        for mode in modes:
            for idx, case in enumerate(test_cases):
                key = prediction_key_from_parts(validation_split, fold, method, model, mode, case.case_id)
                if key in completed_keys:
                    continue
                retrieved: list[tuple[CaseRecord, float]]
                if method == "A_zero_shot":
                    retrieved = []
                elif method == "C_random_case_rag":
                    retrieved = random_cases(kb_cases, case, TOP_K, seed, fold)
                elif method == "D_similarity_rag":
                    if not api_mode or kb_vectors is None or query_vectors is None:
                        retrieved = []
                    else:
                        retrieved = retrieve_hybrid(
                            case,
                            query_vectors[idx],
                            kb_vectors,
                            kb_cases,
                            top_k=TOP_K,
                            threshold=SIMILARITY_THRESHOLD,
                            exclude_case_id=case.case_id,
                        )
                else:
                    raise ValueError(method)

                if dry_run_oracle:
                    record(
                        expert_prediction(
                            validation_split=validation_split,
                            fold=fold,
                            method=method,
                            model=model,
                            mode=mode,
                            case=case,
                            retrieved=retrieved,
                        )
                    )
                else:
                    jobs.append({"model": model, "mode": mode, "case": case, "retrieved": retrieved})

    if dry_run_oracle:
        return predictions

    if not api_mode or client is None:
        raise RuntimeError(f"{method} requires --mode api unless --dry-run-oracle is used.")

    if not jobs:
        return predictions

    worker_count = max(1, int(concurrency))
    if worker_count == 1:
        for done, job in enumerate(jobs, start=1):
            prediction = api_prediction(
                client=client,
                validation_split=validation_split,
                fold=fold,
                method=method,
                case=job["case"],
                retrieved=job["retrieved"],
                model=job["model"],
                mode=job["mode"],
            )
            record(prediction)
            print(f"[{validation_split} {fold} {method}] completed {done}/{len(jobs)}", flush=True)
        return predictions

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(
                api_prediction,
                client=client,
                validation_split=validation_split,
                fold=fold,
                method=method,
                case=job["case"],
                retrieved=job["retrieved"],
                model=job["model"],
                mode=job["mode"],
            )
            for job in jobs
        ]
        for done, future in enumerate(as_completed(futures), start=1):
            prediction = future.result()
            record(prediction)
            print(f"[{validation_split} {fold} {method}] completed {done}/{len(jobs)}", flush=True)
    return predictions


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prediction_rows(predictions: list[PredictionRecord]) -> list[dict[str, Any]]:
    return [asdict(p) for p in predictions]


def prediction_key_from_parts(validation_split: str, fold: str, method: str, model: str, mode: str, case_id: str) -> tuple[str, str, str, str, str, str]:
    return (validation_split, fold, method, model, mode, case_id)


def prediction_key(prediction: PredictionRecord) -> tuple[str, str, str, str, str, str]:
    return prediction_key_from_parts(
        prediction.validation_split,
        prediction.fold,
        prediction.method,
        prediction.model,
        prediction.mode,
        prediction.case_id,
    )


def load_checkpoint(path: Path) -> list[PredictionRecord]:
    if not path.exists():
        return []
    rows_by_key: dict[tuple[str, str, str, str, str, str], PredictionRecord] = {}
    fields = set(PredictionRecord.__dataclass_fields__)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            row = {field: str(obj.get(field, "")) for field in fields}
            try:
                pred = PredictionRecord(**row)
            except TypeError:
                continue
            rows_by_key[prediction_key(pred)] = pred
    return list(rows_by_key.values())


def append_prediction_checkpoint(path: Path, prediction: PredictionRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(prediction), ensure_ascii=False) + "\n")
        f.flush()


def summarize_internal_folds(per_case: list[dict[str, Any]]) -> list[dict[str, Any]]:
    internal_rows = [r for r in per_case if r["validation_split"] == "internal_5fold"]
    fold_summaries = summarize_metrics(internal_rows, ["method", "model", "mode", "fold"])
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in fold_summaries:
        grouped[(row["method"], row["model"], row["mode"])].append(row)

    output = []
    metric_fields = [
        "mean_category_precision",
        "mean_category_recall",
        "mean_category_f1",
        "mean_category_exact_match",
        "mean_joint_precision",
        "mean_joint_recall",
        "mean_joint_f1",
        "mean_joint_exact_match",
        "mean_certainty_accuracy",
        "micro_category_precision",
        "micro_category_recall",
        "micro_category_f1",
        "micro_joint_precision",
        "micro_joint_recall",
        "micro_joint_f1",
        "micro_certainty_accuracy",
    ]
    for (method, model, mode), rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "method": method,
            "model": model,
            "mode": mode,
            "n_folds": len(rows),
            "n_cases_total": sum(int(r["n_cases"]) for r in rows),
        }
        for field in metric_fields:
            values = [float(r[field]) for r in rows]
            summary[f"{field}_across_folds_mean"] = float(np.mean(values)) if values else 0.0
            summary[f"{field}_across_folds_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        output.append(summary)
    return output


def write_outputs(output_paths: dict[str, Path], predictions: list[PredictionRecord], config: dict[str, Any]) -> None:
    pred_rows = prediction_rows(predictions)
    write_csv(output_paths["predictions"] / "predictions.csv", pred_rows)
    write_jsonl(output_paths["raw"] / "raw_outputs.jsonl", pred_rows)

    per_case = per_case_metric_rows(predictions)
    write_csv(output_paths["metrics"] / "per_case_metrics.csv", per_case)
    write_csv(
        output_paths["metrics"] / "summary_by_method_model_mode.csv",
        summarize_metrics(per_case, ["validation_split", "method", "model", "mode"]),
    )
    write_csv(
        output_paths["metrics"] / "internal_5fold_mean_sd.csv",
        summarize_internal_folds(per_case),
    )
    write_csv(
        output_paths["metrics"] / "external_holdout_summary.csv",
        summarize_metrics([r for r in per_case if r["validation_split"] == "external_holdout"], ["method", "model", "mode"]),
    )
    (output_paths["root"] / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_csv_arg(value: str, allowed: list[str] | None = None) -> list[str]:
    if value.lower() == "all":
        if allowed is None:
            raise ValueError("'all' requires allowed values")
        return allowed
    return [x.strip() for x in value.split(",") if x.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run prenatal ultrasound anatomy-classification evaluation.")
    parser.add_argument("--mode", choices=["dry-run", "api"], default="dry-run", help="dry-run validates without API calls.")
    parser.add_argument("--splits", default="all", help="all, internal, external")
    parser.add_argument("--methods", default="all", help="all or comma-separated A,B,C,D")
    parser.add_argument("--models", default="all", help="all or comma-separated SiliconFlow model names")
    parser.add_argument("--chat-modes", default="fast,thinking", help="fast,thinking or one mode")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-cases", type=int, default=0, help="Limit test cases per split/fold for smoke tests.")
    parser.add_argument("--output-dir", default=os.getenv("EVAL_OUTPUT_DIR", "outputs/rag_evaluation"))
    parser.add_argument("--workbook", default=os.getenv("EVAL_WORKBOOK", ""), help="Path to the annotation workbook.")
    parser.add_argument("--dry-run-oracle", action="store_true", default=False, help="Use expert labels as mock predictions.")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--concurrency", type=int, default=1, help="Concurrent chat-completion calls for API LLM methods.")
    parser.add_argument(
        "--request-interval",
        type=float,
        default=float(os.getenv("SILICONFLOW_REQUEST_INTERVAL", "0")),
        help="Minimum seconds between SiliconFlow HTTP requests across worker threads.",
    )
    parser.add_argument("--resume", action="store_true", default=False, help="Resume from raw_outputs/raw_outputs.jsonl in the output directory.")
    parser.add_argument(
        "--retry-error-codes",
        default="",
        help="Comma-separated error codes to retry when resuming, e.g. ERR-OTH for rate-limit or API failures.",
    )
    return parser


def limit_cases(cases: list[CaseRecord], max_cases: int) -> list[CaseRecord]:
    return cases[:max_cases] if max_cases and max_cases > 0 else cases


def run(args: argparse.Namespace) -> None:
    root = project_root()
    load_env_file(root / args.env_file)
    output_paths = ensure_output_dirs(root / args.output_dir)
    checkpoint_path = output_paths["raw"] / "raw_outputs.jsonl"
    if checkpoint_path.exists() and not args.resume:
        checkpoint_path.unlink()
    all_predictions: list[PredictionRecord] = load_checkpoint(checkpoint_path) if args.resume else []
    retry_error_codes = {code.strip() for code in args.retry_error_codes.split(",") if code.strip()}
    if retry_error_codes:
        before_retry_filter = len(all_predictions)
        all_predictions = [prediction for prediction in all_predictions if prediction.error_code not in retry_error_codes]
        print(
            f"Retry filter: removed {before_retry_filter - len(all_predictions)} checkpoint rows with "
            f"{sorted(retry_error_codes)}.",
            flush=True,
        )
    completed_keys = {prediction_key(prediction) for prediction in all_predictions}
    if args.resume:
        print(f"Resume enabled: loaded {len(all_predictions)} completed prediction rows from {checkpoint_path}.", flush=True)

    workbook = find_workbook(root, args.workbook)
    internal, external = load_dataset(workbook)

    methods_map = {
        "A": "A_zero_shot",
        "B": "B_nearest_neighbor",
        "C": "C_random_case_rag",
        "D": "D_similarity_rag",
    }
    methods = list(methods_map.values()) if args.methods.lower() == "all" else [methods_map[m.strip().upper()] for m in args.methods.split(",")]
    models = parse_csv_arg(args.models, CHAT_MODELS)
    chat_modes = parse_csv_arg(args.chat_modes, ["fast", "thinking"])
    splits = parse_csv_arg(args.splits, ["internal", "external"])

    api_mode = args.mode == "api"
    if args.mode == "dry-run":
        args.dry_run_oracle = True
    client = None
    if api_mode:
        api_key = os.getenv("SILICONFLOW_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("SILICONFLOW_API_KEY is required for --mode api.")
        client = SiliconFlowClient(
            api_key=api_key,
            base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
            min_interval=args.request_interval,
        )

    if "internal" in splits:
        folds = make_folds(internal, args.folds, args.seed)
        for fold_idx, test_cases in enumerate(folds, start=1):
            fold = f"fold_{fold_idx}"
            test_cases = limit_cases(test_cases, args.max_cases)
            test_ids = {c.case_id for c in test_cases}
            kb_cases = [c for c in internal if c.case_id not in test_ids]
            if "B_nearest_neighbor" in methods:
                all_predictions.extend(
                    nearest_neighbor_predictions(
                        client=client,
                        api_mode=api_mode,
                        test_cases=test_cases,
                        kb_cases=kb_cases,
                        cache_dir=output_paths["embeddings"],
                        validation_split="internal_5fold",
                        fold=fold,
                        dry_run_oracle=args.dry_run_oracle,
                        completed_keys=completed_keys,
                        checkpoint_path=checkpoint_path,
                    )
                )
            for method in [m for m in methods if m != "B_nearest_neighbor"]:
                all_predictions.extend(
                    evaluate_llm_method(
                        client=client,
                        api_mode=api_mode,
                        method=method,
                        models=models,
                        modes=chat_modes,
                        test_cases=test_cases,
                        kb_cases=kb_cases,
                        cache_dir=output_paths["embeddings"],
                        validation_split="internal_5fold",
                        fold=fold,
                        seed=args.seed,
                        dry_run_oracle=args.dry_run_oracle,
                        completed_keys=completed_keys,
                        checkpoint_path=checkpoint_path,
                        concurrency=args.concurrency,
                    )
                )

    if "external" in splits:
        test_cases = limit_cases(external, args.max_cases)
        kb_cases = internal
        if "B_nearest_neighbor" in methods:
            all_predictions.extend(
                nearest_neighbor_predictions(
                    client=client,
                    api_mode=api_mode,
                    test_cases=test_cases,
                    kb_cases=kb_cases,
                    cache_dir=output_paths["embeddings"],
                    validation_split="external_holdout",
                    fold="external",
                    dry_run_oracle=args.dry_run_oracle,
                    completed_keys=completed_keys,
                    checkpoint_path=checkpoint_path,
                )
            )
        for method in [m for m in methods if m != "B_nearest_neighbor"]:
            all_predictions.extend(
                evaluate_llm_method(
                    client=client,
                    api_mode=api_mode,
                    method=method,
                    models=models,
                    modes=chat_modes,
                    test_cases=test_cases,
                    kb_cases=kb_cases,
                    cache_dir=output_paths["embeddings"],
                    validation_split="external_holdout",
                    fold="external",
                    seed=args.seed,
                    dry_run_oracle=args.dry_run_oracle,
                    completed_keys=completed_keys,
                    checkpoint_path=checkpoint_path,
                    concurrency=args.concurrency,
                )
            )

    config = {
        "workbook": str(workbook),
        "mode": args.mode,
        "splits": splits,
        "methods": methods,
        "models": models,
        "chat_modes": chat_modes,
        "seed": args.seed,
        "folds": args.folds,
        "max_cases": args.max_cases,
        "dry_run_oracle": args.dry_run_oracle,
        "concurrency": args.concurrency,
        "request_interval": args.request_interval,
        "resume": args.resume,
        "retry_error_codes": sorted(retry_error_codes),
        "embedding_model": EMBEDDING_MODEL,
        "retrieval": {
            "top_k": TOP_K,
            "semantic_weight": SEMANTIC_WEIGHT,
            "bm25_weight": BM25_WEIGHT,
            "similarity_threshold": SIMILARITY_THRESHOLD,
        },
        "chat_params": CHAT_PARAMS,
        "mode_extra_body": MODE_EXTRA_BODY,
        "n_internal": len(internal),
        "n_external": len(external),
    }
    write_outputs(output_paths, all_predictions, config)
    print(f"Loaded {len(internal)} internal and {len(external)} external cases.")
    print(f"Wrote {len(all_predictions)} prediction rows to {output_paths['root']}")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
