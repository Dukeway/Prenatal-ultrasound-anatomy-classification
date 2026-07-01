# Prenatal Ultrasound Anatomy Classification

This repository contains code for evaluating large language model frameworks for prenatal ultrasound anatomy classification and for generating the manuscript figures derived from the evaluation results.

## Repository structure

```text
R/
  generate_figure2_summary.R        # Figure 2 summary visualization
  generate_figure3_performance.R    # Figure 3 performance visualization
  setup_renv.R                      # Optional project-local R package setup

python/
  run_ultrasound_rag_evaluation.py  # Main evaluation pipeline
  analyze_zero_shot_qwen35_fast_errors.py
  report_final_rag_results.py
  regenerate_metrics_from_checkpoint.py
  export_csvs_to_autofit_xlsx.py

data/
  README.md                         # Data placement instructions

outputs/
  README.md                         # Output directory placeholder
```

## Data

Place the expert annotation workbook in `data/` before running the evaluation.

Expected workbook structure:

- Sheet 1: internal cohort annotations
- Sheet 2: external cohort annotations
- Sheet 3: statistical summary used for Figure 2

Required annotation columns include:

- `abnormal_text`
- `annotation_json`
- `anatomical_categories`
- `category_certainty_pairs`

If the workbook has a different filename, pass it explicitly with `--workbook`.

## Environment

Python 3.10 or later and R 4.3 or later are recommended.

Install Python dependencies:

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
```

Install R dependencies:

```r
source("R/setup_renv.R")
```

Alternatively, install the R packages listed in `dependencies.txt`.

## Configuration

Copy `.env.example` to `.env` and fill in the API key:

```text
SILICONFLOW_API_KEY=replace_with_your_key
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
EVAL_WORKBOOK=data/annotation_workbook.xlsx
EVAL_OUTPUT_DIR=outputs/rag_evaluation_full
```

The main pipeline supports two modes:

- `dry-run`: validates data loading, prompt rendering, JSON parsing, fold construction, and metric logic without external API calls.
- `api`: runs the full model evaluation using SiliconFlow-compatible chat and embedding endpoints.

## Evaluation

Run a dry-run validation:

```bash
python python/run_ultrasound_rag_evaluation.py --mode dry-run --workbook data/annotation_workbook.xlsx --output-dir outputs/rag_evaluation_dry_run
```

Run a small API check:

```bash
python python/run_ultrasound_rag_evaluation.py --mode api --workbook data/annotation_workbook.xlsx --splits external --methods A,D --models Qwen/Qwen3.5-9B --chat-modes fast --max-cases 2 --concurrency 2 --output-dir outputs/rag_evaluation_test
```

Run the full evaluation:

```bash
python python/run_ultrasound_rag_evaluation.py --mode api --workbook data/annotation_workbook.xlsx --splits all --methods all --models all --chat-modes fast,thinking --concurrency 4 --resume --output-dir outputs/rag_evaluation_full
```

Summarize results:

```bash
python python/report_final_rag_results.py
python python/analyze_zero_shot_qwen35_fast_errors.py
python python/export_csvs_to_autofit_xlsx.py
```

## Figures

Figure 2 uses the statistical summary sheet from the annotation workbook. Put the workbook in `data/summary_data.xlsx`, or leave one `.xlsx` workbook in the project root.

```bash
Rscript R/generate_figure2_summary.R
```

Figure 3 uses the metric and error-analysis outputs from `outputs/rag_evaluation_full`.

```bash
Rscript R/generate_figure3_performance.R
```

Both figure scripts export editable vector files and high-resolution raster previews.

## Outputs

The evaluation pipeline writes:

- raw model outputs
- parsed predictions
- per-case metrics
- summary metrics
- internal 5-fold summaries
- external holdout summaries
- error-analysis tables

Generated outputs are excluded from version control by default.
