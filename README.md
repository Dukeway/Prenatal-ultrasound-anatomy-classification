# Prenatal Ultrasound Anatomy Classification

Software for evaluating an open-weight language model framework for anatomy-based classification of prenatal ultrasound anomaly reports. The study compares zero-shot prompting, nearest-neighbor label transfer, random-case retrieval-augmented generation (RAG), and similarity-based RAG.

## Reproduce the reported results

Install the Python dependencies in a virtual environment. Python 3.10 or later is required; the analysis was verified with NumPy 2.3.5 and openpyxl 3.1.5.

```sh
python -m venv .venv
# Activate .venv, then run:
python -m pip install -r requirements.txt
```

Place the **four workbooks supplied with the article** in a local directory, using the names `Multimedia Appendix 1.xlsx` through `Multimedia Appendix 4.xlsx` (underscores in place of spaces are accepted). Appendix 1 contains the gold labels, Appendix 2 the evaluation audits, Appendix 3 the independent physician labels, and Appendix 4 the saved predictions, model outputs, and case-level metrics. The archive does not redistribute the case-level workbooks, prompts containing case text, or provider logs.

Run the analysis from the repository root:

```sh
python python/reproduce.py --appendices /path/to/appendices
```

The workflow uses saved outputs and makes no API calls. It writes to `outputs/`, which may contain case-level material and should not be shared as a whole.

| Output directory | Results |
| --- | --- |
| `cohorts` | Excerpt lengths, cohort composition, fold assignments summarized by count, and retrieval overlap |
| `category_performance` | Table 1 and Table 2 inputs, macro category F1, and category-level bootstrap intervals |
| `paired_statistics` | Case-bootstrap intervals, paired label-swap tests, exact McNemar tests, Holm adjustment, and certainty-stratified results |
| `physician_agreement` | Exact agreement, binary and four-state Cohen kappa, and case-bootstrap intervals |
| `output_failure_audit` | Final structured-output and request failure counts and classifications |
| `exact_text_sensitivity` | Paired comparisons after excluding internal cases with an identical retrieved excerpt |
| `rag_evaluation_full/error_analysis` | Error profile of Qwen3.5-9B fast zero-shot |

For Figures 2 and 3, install the R packages in `dependencies.txt` with `Rscript --vanilla R/setup_renv.R` (R 4.3.2 was used to verify the figures). Run from the repository root:

```sh
Rscript --vanilla R/generate_figure2_summary.R
Rscript --vanilla R/generate_figure3_performance.R
```

Figure 2 uses the aggregate workbook in `data/`. Figure 3 requires the offline workflow above. Panels a and b select the highest-scoring configuration separately for each framework and cohort and plot 95% case-bootstrap confidence intervals conditional on those selections. Internal micro F1 is the mean of the five fold-specific scores; external micro F1 is calculated across the holdout cohort.

## Run inference separately

`python/run_ultrasound_rag_evaluation.py` contains the prompt, evaluation, and retrieval implementation. Validate the input locally with:

```sh
python python/run_ultrasound_rag_evaluation.py --mode dry-run --workbook "/path/to/Multimedia Appendix 1.xlsx"
```

Live inference requires authorization to send eligible inputs to the API and a local `.env` configured from `.env.example`. The retained implementation and this distribution document the evaluation settings; the original service checkpoint revisions and execution-time Git commit were not recorded. A new provider run is not needed to reproduce the reported statistics. See [study settings](REPRODUCIBILITY.md).

## Citation and license

Cite the article and the versioned software archive when using the code. The source code is licensed under the [MIT License](LICENSE). The article's supplementary datasets are not covered by this software license.
