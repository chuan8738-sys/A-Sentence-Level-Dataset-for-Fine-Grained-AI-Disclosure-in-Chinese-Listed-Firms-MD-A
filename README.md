# AI Disclosure Sentence-Level Dataset for Chinese Listed Firms' MD&A

This repository provides a public release package for a sentence-level dataset designed to measure fine-grained AI disclosure in the Management Discussion and Analysis (MD&A) sections of Chinese listed firms.

The release is built for research reuse, firm-year aggregation, reproducible figure generation, and downstream work in business analytics, financial analytics, AI disclosure, and AI-washing research.

## Overview

Corporate AI disclosure is semantically heterogeneous. A sentence mentioning AI may refer to realized deployment, ongoing investment, strategic hype, weak contextual mentions, or negative progress. Simple keyword counts often mix these categories together, making firm-year measurement difficult to interpret.

This release provides a derived sentence-level dataset with a closed five-label schema:

- `REAL`
- `INVEST`
- `HYPE`
- `CONTEXT`
- `NEGATIVE`

The underlying annotation pipeline uses:

- rule-based adaptive local context construction,
- a full `flash_primary` stage with Qwen3.5,
- a selective `plus_review` stage with Qwen3.5 Plus,
- provenance-aware final export fields for auditability.

## Key Statistics

- Raw MD&A sentence pool: `13,721,133`
- AI candidate sentences: `172,861`
- Covered firms: `4,695`
- Covered firm-years: `22,886`
- Review-stage rows: `9,395`
- Final label distribution:
  - `CONTEXT 63,649`
  - `REAL 46,075`
  - `HYPE 37,660`
  - `INVEST 22,707`
  - `NEGATIVE 2,770`

## Repository Structure

```text
data/
  sentence_labels_public.csv
  firm_year_metrics.csv
  year_level_action_shares.csv
  run_summary.json
  input_with_context_summary.json
  plus_review_candidates_summary.json
  schema.md
  label_schema.md

code/
  run_qwen_v2_3_full.py

prompts/
  System Prompt_v2_4.txt
  User Prompt_v2_4.txt

figures/
  DSAA_2026_Figure1.drawio
  DSAA_2026_Figure2.drawio
  DSAA_2026_Table1.drawio
  DSAA_2026_Table2.drawio
  DSAA_2026_Table3.drawio

paper/
  DSAA_2026_manuscript_word_friendly.md
```

## Main Data Files

### `data/sentence_labels_public.csv`

This is the sentence-level public release table. It is intentionally restricted to derived metadata and released labels. It excludes raw sentence text, neighboring context text, raw model output text, and low-level API trace fields.

The public table includes:

- record identity fields,
- keyword match metadata,
- length and adaptive-context metadata,
- flash-stage labels,
- review-stage labels,
- final decision source,
- final released labels.

### `data/firm_year_metrics.csv`

This file aggregates the sentence-level release to the firm-year level and includes:

- count variables such as `n_real`, `n_invest`, `n_hype`, `n_context`, `n_negative`,
- share variables such as `ai_real_share`, `ai_invest_share`, `ai_hype_share`,
- action-oriented shares such as `ai_real_active`, `ai_invest_active`, `ai_hype_active`,
- a simple illustrative proxy `ai_wash_proxy`.

### `data/year_level_action_shares.csv`

This file provides year-level action-oriented disclosure shares used for Figure 2 and related descriptive analysis.

## Public Release Boundary

This repository does **not** include:

- raw MD&A sentence text,
- neighboring sentence text,
- full prompt context text,
- raw model response text,
- API route and endpoint metadata,
- detailed request/response logs,
- full intermediate pipeline folders.

The release is intentionally conservative so that the repository remains lightweight, reusable, and more suitable for public sharing.

## Reproducibility Materials

The repository includes the main pipeline script, prompt files, and editable `draw.io` figure/table sources used in the associated paper draft.

Important summary files:

- `data/run_summary.json`
- `data/input_with_context_summary.json`
- `data/plus_review_candidates_summary.json`

These files document the release run, adaptive context construction, and selective review queue generation.

## Recommended Use Cases

- firm-year AI disclosure measurement,
- panel-data construction,
- descriptive analysis of AI deployment versus hype,
- AI-washing research,
- business analytics and financial analytics research,
- reproducible figure and table regeneration.

## Important Limitations

- This is not a human double-annotated gold-standard dataset.
- Candidate filtering may introduce false negatives.
- Sentence-level labels do not fully replace paragraph-level interpretation.
- Public release does not imply unrestricted redistribution of underlying source text.

## Citation

Please review and update `CITATION.cff` before public release. The current file is a draft citation metadata file prepared for repository publication.

## License

A final repository license has **not** yet been fixed automatically.

Please review:

- `LICENSE_DECISION_REQUIRED.md`

before making the repository public.

## Publication Checklist

Before uploading this package to GitHub, confirm the following:

1. The release boundary is consistent with your source-data permissions.
2. The final license choice has been made.
3. `CITATION.cff` has been updated with final author and version information.
4. You are comfortable keeping the paper draft in the public repository.
