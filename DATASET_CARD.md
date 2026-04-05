# Dataset Card

## Dataset Name

AI Disclosure Sentence-Level Dataset for Chinese Listed Firms' MD&A

## Motivation

Existing AI-disclosure measures often rely on keyword counts or document-level proxies. Such approaches tend to mix realized AI deployment, investment-stage activity, visionary hype, weak contextual mentions, and negative progress. This dataset is designed to support finer-grained measurement at the sentence level.

## Unit of Observation

The released public dataset uses the sentence as the unit of observation.

## Label Schema

The public release uses a five-way closed-set label schema:

- `REAL`
- `INVEST`
- `HYPE`
- `CONTEXT`
- `NEGATIVE`

Decision priority in annotation is:

`NEGATIVE > REAL > INVEST > HYPE > CONTEXT`

## Data Construction Pipeline

1. Start from the MD&A sentence pool.
2. Filter AI-related candidate sentences.
3. Build adaptive local context with rule-based context selection.
4. Run `flash_primary` with Qwen3.5 on all candidates.
5. Escalate only uncertain rows to `plus_review` with Qwen3.5 Plus.
6. Export final released labels together with provenance fields.

## Public Release Boundary

This public release excludes:

- raw sentence text,
- neighboring sentence text,
- full prompt context text,
- raw model response text,
- API route and endpoint details,
- low-level request/response logs.

## Intended Uses

- firm-year AI disclosure measurement,
- business analytics,
- financial analytics,
- AI disclosure research,
- AI-washing research,
- reproducible figure and table generation.

## Limitations

- This is not a human double-annotated gold-standard dataset.
- Candidate filtering may introduce false negatives.
- Sentence-level labels do not replace full paragraph-level interpretation.
- The release is derived from public corporate disclosure text and should still be used with source-permission awareness.
