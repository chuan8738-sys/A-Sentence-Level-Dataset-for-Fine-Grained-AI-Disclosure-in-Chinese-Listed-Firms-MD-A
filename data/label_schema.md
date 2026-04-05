# Label Schema

## Labels

- `REAL`
  Reports realized AI deployment, product launch, or operational use.
- `INVEST`
  Reports AI-related R&D, capability building, procurement, or technical layout without clear realized deployment.
- `HYPE`
  Frames AI in a visionary, promotional, strategic, or future-oriented way.
- `CONTEXT`
  Contains background, scope, policy, definitional, or weakly relevant AI mentions.
- `NEGATIVE`
  Indicates blocked, delayed, reduced, or unsuccessful AI progress.

## Decision Priority

`NEGATIVE > REAL > INVEST > HYPE > CONTEXT`

## Annotation Contract

The underlying annotation pipeline uses a closed-set structured output:

`{"label": "...", "review": 0/1}`

The public release exposes the resulting stage-level and final labels, but not raw model response text.
