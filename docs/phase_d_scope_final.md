# Phase D Scope — Final

**Project:** DAMO-699 Capstone — SPY Trading Decision System V2
**Locked:** D0 (before D1 implementation begins)

## Decisions

| Key | Value | Rationale |
|-----|-------|-----------|
| `gdelt_core` | `true` | GDELT is the primary free-tier news source for headline cells |
| `reddit_appendix_only` | `true` | Reddit is exploratory; prohibited from headline cells and winner selection |
| `reddit_headline_allowed` | `false` | Locked per master decision log sentiment section |
| `reddit_model_selection_allowed` | `false` | Locked per master decision log sentiment section |
| `sentiment_warmup_days` | `5` | 5 calendar days prior to trainable_start to supply lag-1 features on the first tradable day |

## Out-of-scope

- `config/experiment_matrix.yaml` — auto-generated at E0; Phase D must not touch it.
- Reddit headline or model-selection use — prohibited regardless of data availability.
- Any holdout data — holdout_start (`2025-10-01`) is the hard cap for raw collection.

## Sentiment enters Phase E only if D9 mechanically approves it

All eight D9 criteria must pass; no manual override of D9 outcome is permitted.
