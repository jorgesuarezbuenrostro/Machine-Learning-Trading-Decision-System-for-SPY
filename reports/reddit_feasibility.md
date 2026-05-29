# Reddit Feasibility Assessment — Phase D8

**Date:** 2026-05-19  
**Status:** SKIPPED — Reddit not available as a feasible data source for headline analysis

## Decision

Reddit is **appendix-only** in this project per `config/phase_d_scope.yaml`:

```yaml
reddit_appendix_only: true
reddit_headline_allowed: false
reddit_model_selection_allowed: false
```

## Rationale

1. **API access constraints:** Reddit's Data API requires application approval. Bulk historical data access (2020–2025) is not available under the free tier and was not approved prior to Phase D.

2. **Scope lock:** The master decision log locks Reddit to appendix-only status. Reddit data is explicitly prohibited from:
   - The headline experiment matrix (11 primary cells)
   - Winner selection
   - Final holdout evaluation
   - Any deployment claim

3. **Phase D priority:** Core sentiment signal (GDELT + FinBERT + LM) is sufficient for the headline research question. Reddit would be a supplementary signal at best.

## What This Means

- Reddit **does not** enter the Phase E experiment matrix.
- Reddit **does not** contribute to model selection.
- Reddit **does not** appear in Phase F final claims.
- This task (D8) is **formally skipped** per spec: "If unavailable, D8 is skipped."

## Appendix Mention

If a future researcher gains Reddit API access, the following standards apply:
- Same raw/clean/score/aggregate pipeline as GDELT
- Subreddits: r/investing, r/stocks
- Role: Appendix and limitations section only

## Gate Status

D8 is skipped. Phase D proceeds to D9 (mechanical sentiment approval) using GDELT-only data.
