Phase D Final — Sentiment Layer, Scoring, Lagged Features

Project: DAMO-699 Capstone — SPY Trading Decision System V3
Phase: D — Sentiment Data, Scoring, Aggregation, Leakage Validation
Depends on: Phases A–C completed and verified
Exit gate: python scripts/verify_phase.py --phase D
Core source: GDELT
Appendix-only source: Reddit
Critical rule: sentiment enters Phase E only if D9 mechanically approves it.

D0 — Scope lock

Goal. Lock the sentiment scope before implementation.

Inputs

Master decision log
Phase C registry
Phase D review notes

Outputs

config/phase_d_scope.yaml
docs/phase_d_scope_final.md

Acceptance criteria

config/phase_d_scope.yaml contains:
gdelt_core: true
reddit_appendix_only: true
reddit_headline_allowed: false
reddit_model_selection_allowed: false
sentiment_warmup_days: 5
Phase D does not write or modify config/experiment_matrix.yaml.
E0 will later read config/phase_d_scope.yaml.

Verification

python scripts/verify_phase.py --task D0
D1 — Source smoke test

Goal. Check sentiment source feasibility before full collection.

Inputs

config/phase_d_scope.yaml
config/sentiment_queries.yaml
Trainable window
GDELT query terms

Outputs

scripts/smoke_test_sentiment_sources.py
reports/phase_d_source_smoke_test.md
data/raw/sentiment/source_smoke_test_<run_hash>.json

Acceptance criteria

GDELT returns records for at least 5 sampled months.
Smoke report logs per-month article counts.
Returned records include timestamp, title/text, source, URL/id, and retrieval timestamp.
Reddit is only marked as appendix_candidate.
GDELT failure blocks Phase D.
Reddit failure does not block Phase D.
No credentials are committed.

Verification

python scripts/smoke_test_sentiment_sources.py
python scripts/verify_phase.py --task D1
D2 — GDELT raw collection with warmup

Goal. Collect immutable raw GDELT data.

Inputs

config/phase_d_scope.yaml
config/sentiment_queries.yaml
Trainable start/end
Holdout start
sentiment_warmup_days = 5

Outputs

src/spy_v2/sentiment/sources.py
src/spy_v2/sentiment/queries.py
scripts/collect_gdelt.py
data/raw/sentiment/gdelt/gdelt_<config_hash>.parquet
data/raw/sentiment/gdelt/gdelt_<config_hash>.meta.json

Acceptance criteria

Collection starts at trainable_start - 5 calendar days.
Collection is hard-capped at holdout_start - 1 calendar day.
Any record past the cap is dropped with logged warning.
Metadata includes:
per-query row counts;
monthly counts;
config hash;
query hash;
row count;
retrieval timestamp.
Raw duplicate records are preserved but identifiable by hash.
No final holdout evaluation artifact is accessed.

Verification

python scripts/collect_gdelt.py
python scripts/verify_phase.py --task D2
D3 — Article cleaning and NYSE close alignment

Goal. Build clean article table with correct market-timing eligibility.

Inputs

Raw GDELT parquet
pandas_market_calendars
NYSE calendar
UTC timestamps
America/New_York timezone

Outputs

src/spy_v2/sentiment/clean.py
scripts/build_clean_sentiment_articles.py
data/processed/sentiment/articles_<config_hash>.parquet
tests/test_sentiment_clean.py

Acceptance criteria

published_at_utc is timezone-aware.
UTC timestamps are converted to ET before close-cutoff logic.
NYSE close time comes from pandas_market_calendars; no hardcoded 16:00 ET.
Every article receives eligible_signal_date.
Exact URL/hash duplicates are removed from processed table.
Cleaning loads no target, no returns, no model output.
Non-empty text rule:
>= 95%: pass;
90–95%: warn, surface in D9 and F6 limitations;
< 90%: fail.

Worked examples required in report

Before-close example:
Article published Monday 14:30 ET.
NYSE close for Monday is obtained from pandas_market_calendars.
Because the article was published before the close, eligible_signal_date = Monday.
Because sentiment features are lag-1, it can first contribute to Tuesday’s feature row.

After-close example:
Article published Monday 16:15 ET.
NYSE close for Monday is obtained from pandas_market_calendars.
Because the article was published after the close, eligible_signal_date = next NYSE trading day.
Because sentiment features are lag-1, it can first contribute to the following trading day’s feature row.

Verification

pytest tests/test_sentiment_clean.py -v
python scripts/build_clean_sentiment_articles.py
python scripts/verify_phase.py --task D3
D4 — FinBERT scoring with SHA pinning

Goal. Score articles with deterministic FinBERT pipeline.

Inputs

Clean article table
config/sentiment_scoring.yaml
Full 40-character FinBERT model commit SHA
Fixed seed
Single-device runtime

Outputs

src/spy_v2/sentiment/scoring.py
scripts/score_finbert.py
data/processed/sentiment/finbert_scores_<config_hash>.parquet
data/processed/sentiment/finbert_scores_<config_hash>.meta.json
tests/test_sentiment_scoring_finbert.py

Acceptance criteria

Config contains full 40-character model SHA.
Model loading fails if SHA does not match.
Metadata logs:
model id;
SHA;
torch version;
transformers version;
device;
device per batch;
seed.
One-device policy:
CPU-only or one GPU only;
no multi-GPU.
Resume runs must use the same device as original partial run.
Determinism tolerance: epsilon = 1e-6.
Resume keys on article_hash, not row index.
Output includes:
article_hash
prob_positive
prob_neutral
prob_negative
sent_score = prob_positive - prob_negative
No target or returns loaded.

Verification

pytest tests/test_sentiment_scoring_finbert.py -v
python scripts/score_finbert.py
python scripts/verify_phase.py --task D4
D5 — Loughran-McDonald 2020 baseline

Goal. Implement transparent financial lexical sentiment baseline.

Inputs

Clean article table
Loughran-McDonald 2020 lexicon CSV
Tokenization config

Outputs

scripts/score_lm.py
data/processed/sentiment/lm_scores_<config_hash>.parquet
data/processed/sentiment/lm_scores_<config_hash>.meta.json
tests/test_sentiment_scoring_lm.py

Acceptance criteria

Lexicon version is explicitly 2020.
CSV is committed if permitted; otherwise approved file-hash acquisition workflow is documented.
Default negation mode is locked:
negation_mode: flip
negation_window_tokens: 3
Methodology audit justifies flip as the documented default.
Formula:
lm_score = (negation_adjusted_positive_count - negation_adjusted_negative_count) / max(token_count, 1)
Output includes:
positive_count
negative_count
negation_adjusted_positive_count
negation_adjusted_negative_count
token_count
lm_score
Synthetic tests include:
positive sentence > 0;
negative sentence < 0;
neutral sentence ≈ 0;
not good;
not very good;
not expected to improve;
not bad;
not materially negative.
FinBERT and LM share article_hash.

Verification

pytest tests/test_sentiment_scoring_lm.py -v
python scripts/score_lm.py
python scripts/verify_phase.py --task D5
D6 — Daily aggregation and 17 reserved contracts

Goal. Aggregate scored articles into exactly the Phase C reserved sentiment features.

Inputs

Clean articles
FinBERT scores
LM scores
NYSE calendar
Phase C registry file

Outputs

src/spy_v2/sentiment/aggregate.py
scripts/build_daily_sentiment.py
data/features/sentiment_daily_<config_hash>.parquet
tests/test_sentiment_aggregate.py

Acceptance criteria

Reads Phase C registry from:
config/feature_contracts/phase_c_lag_contract_registry.yaml
Verifies registry hash.
Implements exactly 17 sentiment features:
sent_avg_lag1
sent_std_lag1
sent_balance_lag1
sent_bullish_ratio_lag1
sent_bearish_ratio_lag1
sent_news_count_lag1
sent_change_1d_lag1
sent_ma3_lag1
sent_ma5_lag1
sent_vol_5_lag1
sent_extreme_bullish_lag1
sent_extreme_bearish_lag1
sent_x_vix_z20_lag1
sent_x_move_z20_lag1
sent_x_uso_z20_lag1
sent_bearish_ratio_x_vix_z20_lag1
sent_news_count_x_bollinger_width_lag1
Missing-day policy:
averages = NaN;
counts = 0;
ratios = NaN if denominator is 0;
rolling features use explicit min_periods.
Interaction features propagate NaN without imputation.
Canonical interaction example:
sent_x_vix_z20_lag1 = sent_avg_lag1 * vix_z20_lag1

If the canonical Phase C macro name differs, the implementation must use the registry name exactly and document the mapping in metadata.

Compute-time lag validation passes.
Future-invariance audit passes.

Verification

pytest tests/test_sentiment_aggregate.py -v
python scripts/build_daily_sentiment.py
python scripts/verify_phase.py --task D6
D7 — Sentiment feature panel integration

Goal. Join sentiment features into model-ready feature panel.

Inputs

Phase C feature panel
Daily sentiment table
Feature contracts
Feature config

Outputs

src/spy_v2/features/sentiment.py
src/spy_v2/pipeline.py extension
data/features/features_with_sentiment_<config_hash>.parquet
tests/test_features_sentiment.py

Acceptance criteria

Non-sentiment panel still builds independently.
FinBERT sentiment panel builds.
LM sentiment panel builds.
Exactly 17 sentiment columns are included.
No unregistered sentiment columns appear.
Metadata records:
source;
scorer;
registry hash;
config hash.
Leakage audit passes.
Holdout access log unchanged.

Verification

pytest tests/test_features_sentiment.py -v
python scripts/build_features.py --include-sentiment finbert
python scripts/build_features.py --include-sentiment lm
python scripts/verify_phase.py --task D7
D8 — Reddit appendix-only gate

Goal. Keep Reddit exploratory and outside headline decision-making.

Inputs

D1 Reddit smoke result
Approved access method, if available

Outputs

reports/reddit_feasibility.md
Optional Reddit appendix artifacts

Acceptance criteria

If unavailable, D8 is skipped.
If available, Reddit follows same raw/clean/score/aggregate standards.
Reddit is prohibited from:
headline matrix;
winner selection;
final deployment claim.
Reddit may appear only in:
appendix;
limitations;
future work.
No scraping workaround.

Verification

python scripts/verify_phase.py --task D8
D9 — Mechanical sentiment approval

Goal. Decide whether sentiment enters Phase E.

Inputs

Clean articles
FinBERT scores
LM scores
Sentiment panel
Leakage reports

Outputs

reports/phase_d_sentiment_report.md
data/results/phase_d/sentiment_approval.json

Acceptance criteria
Sentiment is approved only if all pass:

1. GDELT coverage >= 80% of trainable months.
2. Trading-day coverage with sent_news_count_lag1 > 0 >= 70%.
3. FinBERT scoring completion >= 98%.
4. Non-empty text rate >= 95%, or warning acknowledged if 90–95%.
5. All 17 sentiment leakage checks pass.
6. No Pearson target-correlation hard fail.
7. Feature panel join loss <= 2%.
8. Holdout access log unchanged.

Correlation policy

Pearson correlation is gated.
Spearman correlation is reported but not gated.

This is intentional and must be documented again in F8 methodology audit so it does not read like a missing check.

Required leakage checks

compute_time_lag_contract_check
source_timestamp_rule_check
market_calendar_cutoff_check
utc_to_et_conversion_check
future_invariance_check
no_negative_shift_check
no_same_day_post_close_news_check
target_correlation_pearson_check
target_correlation_spearman_report
missingness_threshold_check
rolling_window_min_periods_check
interaction_nan_propagation_check
no_target_loaded_in_sentiment_pipeline_check
no_returns_loaded_in_sentiment_pipeline_check
feature_registry_hash_check
holdout_access_log_check
feature_panel_join_loss_check

Verification

python scripts/render_phase_d_report.py
python scripts/verify_phase.py --task D9
D10 — Phase D gate

Goal. Certify sentiment readiness.

Outputs

reports/phase_d_report.md

Acceptance criteria

D0–D9 completed or optional tasks explicitly skipped.
GDELT-core panel exists.
FinBERT and LM outputs exist.
17 contracts implemented exactly.
sentiment_approval.json exists.
Reddit status documented.
Holdout unchanged.

Verification

python scripts/verify_phase.py --phase D