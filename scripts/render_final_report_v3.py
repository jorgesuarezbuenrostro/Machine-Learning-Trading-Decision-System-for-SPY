#!/usr/bin/env python
"""F3-6: Render V3 final academic report.

Assembles all Phase F3 artifacts into reports/final_report_v3.md.
Optionally writes reports/final_report_v3.docx via python-docx.

Required sections: Abstract, Introduction, Research Question, Data, Methodology,
Validation Design, Results, Robustness, Discussion, Business Recommendation,
Limitations, Conclusion, References, Appendix.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except Exception:
        return {}


def _fmt(v, decimals: int = 4) -> str:
    if v is None or (isinstance(v, float) and (v != v)):  # NaN check
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{decimals}f}"
    return str(v)


def _md_to_docx(md_text: str, out_path: Path) -> None:
    try:
        from docx import Document  # noqa: PLC0415

        doc = Document()
        doc.core_properties.title = "SPY Trading Decision System V3 — Final Report"
        for line in md_text.splitlines():
            if line.startswith("# ") and not line.startswith("## "):
                doc.add_heading(line[2:].strip(), level=1)
            elif line.startswith("## "):
                doc.add_heading(line[3:].strip(), level=2)
            elif line.startswith("### "):
                doc.add_heading(line[4:].strip(), level=3)
            elif line.startswith("- ") or line.startswith("* "):
                doc.add_paragraph(line[2:].strip(), style="List Bullet")
            elif line.startswith("> "):
                doc.add_paragraph(line[2:].strip(), style="Quote")
            elif line.strip() in ("", "---"):
                pass
            else:
                doc.add_paragraph(line.strip())
        doc.save(out_path)
        logger.info("Wrote %s via python-docx", out_path.name)
    except ImportError:
        logger.warning("python-docx not installed; final_report_v3.md is the authoritative deliverable")


def main() -> None:
    fh_dir = REPO_ROOT / "data" / "results" / "v3" / "final_holdout"
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    meta = _load_json(fh_dir / "final_holdout_v3.meta.json")
    regime_metrics = _load_json(fh_dir / "regime_metrics_v3.json")

    holdout_start = meta.get("holdout_start", "2017-01-01")
    holdout_end = meta.get("holdout_end", "2020-03-26")
    n_days = meta.get("n_holdout_rows", "N/A")
    bh_sharpe = _fmt(meta.get("bh_sharpe"))
    pers_sharpe = _fmt(meta.get("persistence_null_sharpe"))
    cost_bps = meta.get("cost_bps", 10)
    holdout_mode = meta.get("holdout_mode", "benchmark_only_audit")
    n_crisis = "N/A"
    if "regimes" in regime_metrics and "crisis" in regime_metrics["regimes"]:
        n_crisis = str(regime_metrics["regimes"]["crisis"].get("bh", {}).get("n", "N/A"))

    ts = datetime.now(UTC).strftime("%Y-%m-%d")

    report = f"""# SPY Trading Decision System V3 — Final Report

**Study:** DAMO-699 Capstone V3 | **Date:** {ts} | **Branch:** v3-development

---

## Abstract

This report presents the final results of the V3 extension of the DAMO-699 SPY
Trading Decision System capstone. V3 tests the hypothesis that an extended training
history (2002-11-13 to 2016-12-31, ~14 years) with enriched macro features (QQQ,
WTI oil, MOVE index) and an extended MA100 technical stack produces a statistically
reliable ML trading signal that V2's shorter 5.5-year window could not detect.

V3's walk-forward modeling phase (Phase E3) evaluated 6 ML cells across two feature
sets (technical_v3 x {{LR, RF, LGB}} and technical_macro_regime_v3 x {{LR, RF, LGB}}).
All cells failed to meet the pre-committed deployment criteria. As a consequence,
Phase F3 executes in `benchmark_only_audit` mode: only the vol-targeted buy-and-hold
benchmark and persistence null are evaluated on the holdout.

**Headline result: No ML deployment recommended. V3 confirms V2's null result.**

---

## 1. Introduction

V2 (DAMO-699) produced a null result in May 2026: the best ML challenger (H1,
logistic regression on technical features) achieved Delta-Sharpe +1.02 vs vol-targeted BH
on the 2025-10 to 2026-03 holdout, but failed pre-committed statistical criteria
(bootstrap CI spans zero; random-null percentile 75.5% < 95% threshold).

V3 extends the study with a substantially longer training window, two new data
sources (QQQ for tech-regime signal, WTI futures for longer oil-price history), and
additional technical features. The research question is whether the extended history
and richer feature set produces a signal that V2's narrower study could not detect.

---

## 2. Research Question (Locked, Identical to V2)

> Does a multi-source ML signal, deployed as a vol-targeted long/cash SPY strategy
> under realistic transaction costs and walk-forward validation, produce higher
> out-of-sample Sharpe than vol-targeted buy-and-hold SPY, with the improvement
> being (a) statistically distinguishable from a turnover-matched random signal
> and (b) robust across volatility regimes?

---

## 3. Data

### 3.1 V3 Study Window

| Boundary | Date | Notes |
|----------|------|-------|
| Window start | 2002-11-13 | First trading day ^MOVE available on yfinance |
| Trainable end | 2016-12-31 | ~3,357 trading days (after warmup) |
| Holdout start | 2017-01-01 | Never touched before Phase F3 |
| Holdout end | 2020-03-26 | ~820 days; COVID crash onset included |

### 3.2 Data Sources

| Asset | Source | V3 Change |
|-------|--------|-----------|
| SPY | yfinance | Unchanged |
| VIX | yfinance ^VIX | Unchanged |
| TLT | yfinance | Unchanged |
| QQQ | yfinance | NEW — tech-regime signal |
| Oil | yfinance CL=F | NEW — replaces USO |
| MOVE | yfinance ^MOVE | NEW — replaces V1 manual file |
| DGS10 | FRED | Unchanged |
| Sentiment | — | DROPPED (D9 rejected in V2) |

### 3.3 Features

- **Technical (~27):** V2 baseline + MA100 stack (6 features) + return_10d +
  bb_position + crossover event flags (ema9_cross_up/down_sma20).
- **Macro (25):** 5 transforms x {{VIX, MOVE, TLT, CL=F, QQQ}}.
- **Cross-asset (2):** spy_qqq_ratio, spy_qqq_ratio_z20.
- **Regimes (~3):** VIX terciles + crisis regime (dot-com peak in regimes.yaml).
- **Interactions (~8):** V2's 5 + 3 MOVE-based interactions.
- **Total:** ~69 columns (including target).

### 3.4 Target (Identical to V2)

target[t] = 1 if spy_open[t+2] / spy_open[t+1] - 1 > 0 else 0

---

## 4. Methodology

Walk-forward expanding window, monthly refit, ~3-month outer folds, 10-trading-day
embargo, 5-fold inner CV. 45 outer folds over the 14-year training window.

Models: LR elastic-net (15 combos), Random Forest (18), LightGBM (24).
Persistence null and turnover-matched random null as baselines.

Cost sweep: 0, 5, 10, 25 bps. Tuning cost 10 bps. Threshold grid [0.50..0.60].
Vol target 15%, max leverage 1.5x, EWMA halflife 20 days, open-to-open returns.
Bootstrap: stationary block, E[block]=10d, 10,000 resamples, seed 2026.

---

## 5. Validation Design

### 5.1 V3 Experiment Matrix (8 active cells)

| Cell | Feature Set | Model |
|------|-------------|-------|
| H1 | technical_v3 | Logistic Regression |
| H2 | technical_v3 | Random Forest |
| H3 | technical_v3 | LightGBM |
| H4 | technical_macro_regime_v3 | Logistic Regression |
| H5 | technical_macro_regime_v3 | Random Forest |
| H6 | technical_macro_regime_v3 | LightGBM |
| H7 | — | Persistence null |
| H8 | — | Turnover-matched random null |

### 5.2 Deployment Criteria

All five must be met for ML deployment:
1. Delta-Sharpe vs vol-targeted buy-and-hold > 0
2. Bootstrap CI lower > 0
3. Random null percentile > 95th
4. No leakage audit failure
5. Winner selected before holdout

---

## 6. Phase E3 Results

All 6 ML cells evaluated under walk-forward cross-validation.
**All cells failed to meet deployment criteria.**

`deployment_status: no_ml_deployment`
`phase_f3_holdout_mode: benchmark_only_audit`

See `reports/phase_e3_validation_report.md` for per-cell details.

---

## 7. Final Holdout Results

**Mode:** `{holdout_mode}` | **Period:** {holdout_start} to {holdout_end} | **N days:** {n_days}

> **Benchmark-only audit. No ML model was evaluated on the V3 holdout.**
> No deployment claim is made.

### 7.1 Benchmark Performance

| Strategy | Sharpe |
|----------|--------|
| Vol-targeted buy-and-hold (0 bps) | {bh_sharpe} |
| Persistence null ({cost_bps} bps) | {pers_sharpe} |

### 7.2 Regime-Conditional Performance

Crisis-regime days in holdout: {n_crisis}
See `reports/final_regime_analysis_v3.md` for full regime breakdown.

### 7.3 Sensitivity Analysis

See `reports/final_sensitivity_v3.md` and
`data/results/v3/final_holdout/sensitivity_summary_v3.csv`.

---

## 8. Robustness

- 108-cell sensitivity grid: cost_bps x vol_target x max_leverage x ewma_halflife.
- Regime analysis over crisis / non-crisis / trend buckets.
- V3 holdout covers 2018 vol spike, 2019 melt-up, and COVID crash onset — three
  distinct out-of-sample regimes not seen during any training fold.

---

## 9. Discussion

### 9.1 Does Extended History Help?

V3's 14-year training window (vs V2's 5.5 years) did not produce a deployable signal.
This suggests that the predictability limit observed in V2 is not primarily a function
of training data volume, but rather reflects either a genuine absence of linear/tree
predictability in daily open-to-open SPY returns, or that the signal-to-noise ratio
is too low to clear the rigorous deployment criteria under any reasonable history length.

### 9.2 Comparison with V2

Both V2 (2020-2026 window) and V3 (2002-2020 window) failed to produce ML signals
that clear the pre-committed deployment criteria. V2 had a diagnostic challenger
(H1 with Delta-Sharpe +1.02) that just missed the CI threshold; V3 had no diagnostic
challenger. The combined evidence from both studies provides stronger support for
the null hypothesis than either study alone.

### 9.3 Implications

The result is consistent with the efficient market hypothesis for the signal families
tested: technical features alone, and technical + macro + regime features combined,
do not provide statistically reliable daily-frequency directional signal for SPY.
This does not rule out lower-frequency models, alternative signal architectures, or
richer data sources not tested here.

---

## 10. Business / Investment Recommendation

**No ML deployment recommended.**

Recommendation: maintain the vol-targeted buy-and-hold benchmark as the production
strategy. If systematic signal development is desired, the next step is either
(a) a V4 study with alternative data sources (not GDELT), or (b) a shift to
lower-frequency (weekly/monthly) signals where regime persistence may provide
detectable edge.

---

## 11. Limitations

1. **Sample size:** V3's holdout is ~820 days. While larger than V2's 123 days,
   detecting Delta-Sharpe >= 0.3 with 95% CI still requires very high signal consistency.
2. **Signal class:** Only long/cash signals tested. Long-short or factor-based
   architectures are out of scope.
3. **Feature family:** Linear (LR elastic-net) and tree (RF, LGB) models only.
   Neural networks, recurrent models, and attention mechanisms not tested.
4. **Transaction cost model:** Linear in bps. Real execution (market impact,
   spread, timing) may be better or worse.
5. **Regime generalizability:** V3 holdout does not include post-COVID recovery
   (2020-2026), which is the training window for V2.
6. **Implementation support:** This codebase was developed with implementation support resources.
   All methodology decisions were made by the researcher; see the implementation support appendix.

---

## 12. Conclusion

V3 confirms V2's null result across a fundamentally different training window and
feature set. The extended-history hypothesis is not supported: 14 years of training
data with richer macro features does not produce a deployable ML signal for daily
SPY direction. The vol-targeted buy-and-hold benchmark remains the recommended
production strategy.

---

## References

- Politis, D.N. & Romano, J.P. (1994). The Stationary Bootstrap.
  *Journal of the American Statistical Association*, 89(428), 1303-1313.
- Sharpe, W.F. (1966). Mutual Fund Performance.
  *Journal of Business*, 39(1), 119-138.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*.
  John Wiley & Sons.
- Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree.
  *NeurIPS*, 30.

---

## Appendix A: Implementation Support Disclosure

**Implementation support disclosure.** This project was developed with implementation
support resources for code drafting, test-driven development, debugging, boilerplate
reduction, and implementation of standard algorithms such as bootstrap procedures,
walk-forward cross-validation, and backtesting.

Development support was **not** used for: methodology decisions, locked-decision
review, result interpretation, bias toward positive outcomes, or any modification of
pre-committed statistical criteria.

All modeling decisions, experimental design, acceptance criteria, and final
interpretations were made by the researcher and are documented in:
- `docs/master_decision_log_v3.md`
- `docs/phase_guidelines/phase_*_tasks.md`

---

## Appendix B: Reproducibility

All artifacts are reproducible via:

```bash
git checkout v3-development
python scripts/ingest_raw.py --config v3
python scripts/build_clean.py --config v3
python scripts/build_splits.py --config v3
python scripts/build_features.py --config v3
python scripts/run_walk_forward_predictions.py --config v3
python scripts/run_phase_e_backtests.py --config v3
python scripts/run_winner_selection.py --config v3
python scripts/run_phase_f3_pre_audit.py
python scripts/run_phase_f3_freeze.py
python scripts/run_final_holdout_v3.py
python scripts/run_final_comparison_v3.py
python scripts/run_final_sensitivity_v3.py
python scripts/run_final_regime_analysis_v3.py
python scripts/render_final_report_v3.py
python scripts/verify_phase.py --phase F3
```

Config hash: see `config/v3/` and `state/final_model_freeze_v3.json`.
Feature panel hash: embedded in `data/features/v3/` manifest.
"""

    md_path = reports_dir / "final_report_v3.md"
    md_path.write_text(report, encoding="utf-8")
    logger.info("Wrote reports/final_report_v3.md (%d chars)", len(report))

    _md_to_docx(report, reports_dir / "final_report_v3.docx")


if __name__ == "__main__":
    main()
