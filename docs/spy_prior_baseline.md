# Baseline Findings to Replicate and Contrast  
## Prior Project: *AI-Enhanced Trading Recommendation System for the SPY ETF Using Technical, Macroeconomic, and Sentiment Signals*

**Purpose of this file:**  
This document summarizes the most important methodological decisions, empirical findings, and limitations from the prior DAMO-630 final project so they can be replicated, stress-tested, and contrasted against the new DAMO-699 Capstone model.

**Primary use in the new Capstone:**  
Use this as a comparison checklist. For every new result, ask:  
1. Did the data coverage change?  
2. Did the target definition change?  
3. Did the validation design change?  
4. Did the feature set change?  
5. Did the model class change?  
6. Did the decision rule change?  
7. Did the evaluation metric change from prediction accuracy to trading performance?

---

## 1. 🔍 Key Insights

The prior project’s strongest result was not the raw predictive model, but the **decision-filtering layer**: applying a probability threshold of **0.55** improved executed-trade accuracy from **0.536** to **0.566**, while reducing the number of trades from **179** to **113**. This is the main finding to replicate and challenge in the new Capstone.

The prior model suggested that **macro-risk and interaction variables** were more informative than isolated price signals. The new model should test whether this remains true under stricter validation, broader data coverage, transaction costs, and real backtesting.

---

## 2. 🧠 Strategic Apporach

### Prior project framing

The prior project asked:

> How can machine learning integrate technical indicators, macroeconomic risk signals, and financial news sentiment to support reliable Buy or Sell decisions while controlling risk exposure?

The strategic value of the project was that it moved beyond a simple price-prediction task and framed the model as a **financial decision-support system**. The system was intended to reduce noisy decisions, filter low-confidence signals, identify favorable market conditions, and improve consistency in trading decisions.

### What should be preserved in the Capstone

The new Capstone should preserve the strongest strategic idea:

> The goal is not to maximize the number of predictions. The goal is to generate fewer, more reliable, risk-aware trading decisions.

This means the new project should evaluate the model at two levels:

1. **Prediction layer:** Does the model correctly predict the next market direction?
2. **Decision layer:** Do the model’s signals produce economically useful trades after costs, risk controls, and realistic validation?

### What should be upgraded

The prior project was strong as a prototype, but the Capstone should upgrade it into a publishable-style research design by adding:

- Walk-forward or expanding-window validation instead of a single 80/20 chronological split.
- Full backtesting with transaction costs, drawdown, turnover, exposure, and benchmark comparison.
- Economic metrics such as Sharpe ratio, Sortino ratio, CAGR, maximum drawdown, hit rate, and average trade return.
- Regime analysis to test whether the model works differently in low-volatility, high-volatility, bullish, bearish, or crisis-like periods.
- Robust comparison across feature groups: technical-only, technical + macro, technical + sentiment, and technical + macro + sentiment.

---

## 3. ⚙️ Methodology

## 3.1 Prior data structure

The prior project integrated three categories of data:

| Data family | Variables / examples | Role in the model |
|---|---|---|
| Technical market data | SPY Open, High, Low, Close, Volume | Captured price behavior, trend, volatility, and volume structure |
| Macroeconomic / risk indicators | VIX, USO, MOVE | Captured market volatility, oil-price proxy behavior, and bond-market volatility |
| Sentiment data | FinBERT-based financial-news sentiment | Converted unstructured news into daily sentiment signals |

The technical market data covered **2021–2025** and included SPY OHLCV variables. The macro variables listed in the report were VIX, USO, and MOVE. Sentiment was created from financial news headlines/articles and aggregated to daily frequency.

### Replication requirement for new model

To compare fairly, the Capstone should recreate the same feature families first before adding new complexity.

Minimum replication feature groups:

1. **Technical-only baseline**
2. **Technical + macro**
3. **Technical + macro + sentiment**
4. **Full model + threshold decision system**

Recommended extension groups:

5. **Technical + macro + sentiment + market regime features**
6. **Technical + macro + sentiment + lagged features only**
7. **Technical + macro + sentiment + transaction-cost-aware threshold**

---

## 3.2 Prior feature engineering

The prior project engineered features in three main groups.

### A. Technical indicators

The report listed:

- MA20
- MA40
- MA200
- EMA9
- Momentum indicators
- Volatility measures
- Volume ratios

A key visual and conceptual example was the bullish moving-average structure:

> EMA9 > MA20 > MA40 > MA200

This was used as a trend/momentum interpretation rule.

### B. Macroeconomic regime features

The report described regime variables such as:

- High-volatility regime
- Interest-rate stress regime
- Oil-shock regime

However, the prior report did not fully document the exact mathematical construction of each regime variable. This is a replication risk.

### C. Interaction features

The report emphasized that interaction variables were important, including:

- Moving-average gap × bond volatility
- Volume variation × oil price changes
- Return versus volatility relationship

These interactions are important to replicate because the prior interpretation claimed that market behavior is better explained when technical conditions are conditioned on macro-risk environments.

### Replication requirement for new model

For the Capstone, every engineered feature should have a reproducible formula, such as:

```text
ma20_ma40_gap = (MA20 - MA40) / MA40
ema9_above_ma20 = 1 if EMA9 > MA20 else 0
vix_high_regime = 1 if VIX > rolling_quantile(VIX, 0.75) else 0
ma20_ma40_x_move = ma20_ma40_gap * MOVE_lag1
```

Critical rule:

> All features must be lagged or constructed using only information available at the decision time. No same-day close-derived feature should be used to predict a decision that would have been made before that close was known.

---

## 3.3 Prior target and prediction horizon

The prior project stated that the system aimed to predict where SPY would move within the **next five days** and convert that prediction into Buy/Sell decisions.

### Replication issue

The prior report does not fully specify the exact target formula. For the new Capstone, this must be explicit.

Recommended target definitions to test:

```text
forward_return_5d = Close[t+5] / Close[t] - 1
target_binary = 1 if forward_return_5d > 0 else 0
```

Alternative thresholded target:

```text
BUY = 1 if forward_return_5d > +x%
SELL = 0 if forward_return_5d < -x%
HOLD / NO TRADE = excluded or treated separately
```

For strict comparison with the prior model, define whether the prior system was effectively binary Buy/Sell or whether Hold/No Trade was introduced only through probability thresholds.

---

## 3.4 Prior models tested

The prior project tested:

| Model | Accuracy | Interpretation from prior report |
|---|---:|---|
| Random Forest | 0.525 | Baseline nonlinear model |
| Logistic Regression | 0.536 | Best raw predictive performance |
| Logistic + PCA | 0.514 | Reduced-complexity model |
| Logistic + Threshold 0.55 | 0.566 | Best decision performance |

### Main technical finding

Logistic Regression was selected because it had:

- Higher predictive accuracy than Random Forest
- Better interpretability
- More stable behavior
- Clear coefficient-based explanation

### Replication requirement

The Capstone should rerun at least the same model classes:

1. Logistic Regression
2. Random Forest
3. Logistic Regression + PCA
4. Logistic Regression + thresholding

Then add stronger challengers:

5. Gradient Boosting / XGBoost / LightGBM
6. Regularized Logistic Regression with elastic net
7. Simple MLP only if the sample size and walk-forward design justify it
8. Ensemble or calibrated model only if calibration is evaluated properly

---

## 3.5 Prior validation design

The prior project used:

```text
Training data: 80%
Testing data: 20%
Data shuffling: disabled
Validation type: chronological train-test split
```

This was directionally correct because shuffling was disabled. However, for a Capstone-level financial time-series project, one split is not enough.

### Upgrade required for Capstone

Use:

```text
Walk-forward validation
Expanding-window or rolling-window retraining
Out-of-sample reporting by fold
Final untouched test period
```

Recommended structure:

```text
Fold 1: Train 2020–2022 → Test 2023 Q1
Fold 2: Train 2020–2023 Q1 → Test 2023 Q2
Fold 3: Train 2020–2023 Q2 → Test 2023 Q3
...
Final: Train all prior data → Test final holdout period
```

This will help explain why new results may differ from the old project: the old result may have benefited from a favorable split, while the new result will measure stability across regimes.

---

## 4. 📊 Analytics Implications

## 4.1 Prediction vs. decision performance

The most important analytical distinction from the prior project is:

| Layer | Prior metric | Main result |
|---|---:|---|
| Raw prediction | Accuracy | Logistic Regression = 0.536 |
| Decision-filtered prediction | Executed-trade accuracy | Threshold 0.55 = 0.566 |
| Trade frequency | Number of trades | Reduced from 179 to 113 |

### Interpretation

The threshold improved accuracy by filtering out uncertain signals.

Calculation:

```text
Accuracy improvement = 0.566 - 0.536 = 0.030
Relative improvement = 0.030 / 0.536 = 5.60%
Trade reduction = 179 - 113 = 66 trades
Relative trade reduction = 66 / 179 = 36.87%
```

This means the model sacrificed approximately **36.87%** of potential trades to gain approximately **3.0 percentage points** of executed-trade accuracy.

### Capstone implication

The new model should not only ask:

> Is the model more accurate?

It should ask:

> Does the model improve the quality of trades after filtering, costs, and risk constraints?

---

## 4.2 Threshold behavior from prior project

Prior threshold evaluation:

| Threshold | Trades | Accuracy |
|---:|---:|---:|
| 0.50 | 179 | 0.536 |
| 0.55 | 113 | 0.566 |
| 0.60 | 58 | 0.552 |
| 0.65 | 33 | 0.455 |
| 0.70 | 16 | 0.375 |

### Key pattern

The threshold of **0.55** was the best balance between confidence and trading activity. Higher thresholds reduced trades too aggressively and became unstable.

### What to test in new model

Replicate this exact table, but add:

| New metric | Why it matters |
|---|---|
| Average trade return | Accuracy alone ignores payoff size |
| Cumulative return | Measures portfolio growth |
| Sharpe ratio | Measures risk-adjusted performance |
| Maximum drawdown | Measures downside risk |
| Turnover | Connects to transaction costs |
| Exposure | Shows how often capital is at risk |
| Benchmark excess return | Compares strategy against buy-and-hold SPY |

---

## 4.3 Prior feature interpretation

The prior report identified the strongest feature families as:

- Bond-market volatility indicators
- Oil-price changes
- Moving-average relationships
- Market-regime interaction variables

The Logistic Regression coefficient chart listed important features such as:

- `ema9_above_ma20`
- `MOVE_Close_z20_lag1`
- `ma20_above_ma40`
- `MOVE_Close_dist_ma10_lag1`
- `USO_Close_ret_5d_lag1`
- `ma40_ma200_gap`
- `move_stress_regime_lag1`
- `return_1d`
- `bollinger_x_move_lag1`
- `price_ema9`
- `oil_spike_regime_lag1`
- `bearish_ma_stack`
- `risk_off_regime_lag1`
- `ma20_ma40_x_move_lag1`
- `ema9_ma20_x_vix_lag1`

### Interpretation to replicate

The prior model implies that SPY directional decisions were not driven only by price trend. Instead, they were influenced by whether the trend occurred under supportive or stressed macro conditions.

### Capstone test

For each top feature, evaluate:

1. Does it remain important across folds?
2. Does it remain important across model families?
3. Does it remain important after transaction costs?
4. Does it have the expected economic sign?
5. Does it work differently in high-VIX and low-VIX regimes?

---

## 4.4 PCA finding

The prior project found:

```text
Original feature count: 65
Reduced PCA components: approximately 12
Variance preserved: approximately 90%
PCA model accuracy: 0.514
Full Logistic Regression accuracy: 0.536
```

### Interpretation

PCA reduced dimensionality but weakened predictive accuracy. The prior project retained the full feature set because it preserved both predictive performance and interpretability.

### Capstone implication

PCA should not be treated as an automatic improvement. In financial modeling, PCA may reduce noise, but it can also remove economically meaningful feature structure. The new Capstone should compare:

- Full interpretable feature model
- PCA model
- Regularized model
- Feature-selected model

The strongest Capstone contribution would be to show whether interpretability and performance can be preserved through regularization or robust feature selection rather than PCA.

---

## 5. Decision Impact and Decision

## 5.1 Prior business value

The prior system supported decision-making through:

- Market opportunity identification
- Risk exposure reduction
- Trade selection improvement
- Decision consistency
- Avoidance of low-confidence trades

The main business insight was:

> Reliable decision-making requires filtering uncertain signals rather than maximizing prediction frequency.

## 5.2 Decision logic to replicate

Prior decision rule:

```text
BUY if P(BUY) >= 0.55
SELL if P(BUY) <= 0.45
NO TRADE otherwise
```

This is a useful decision-support framework because it introduces a confidence band.

## 5.3 Capstone decision upgrade

The new model should translate probabilities into a portfolio action:

```text
If P(BUY) >= upper_threshold and risk filters pass:
    Enter or maintain long SPY exposure
elif P(BUY) <= lower_threshold:
    Move to cash or hedge
else:
    No trade / maintain previous state depending on strategy design
```

Recommended practical variants:

| Strategy type | Decision |
|---|---|
| Long-only | Buy SPY or hold cash |
| Long/cash | Enter SPY when signal is positive, exit to cash when negative |
| Long/short | Buy SPY or short SPY |
| Risk-managed long-only | Buy only when signal and volatility filter agree |

For a Capstone, the safest institutional framing is **long/cash** rather than aggressive shorting.

---

## 6. 🚨 Risk and Mitigation

## 6.1 Prior limitations explicitly stated

The prior report identified four limitations:

1. Limited historical sentiment data
2. Changing market conditions
3. Absence of transaction cost modeling
4. No full backtesting implementation

These are the most important reasons why new results may change.

---

## 6.2 Key methodological risks for replication

| Risk | Why it matters | Mitigation in Capstone |
|---|---|---|
| Single 80/20 split | May overstate performance if test period is favorable | Walk-forward validation |
| Accuracy-only evaluation | Ignores payoff size and risk | Add Sharpe, drawdown, CAGR, average trade return |
| No transaction costs | Overstates strategy profitability | Include commissions/slippage assumptions |
| Limited sentiment history | Sentiment may dominate only in a short sample | Run models with and without sentiment |
| Feature leakage | Financial features can accidentally use future information | Lag all features and define decision timestamp |
| PCA interpretability loss | Components are harder to explain economically | Compare PCA with regularization and feature selection |
| Threshold overfitting | 0.55 may be optimal only for the prior split | Tune threshold inside training folds only |
| Regime instability | A model may work in one market regime and fail in another | Report results by volatility/trend regime |

---

## 6.3 Why new results may differ from the old project

Use this section when interpreting Capstone results.

New results may change because of:

1. **Different sample period**  
   Adding 2026 or earlier historical data may alter class balance, volatility regimes, and macro relationships.

2. **Different target definition**  
   A 1-day target, 5-day target, thresholded return target, or long/cash target will produce different labels.

3. **Different validation design**  
   Walk-forward validation is harder than a single train-test split and usually gives a more realistic estimate.

4. **Transaction costs**  
   A strategy that looks good before costs may become weak after costs if turnover is high.

5. **Sentiment coverage**  
   Sentiment features may improve results only when news coverage is dense and timestamp alignment is reliable.

6. **Feature lagging discipline**  
   Strict lagging may reduce performance if the prior model accidentally used same-day information unavailable at decision time.

7. **Model calibration**  
   Probability thresholds depend on calibrated probabilities. A model can be accurate but poorly calibrated.

---

## 7. 📈 Potential Improvements

## 7.1 Minimum A+ replication table

The Capstone should include a table like this:

| Experiment | Feature set | Model | Validation | Accuracy | Sharpe | Max drawdown | Trades | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| E1 | Technical | Logistic | Walk-forward | TBD | TBD | TBD | TBD | Baseline |
| E2 | Technical + Macro | Logistic | Walk-forward | TBD | TBD | TBD | TBD | Tests macro contribution |
| E3 | Technical + Macro + Sentiment | Logistic | Walk-forward | TBD | TBD | TBD | TBD | Tests sentiment contribution |
| E4 | Full + Threshold | Logistic | Walk-forward | TBD | TBD | TBD | TBD | Replicates prior decision system |
| E5 | Full + Threshold + Costs | Logistic | Walk-forward | TBD | TBD | TBD | TBD | More realistic strategy |
| E6 | Full + Alternative ML | XGBoost / RF / MLP | Walk-forward | TBD | TBD | TBD | TBD | Model robustness |

---

## 7.2 Minimum A+ backtesting outputs

The new project should report:

| Output | Required comparison |
|---|---|
| Cumulative return curve | Strategy vs. buy-and-hold SPY |
| Drawdown curve | Strategy vs. buy-and-hold SPY |
| Monthly / quarterly returns | Stability across time |
| Trade log summary | Number of trades, hit rate, average return |
| Regime performance | Low VIX vs. high VIX, bull vs. bear |
| Feature importance stability | Across folds and models |
| Threshold sensitivity | 0.50, 0.55, 0.60, 0.65, 0.70 |
| Cost sensitivity | 0 bps, 5 bps, 10 bps, 25 bps |

---

## 7.3 Recommended research question for the Capstone

Strong version:

> To what extent can a multi-source machine learning framework integrating technical indicators, macroeconomic risk variables, and financial news sentiment generate risk-adjusted trading decisions for SPY that outperform a buy-and-hold benchmark under walk-forward validation and transaction-cost-aware backtesting?

Alternative version:

> Does the integration of macroeconomic regime variables and FinBERT-based sentiment improve the out-of-sample economic performance of SPY trading signals beyond technical indicators alone?

Most publication-oriented version:

> Can probability-calibrated machine learning models convert heterogeneous financial signals into economically meaningful SPY trading decisions across market regimes, after accounting for transaction costs, model uncertainty, and walk-forward validation?

---

## 7.4 What exactly to replicate first

Before improving the model, replicate these prior elements:

### Replication Checklist

- [ ] SPY OHLCV data
- [ ] VIX, USO, MOVE macro-risk indicators
- [ ] FinBERT sentiment aggregation at daily frequency
- [ ] MA20, MA40, MA200, EMA9
- [ ] Moving-average relationship flags
- [ ] Macro regime variables
- [ ] Technical × macro interaction features
- [ ] Logistic Regression baseline
- [ ] Random Forest benchmark
- [ ] PCA version
- [ ] 80/20 chronological split as a legacy benchmark
- [ ] Threshold table from 0.50 to 0.70
- [ ] Best prior threshold: 0.55
- [ ] Confusion matrix and classification report
- [ ] Top feature importance / coefficient chart

Then add:

- [ ] Walk-forward validation
- [ ] Transaction costs
- [ ] Backtesting
- [ ] Risk-adjusted returns
- [ ] Regime analysis
- [ ] Calibration analysis
- [ ] SHAP or coefficient stability analysis
- [ ] Reproducible Databricks / GitHub pipeline

---

## 7.5 Contrast template for new results

Use this table after running the Capstone model.

| Question | Prior project result | New Capstone result | Interpretation |
|---|---:|---:|---|
| Did Logistic Regression remain competitive? | Accuracy = 0.536 | TBD | TBD |
| Did thresholding improve decision quality? | 0.55 accuracy = 0.566 | TBD | TBD |
| Did 0.55 remain optimal? | Yes | TBD | TBD |
| Did PCA reduce performance? | PCA accuracy = 0.514 | TBD | TBD |
| Did macro/interactions dominate? | Yes, according to feature interpretation | TBD | TBD |
| Did sentiment add value? | Included in best final model | TBD | TBD |
| Did the strategy beat buy-and-hold? | Not tested | TBD | Critical Capstone addition |
| Did transaction costs change the conclusion? | Not tested | TBD | Critical Capstone addition |
| Did results hold across regimes? | Not tested | TBD | Critical Capstone addition |

---

## 8. Final baseline narrative to reuse in the Capstone

The prior project established a useful prototype for a multi-source SPY trading decision system. Its main empirical finding was that a transparent Logistic Regression model using technical, macroeconomic, and sentiment features achieved modest raw predictive accuracy, while a probability-based threshold improved executed-trade accuracy by filtering uncertain signals. The most important analytical claim was that macro-risk and interaction variables appeared to provide stronger decision value than isolated price indicators. However, the prior system was limited by a single chronological split, limited sentiment history, no transaction-cost modeling, and no full backtesting. Therefore, the new Capstone should treat the prior results as a baseline hypothesis rather than a final conclusion. The upgraded project should test whether those findings remain valid under walk-forward validation, cost-aware backtesting, and risk-adjusted performance evaluation.

---

## 9. Numeric baseline registry

| Item | Prior value |
|---|---:|
| Technical data period | 2021–2025 |
| Raw Logistic Regression accuracy | 0.536 |
| Random Forest accuracy | 0.525 |
| Logistic + PCA accuracy | 0.514 |
| Best threshold | 0.55 |
| Threshold 0.50 trades | 179 |
| Threshold 0.50 accuracy | 0.536 |
| Threshold 0.55 trades | 113 |
| Threshold 0.55 accuracy | 0.566 |
| Threshold 0.60 trades | 58 |
| Threshold 0.60 accuracy | 0.552 |
| Threshold 0.65 trades | 33 |
| Threshold 0.65 accuracy | 0.455 |
| Threshold 0.70 trades | 16 |
| Threshold 0.70 accuracy | 0.375 |
| PCA original features | 65 |
| PCA components | ~12 |
| PCA variance preserved | ~90% |
| Validation design | 80/20 chronological split |
| Stated limitations | Limited sentiment history, changing markets, no transaction costs, no full backtesting |

---

## 10. Notes on evidence quality

The items above are extracted from the prior final project report. Some concepts were clearly stated but not fully operationalized in formula form. In particular, the exact definitions of the target variable, regime features, and some interaction variables should be reconstructed from the original code if available. If the code is not available, the new Capstone should document these formulas explicitly and treat the prior report as a conceptual and empirical baseline, not as a complete reproducibility package.

