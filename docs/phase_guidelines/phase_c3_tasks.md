# Phase C3 Task Specifications

## C3-0: V3 Pre-window Peak
- Run `python scripts/lookup_pre_window_peak_v3.py` to find the dot-com ATH.
- Populate `config/v3/regimes.yaml` with the looked-up value.
- Gate: `config/v3/regimes.yaml` exists and contains `crisis_regime.pre_window_peak_lookup.value`.

## C3-1: MA100 Stack + Extra Technical Features
- Add to `technical.py`: `price_ma100`, `ma40_ma100_gap`, `ma100_ma200_gap`, `ma40_above_ma100`,
  `ma100_above_ma200`, `bullish_ma_stack_v3`, `bearish_ma_stack_v3`, `return_10d`, `bb_position`,
  `ema9_cross_up_sma20`, `ema9_cross_down_sma20`.
- All have `min_lag=0` and LagContract registrations.
- Tests: `tests/test_features_c3_technical.py` -- all pass.

## C3-2: QQQ + Oil Macro Features
- Add to `macro.py`: 5 transforms x QQQ (`qqq_close`) and 5 transforms x oil (`oil_close`).
- All have `min_lag=0` and LagContract registrations.
- Tests: `tests/test_features_c3_macro.py` -- all pass.

## C3-3: Cross-asset, V3 Regime Variants, V3 Interactions
- Create `cross_asset_v3.py`: `spy_qqq_ratio`, `spy_qqq_ratio_z20`.
- Add to `regimes.py`: `oil_spike_flag_v3`, `risk_off_flag_v3`.
- Add to `interactions.py`: `volume_x_oil_v3`, `bb_width_x_move_z20`, `return5d_x_move_z20`,
  `tlt_ret1d_x_move_ret1d`.
- Tests: `tests/test_features_c3_cross.py` -- all pass.

## C3-4: pipeline_v3.py + build_features.py + feature_overrides.yaml
- `pipeline_v3.py`: V3 dispatch tables (no uso_close, has qqq_close and oil_close).
- `build_features.py`: `--config v3` flag routes to V3 pipeline, writes to `data/features/v3/`.
- `config/v3/feature_overrides.yaml`: present (may be empty).
- Tests: `tests/test_pipeline_v3.py` -- all pass.

## C3-5: Gate + Docs
- `scripts/verify_phase.py --phase C3` exits 0.
- `docs/phase_guidelines/phase_c3_tasks.md` exists.

## C3-6: Run V3 Feature Build + Verify Gate
- `python scripts/build_features.py --config v3` completes without error.
- `data/features/v3/features_v3_<hash>.parquet` exists.
- Feature count in [60, 80] (expected ~69 + target = 70 columns).
- `data/results/holdout_access_v3.log` still empty (0 entries).
- `python scripts/verify_phase.py --phase C3` exits 0.
