"""Render portfolio figures from committed snapshots and cached team results.

This script does not run the research pipeline or access protected holdout inputs.
The Phase 2 charts read the team's already-published backtest outputs only.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from portfolio.analysis import coverage_table, load_snapshots  # noqa: E402

ASSETS = ROOT / "portfolio" / "assets"
NAVY = "#0b182b"
INK = "#16273d"
MUTED = "#5b6b80"
TEAL = "#087f8c"
MINT = "#55d9c5"
ORANGE = "#e8a85b"
LIGHT = "#eff4f7"
BLUE = "#486a9b"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ccd6df",
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=150, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def title(fig, eyebrow, headline, subtitle):
    fig.text(0.06, 0.96, eyebrow, color=TEAL, fontsize=10, fontweight="bold", va="top")
    fig.text(0.06, 0.90, headline, fontsize=22, fontweight="bold", va="top")
    fig.text(0.06, 0.83, subtitle, color=MUTED, fontsize=11, va="top")


def hero():
    fig = plt.figure(figsize=(14, 5.3), facecolor=NAVY)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch((0.055, 0.825), 0.64, 0.085, boxstyle="round,pad=0.006", facecolor="#173c48", edgecolor="none")
    )
    ax.text(
        0.074,
        0.867,
        "SHORTLISTED FOR PRESENTATION  /  COHORT OF 42 POSTER PROJECTS",
        color=MINT,
        fontsize=10,
        fontweight="bold",
        va="center",
    )
    ax.text(0.055, 0.745, "From market signals", color="white", fontsize=35, fontweight="bold", va="top")
    ax.text(0.055, 0.60, "to evidence-based decisions", color="white", fontsize=35, fontweight="bold", va="top")
    ax.text(0.058, 0.43, "SPY  /  MACHINE LEARNING TRADING DECISION SYSTEM", color=MINT, fontsize=12, fontweight="bold")
    ax.text(
        0.058,
        0.35,
        "Data collection  +  time-aware validation  +  practical interpretation",
        color="#c4d1df",
        fontsize=12,
    )
    for x, big, small in [
        (0.058, "3 phases", "Explore → validate → test robustness"),
        (0.42, "45 folds", "Final-phase walk-forward validation"),
        (0.75, "6 ML cells", "Evaluated against pre-set criteria"),
    ]:
        ax.text(x, 0.22, big, fontsize=23, color="white", fontweight="bold")
        ax.text(x, 0.16, small, fontsize=9, color="#a8bdd1")
    ax.text(
        0.058,
        0.055,
        "JORGE SUÁREZ  •  TEAM CAPSTONE  •  MASTER OF DATA ANALYTICS  •  UNF, CANADA",
        color="#a8bdd1",
        fontsize=9,
    )
    fig.savefig(ASSETS / "hero.png", dpi=150, facecolor=NAVY, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def roadmap():
    fig = plt.figure(figsize=(14, 5.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    title(
        fig,
        "RESEARCH DESIGN",
        "Three phases, increasingly demanding evidence",
        "Each phase changed the validation question. The periods and protocols are not directly comparable.",
    )
    cards = [
        (
            "01",
            "EXPLORE",
            "Could the signals be useful?",
            "Technical, macro and sentiment\nexperiments; LR, RF and MLP.",
            "Some defensive behavior;\nregime-dependent performance.",
            "Investigate further",
        ),
        (
            "02",
            "VALIDATE",
            "Does the candidate survive testing?",
            "Protected holdout, volatility targeting,\ncosts, bootstrap and random nulls.",
            "Lower holdout drawdown;\nstatistical evidence inconclusive.",
            "Diagnostic challenger only",
        ),
        (
            "03",
            "TEST ROBUSTNESS",
            "Does the evidence generalize?",
            "Earlier history, 45 walk-forward folds;\nLR, RF and LightGBM across 6 cells.",
            "All 6 ML cells underperformed\nthe risk-matched benchmark.",
            "No ML deployment",
        ),
    ]
    for i, (number, name, question, design, finding, decision) in enumerate(cards):
        x = 0.055 + i * 0.31
        ax.add_patch(
            FancyBboxPatch((x, 0.12), 0.285, 0.61, boxstyle="round,pad=0.012", facecolor=LIGHT, edgecolor="none")
        )
        ax.text(x + 0.02, 0.665, number, color=TEAL, fontsize=26, fontweight="bold")
        ax.text(x + 0.075, 0.68, name, fontsize=11, fontweight="bold", va="center")
        ax.text(x + 0.02, 0.565, question, fontsize=10.5, fontweight="bold")
        ax.text(x + 0.02, 0.485, design, fontsize=10, color=MUTED, linespacing=1.6, va="top")
        ax.text(x + 0.02, 0.335, finding, fontsize=10, linespacing=1.6, va="top")
        ax.text(x + 0.02, 0.17, decision.upper(), fontsize=9, color=TEAL, fontweight="bold")
        if i < 2:
            ax.annotate(
                "",
                xy=(x + 0.307, 0.42),
                xytext=(x + 0.286, 0.42),
                arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.8},
            )
    save(fig, "research-roadmap.png")


def phase1():
    rows = json.loads((ROOT / "portfolio/evidence/phase1_subperiod_analysis.json").read_text())[:4]
    fig = plt.figure(figsize=(13, 5.6))
    title(
        fig,
        "PHASE 1  /  EXPLORATORY",
        "Defensive behavior came with opportunity cost",
        "Technical + macro Logistic Regression; selected subperiods from the original exploratory analysis.",
    )
    ax = fig.add_axes([0.10, 0.23, 0.84, 0.49])
    x = np.arange(4)
    for offset, key, label, color in [
        (-0.18, "strategy_cumret", "Exploratory ML strategy", TEAL),
        (0.18, "benchmark_cumret", "Passive SPY", BLUE),
    ]:
        bars = ax.bar(x + offset, [r[key] for r in rows], 0.32, color=color, label=label)
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.008 if value >= 0 else -0.016),
                f"{value:+.1%}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=10,
            )
    ax.set_xticks(x, ["Bear 2022", "Recovery 2023", "Bull 2024", "Recent 2025–26"])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(-0.22, 0.34)
    ax.set_ylabel("Cumulative return within each subperiod")
    ax.axhline(0, color="#bcc9d5", lw=0.8)
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    fig.text(
        0.06,
        0.08,
        "Exploratory comparisons; not the later risk-matched protocol. "
        "Subperiod performance is not evidence of deployable alpha.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "phase1-regime-tradeoff.png")


def phase2():
    folder = ROOT / "data/results/final_holdout"
    comparison = json.loads((folder / "final_comparison.json").read_text())
    strategy = pd.read_parquet(folder / "final_holdout_backtest.parquet")
    benchmark = pd.read_parquet(folder / "final_holdout_bh_backtest.parquet")
    assert strategy.index.equals(benchmark.index)
    assert len(strategy) == comparison["n_holdout_days"] == 123
    fig = plt.figure(figsize=(14, 7))
    title(
        fig,
        "PHASE 2  /  PROTECTED HOLDOUT",
        "A useful defensive result, with unresolved uncertainty",
        "123 scored return observations  •  Oct 2025–Mar 2026  •  H1 technical Elastic Net Logistic Regression",
    )
    ax = fig.add_axes([0.08, 0.37, 0.55, 0.37])
    for frame, label, color in [
        (strategy, "H1 diagnostic challenger", TEAL),
        (benchmark, "Vol-targeted buy-and-hold", BLUE),
    ]:
        ax.plot(frame.index, frame.equity_curve * 100, color=color, lw=2, label=label)
    ax.set_ylabel("Growth of 100 from cached net returns")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    bx = fig.add_axes([0.72, 0.37, 0.22, 0.37])
    mdd = [comparison["ml_strategy"]["max_drawdown"], comparison["vol_bh"]["max_drawdown"]]
    bars = bx.bar(["H1", "Vol-targeted\nSPY"], np.abs(mdd), color=[TEAL, BLUE], width=0.5)
    bx.set_title("Maximum drawdown", fontsize=12, loc="left", pad=15)
    bx.set_ylabel("Peak-to-trough loss magnitude", fontsize=9)
    bx.set_ylim(0, 0.12)
    bx.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for bar, value in zip(bars, mdd):
        bx.text(bar.get_x() + bar.get_width() / 2, abs(value) + 0.005, f"{value:.1%}", ha="center", fontweight="bold")
    fig.text(0.08, 0.24, "+1.02", color=TEAL, fontsize=25, fontweight="bold")
    fig.text(0.08, 0.19, "Reported ΔSharpe vs risk-matched SPY¹", color=MUTED, fontsize=10)
    fig.text(0.45, 0.24, "CI spans zero", color=INK, fontsize=20, fontweight="bold")
    fig.text(0.45, 0.19, "Bootstrap 95% interval: −4.02 to +7.27¹", color=MUTED, fontsize=10)
    fig.text(0.78, 0.24, "75.5th", color=INK, fontsize=25, fontweight="bold")
    fig.text(0.78, 0.19, "Random-null percentile; >95 required", color=MUTED, fontsize=9)
    fig.text(
        0.06,
        0.075,
        "Decision: diagnostic evidence only; no deployment. 10 bps round-trip ML cost setting; "
        "benchmark convention documented in the case study.",
        fontsize=9,
        color=MUTED,
    )
    fig.text(
        0.06,
        0.035,
        "¹ Stored performance ratio uses CAGR/volatility; bootstrap uses mean-return Sharpe. "
        "The two estimators are documented separately.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "phase2-holdout-evidence.png")


def phase3():
    folder = ROOT / "data/results/v3/phase_e3"
    selection = json.loads((folder / "model_selection_decision_v3.json").read_text())
    labels = [
        "H1  Logistic Regression  |  Technical",
        "H2  Random Forest  |  Technical",
        "H3  LightGBM  |  Technical",
        "H4  Logistic Regression  |  Technical + macro + regime",
        "H5  Random Forest  |  Technical + macro + regime",
        "H6  LightGBM  |  Technical + macro + regime",
    ]
    values = [selection["selection_criteria_met"][f"H{i}"]["delta_sharpe"] for i in range(1, 7)]
    assert max(values) < 0 and selection["n_deployable"] == 0
    fig = plt.figure(figsize=(14, 6.5))
    title(
        fig,
        "PHASE 3  /  WALK-FORWARD VALIDATION",
        "All six ML cells fell below the benchmark",
        "45 expanding walk-forward folds  •  2004–2016 scored test windows  •  10 bps ML cost setting",
    )
    ax = fig.add_axes([0.40, 0.26, 0.49, 0.48])
    y = np.arange(6)
    ax.barh(y, values, height=0.58, color=[BLUE, TEAL, BLUE, BLUE, BLUE, BLUE])
    ax.set_yticks(y, labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(-1.18, 0.07)
    ax.axvline(0, color=INK, lw=1.3)
    ax.grid(axis="x", alpha=0.13)
    ax.set_axisbelow(True)
    ax.set_xlabel("Reported ΔSharpe relative to volatility-targeted buy-and-hold¹", labelpad=12)
    for yi, value in zip(y, values):
        ax.text(value - 0.025, yi, f"{value:.2f}", ha="right", va="center", fontsize=10, fontweight="bold")
    fig.text(
        0.06,
        0.12,
        "0 models promoted to an ML holdout evaluation. The final-phase holdout contains benchmark-only results.",
        color=TEAL,
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.055,
        "¹ Uses the frozen implementation's CAGR/volatility ratio. These are validation results; "
        "no ML performance is claimed on the V3 holdout.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "phase3-validation.png")


def collection():
    master = load_snapshots()["SPY_Master_Feature_Engineered.csv"]
    coverage = coverage_table(master)
    fig = plt.figure(figsize=(14, 5.8))
    title(
        fig,
        "JORGE'S DATA COLLECTION WORKSTREAM",
        "Coverage determines which questions the data can answer",
        "Supplied exploratory snapshot: 6,636 SPY dates, 2000-01-03 to 2026-05-21. "
        "This is not the final V3 training window.",
    )
    ax = fig.add_axes([0.15, 0.24, 0.71, 0.48])
    for i, column in enumerate(coverage.index):
        start = master[column].first_valid_index()
        end = master[column].last_valid_index()
        ax.barh(
            i,
            mdates.date2num(end) - mdates.date2num(start),
            left=mdates.date2num(start),
            height=0.55,
            color=TEAL if column in ["TLT", "OIL", "MOVE"] else BLUE,
        )
        ax.text(mdates.date2num(end) + 100, i, f"{coverage.loc[column, 'Coverage %']:.1f}%", va="center", fontsize=10)
    ax.set_yticks(range(len(coverage)), coverage.index)
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(mdates.date2num(pd.Timestamp("1999-01-01")), mdates.date2num(pd.Timestamp("2029-01-01")))
    ax.grid(axis="x", alpha=0.15)
    fig.text(
        0.06,
        0.11,
        "Examples: TLT starts Jul 2002; MOVE starts Nov 2002; SMA200 needs 199 warmup rows. "
        "No backward filling is applied here.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.06,
        0.055,
        "Bars show the first-to-last observation span; percentages report actual non-missing rows. "
        "OIL is the CL=F futures proxy in this snapshot.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "data-coverage.png")

    recent = master.loc["2025-01-01":]
    fig = plt.figure(figsize=(14, 6))
    title(
        fig,
        "FEATURE ENGINEERING  /  OBSERVED SNAPSHOT",
        "Turning a market hypothesis into inspectable features",
        "Trend structure and volatility bands explain the inputs; "
        "this chart makes no prediction or trade recommendation.",
    )
    ax = fig.add_axes([0.08, 0.22, 0.86, 0.52])
    ax.plot(recent.index, recent.Close, color=INK, lw=1.8, label="SPY close (supplied)")
    ax.plot(recent.index, recent.EMA9, color=TEAL, lw=1, label="EMA9")
    ax.plot(recent.index, recent.SMA200, color=ORANGE, lw=1.8, label="SMA200")
    ax.fill_between(
        recent.index, recent.BB_lower, recent.BB_upper, color=TEAL, alpha=0.10, label="Bollinger band envelope"
    )
    ax.set_ylabel("Price in supplied snapshot (USD)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    ax.grid(axis="y", alpha=0.15)
    fig.text(
        0.06,
        0.10,
        "The offline notebook audits 46 candidate input columns "
        "and keeps both forward-outcome columns outside the feature matrix.",
        fontsize=10,
        color=MUTED,
    )
    save(fig, "feature-engineering.png")


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    hero()
    roadmap()
    phase1()
    phase2()
    phase3()
    collection()
    print("Rendered 7 portfolio figures from committed evidence; research results unchanged.")
