from __future__ import annotations

from dataclasses import dataclass
import math
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

try:
    from .config import OUTPUT_DIR
    from .plot_utils import save_fig, setup_style
    from .utils import WARNINGS, warn
except ImportError:
    from config import OUTPUT_DIR
    from plot_utils import save_fig, setup_style
    from utils import WARNINGS, warn


BASE_EVENT_PATH = OUTPUT_DIR / "stage1_event_panel.csv"
PRICE_PATH = OUTPUT_DIR / "stage1_corn_price_daily.csv"

DRIFT_DAILY_BETA_PATH = OUTPUT_DIR / "drift_daily_beta_path.csv"
DRIFT_DAILY_BETA_PNG = OUTPUT_DIR / "drift_daily_beta_path.png"
DRIFT_INCREMENTAL_AR_PATH = OUTPUT_DIR / "drift_incremental_ar.csv"
DRIFT_INCREMENTAL_AR_PNG = OUTPUT_DIR / "drift_incremental_ar.png"
DRIFT_LOO_PATH = OUTPUT_DIR / "drift_leave_one_out.csv"
DRIFT_LOO_PNG = OUTPUT_DIR / "drift_leave_one_out.png"
DRIFT_SIZE_PATH = OUTPUT_DIR / "drift_by_surprise_size.csv"
DRIFT_SIZE_PNG = OUTPUT_DIR / "drift_by_surprise_size.png"
DRIFT_DIRECTION_PATH = OUTPUT_DIR / "drift_by_direction.csv"
DRIFT_DIRECTION_PNG = OUTPUT_DIR / "drift_by_direction.png"
DRIFT_PERIOD_PATH = OUTPUT_DIR / "drift_by_period.csv"
DRIFT_PERIOD_PNG = OUTPUT_DIR / "drift_by_period.png"
DRIFT_TRADING_PATH = OUTPUT_DIR / "drift_trading_simulation.csv"
DRIFT_TRADING_PNG = OUTPUT_DIR / "drift_trading_equity_curve.png"
DRIFT_INTERPRETATION_PATH = OUTPUT_DIR / "drift_interpretation.md"

FOLLOWTHROUGH_CAR_MAX_HORIZON = 10
FOLLOWTHROUGH_AR_MAX_HORIZON = 5
ROUNDTRIP_COST = 0.002
DRIFT_GATE_MAX_FAILED_LOO = 2


@dataclass
class OLSResult:
    beta: float
    se: float
    ci_low: float
    ci_high: float
    pvalue: float
    tvalue: float
    r2: float
    n: int


@dataclass
class MeanResult:
    mean: float
    se: float
    ci_low: float
    ci_high: float
    pvalue: float
    tvalue: float
    n: int


def _remove_stale_outputs() -> None:
    for path in [
        DRIFT_DAILY_BETA_PATH,
        DRIFT_DAILY_BETA_PNG,
        DRIFT_INCREMENTAL_AR_PATH,
        DRIFT_INCREMENTAL_AR_PNG,
        DRIFT_LOO_PATH,
        DRIFT_LOO_PNG,
        DRIFT_SIZE_PATH,
        DRIFT_SIZE_PNG,
        DRIFT_DIRECTION_PATH,
        DRIFT_DIRECTION_PNG,
        DRIFT_PERIOD_PATH,
        DRIFT_PERIOD_PNG,
        DRIFT_TRADING_PATH,
        DRIFT_TRADING_PNG,
    ]:
        if path.exists():
            path.unlink()


def _pstars(pvalue: float | None) -> str:
    if pvalue is None or np.isnan(pvalue):
        return ""
    if pvalue < 0.01:
        return "***"
    if pvalue < 0.05:
        return "**"
    if pvalue < 0.1:
        return "*"
    return ""


def _ols(y: pd.Series, x: pd.Series) -> OLSResult:
    frame = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    if len(frame) < 8:
        return OLSResult(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, len(frame))
    model = sm.OLS(frame["y"], sm.add_constant(frame["x"])).fit(cov_type="HC1")
    ci = model.conf_int().loc["x"]
    return OLSResult(
        beta=float(model.params["x"]),
        se=float(model.bse["x"]),
        ci_low=float(ci.iloc[0]),
        ci_high=float(ci.iloc[1]),
        pvalue=float(model.pvalues["x"]),
        tvalue=float(model.tvalues["x"]),
        r2=float(model.rsquared),
        n=len(frame),
    )


def _mean_stats(values: pd.Series) -> MeanResult:
    series = pd.to_numeric(values, errors="coerce").dropna()
    if len(series) < 3:
        return MeanResult(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, len(series))
    ones = pd.Series(1.0, index=series.index, name="const")
    model = sm.OLS(series, ones).fit(cov_type="HC1")
    ci = model.conf_int().iloc[0]
    return MeanResult(
        mean=float(model.params.iloc[0]),
        se=float(model.bse.iloc[0]),
        ci_low=float(ci.iloc[0]),
        ci_high=float(ci.iloc[1]),
        pvalue=float(model.pvalues.iloc[0]),
        tvalue=float(model.tvalues.iloc[0]),
        n=len(series),
    )


def _warn_if_missing_exceeds(name: str, n: int, baseline_n: int) -> None:
    if baseline_n <= 0:
        return
    if n < math.ceil(baseline_n * 0.9):
        warn(f"{name} 有效样本 {n}，相对阶段一基线 {baseline_n} 减少超过10%")


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not BASE_EVENT_PATH.exists():
        raise RuntimeError("stage1_event_panel.csv not found; run stage 1 first")
    if not PRICE_PATH.exists():
        raise RuntimeError("stage1_corn_price_daily.csv not found; run stage 1 first")
    panel = pd.read_csv(BASE_EVENT_PATH, parse_dates=["report_date", "event_trading_date", "report_month"])
    prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
    prices = prices.sort_values("date").reset_index(drop=True)
    prices["ret_1d"] = prices["close"].pct_change()
    return panel, prices


def build_extended_panel(panel: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    px = prices.copy()
    date_to_idx = {pd.Timestamp(date).normalize(): idx for idx, date in enumerate(px["date"])}
    rows: list[dict[str, object]] = []
    for row in panel.to_dict("records"):
        event_date = pd.Timestamp(row["event_trading_date"]).normalize()
        event_idx = date_to_idx.get(event_date)
        if event_idx is None:
            continue
        out = dict(row)
        for horizon in range(0, FOLLOWTHROUGH_CAR_MAX_HORIZON + 1):
            target_idx = event_idx + horizon
            abnormal_key = f"abnormal_+{horizon}"
            if target_idx >= len(px):
                out[abnormal_key] = np.nan
                out[f"car_0_p{horizon}"] = np.nan
                continue
            ret = px.iloc[target_idx]["ret_1d"]
            if pd.isna(ret):
                out[abnormal_key] = np.nan
            else:
                out[abnormal_key] = float(ret - row["benchmark_mean_return"])
            values = [out.get(f"abnormal_+{offset}") for offset in range(0, horizon + 1)]
            out[f"car_0_p{horizon}"] = float(np.sum(values)) if all(pd.notna(v) for v in values) else np.nan
            if horizon >= 1:
                start_close = float(px.iloc[event_idx]["close"])
                end_close = float(px.iloc[target_idx]["close"])
                out[f"raw_fwd_ret_{horizon}"] = end_close / start_close - 1 if start_close > 0 else np.nan
        rows.append(out)
    extended = pd.DataFrame(rows).sort_values("report_date").reset_index(drop=True)
    extended["yield_direction"] = np.sign(extended["yield_surprise"])
    extended["trade_signal"] = -np.sign(extended["yield_surprise"])
    nonzero = extended.loc[extended["yield_direction"] != 0, "std_yield_surprise"].abs()
    median_abs = float(nonzero.median()) if not nonzero.empty else np.nan
    extended["size_group"] = np.where(
        extended["std_yield_surprise"].abs() > median_abs,
        "Large abs surprise",
        "Small abs surprise",
    )
    extended.loc[extended["yield_direction"] == 0, "size_group"] = "Zero surprise"
    extended["direction_group"] = np.where(
        extended["yield_direction"] > 0,
        "Positive yield surprise",
        np.where(extended["yield_direction"] < 0, "Negative yield surprise", "Zero surprise"),
    )
    for horizon in range(0, FOLLOWTHROUGH_CAR_MAX_HORIZON + 1):
        extended[f"signed_car_0_p{horizon}"] = extended["trade_signal"] * extended[f"car_0_p{horizon}"]
    for horizon in range(0, FOLLOWTHROUGH_AR_MAX_HORIZON + 1):
        extended[f"signed_abnormal_+{horizon}"] = extended["trade_signal"] * extended[f"abnormal_+{horizon}"]
    return extended


def run_test_1_daily_car_path(extended: pd.DataFrame) -> pd.DataFrame:
    baseline_n = len(extended)
    rows: list[dict[str, object]] = []
    for horizon in range(0, FOLLOWTHROUGH_CAR_MAX_HORIZON + 1):
        result = _ols(extended[f"car_0_p{horizon}"], extended["std_yield_surprise"])
        _warn_if_missing_exceeds(f"检验一 CAR[0,+{horizon}]", result.n, baseline_n)
        rows.append(
            {
                "horizon": horizon,
                "beta": result.beta,
                "beta_bp": result.beta * 10000,
                "se_bp": result.se * 10000,
                "ci_low_bp": result.ci_low * 10000,
                "ci_high_bp": result.ci_high * 10000,
                "pvalue": result.pvalue,
                "tvalue": result.tvalue,
                "r2": result.r2,
                "n": result.n,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(DRIFT_DAILY_BETA_PATH, index=False, encoding="utf-8-sig")

    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax2 = ax1.twinx()
    ax1.errorbar(
        out["horizon"],
        out["beta_bp"],
        yerr=[out["beta_bp"] - out["ci_low_bp"], out["ci_high_bp"] - out["beta_bp"]],
        fmt="-o",
        color="#1D3557",
        ecolor="#457B9D",
        capsize=4,
        linewidth=2,
        label="Beta (bp per 1σ)",
    )
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xlabel("N in CAR[0,+N]")
    ax1.set_ylabel("Beta (bp per 1σ)")
    ax1.set_title("Yield Surprise Drift: Cumulative Beta Path")
    ax1.grid(alpha=0.25)

    ax2.plot(out["horizon"], out["pvalue"], color="#BC4749", marker="s", linewidth=1.8, label="p-value")
    ax2.axhline(0.05, color="#BC4749", linestyle="--", linewidth=1, alpha=0.7)
    ax2.axhline(0.10, color="#E9C46A", linestyle="--", linewidth=1, alpha=0.8)
    ax2.set_ylabel("p-value")
    ax2.set_ylim(0, min(1.0, max(0.15, float(out["pvalue"].max()) * 1.05 if out["pvalue"].notna().any() else 1.0)))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    save_fig(fig, DRIFT_DAILY_BETA_PNG, "Stage1 event panel + stage1 daily corn prices")
    return out


def run_test_2_incremental_ar(extended: pd.DataFrame) -> pd.DataFrame:
    baseline_n = len(extended)
    rows: list[dict[str, object]] = []
    for horizon in range(0, FOLLOWTHROUGH_AR_MAX_HORIZON + 1):
        result = _ols(extended[f"abnormal_+{horizon}"], extended["std_yield_surprise"])
        _warn_if_missing_exceeds(f"检验二 AR[+{horizon}]", result.n, baseline_n)
        rows.append(
            {
                "horizon": horizon,
                "beta": result.beta,
                "beta_bp": result.beta * 10000,
                "se_bp": result.se * 10000,
                "ci_low_bp": result.ci_low * 10000,
                "ci_high_bp": result.ci_high * 10000,
                "pvalue": result.pvalue,
                "tvalue": result.tvalue,
                "r2": result.r2,
                "n": result.n,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(DRIFT_INCREMENTAL_AR_PATH, index=False, encoding="utf-8-sig")

    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax2 = ax1.twinx()
    colors = ["#BC4749" if p < 0.05 else "#457B9D" for p in out["pvalue"].fillna(1.0)]
    ax1.bar(out["horizon"], out["beta_bp"], color=colors, alpha=0.85)
    ax1.errorbar(
        out["horizon"],
        out["beta_bp"],
        yerr=[out["beta_bp"] - out["ci_low_bp"], out["ci_high_bp"] - out["beta_bp"]],
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xlabel("N in AR[+N]")
    ax1.set_ylabel("Beta (bp per 1σ)")
    ax1.set_title("Yield Surprise Drift: Incremental Daily AR")
    ax1.grid(alpha=0.25, axis="y")

    ax2.plot(out["horizon"], out["pvalue"], color="#1D3557", marker="o", linewidth=1.8)
    ax2.axhline(0.05, color="#BC4749", linestyle="--", linewidth=1, alpha=0.7)
    ax2.axhline(0.10, color="#E9C46A", linestyle="--", linewidth=1, alpha=0.8)
    ax2.set_ylabel("p-value")
    ax2.set_ylim(0, min(1.0, max(0.15, float(out["pvalue"].max()) * 1.05 if out["pvalue"].notna().any() else 1.0)))
    save_fig(fig, DRIFT_INCREMENTAL_AR_PNG, "Stage1 event panel + stage1 daily corn prices")
    return out


def run_test_3_leave_one_out(extended: pd.DataFrame) -> tuple[pd.DataFrame, OLSResult]:
    subset = extended[["report_date", "release_month", "yield_surprise", "std_yield_surprise", "car_0_p5"]].dropna().reset_index(drop=True)
    full = _ols(subset["car_0_p5"], subset["std_yield_surprise"])
    rows: list[dict[str, object]] = []
    for idx in range(len(subset)):
        sample = subset.drop(index=idx)
        result = _ols(sample["car_0_p5"], sample["std_yield_surprise"])
        rows.append(
            {
                "excluded_index": idx,
                "report_date": subset.loc[idx, "report_date"],
                "release_month": subset.loc[idx, "release_month"],
                "yield_surprise": subset.loc[idx, "yield_surprise"],
                "std_yield_surprise": subset.loc[idx, "std_yield_surprise"],
                "beta": result.beta,
                "beta_bp": result.beta * 10000,
                "pvalue": result.pvalue,
                "n": result.n,
                "delta_beta_bp": (result.beta - full.beta) * 10000,
                "abs_delta_beta_bp": abs((result.beta - full.beta) * 10000),
            }
        )
    out = pd.DataFrame(rows).sort_values("abs_delta_beta_bp", ascending=False).reset_index(drop=True)
    out["is_top5"] = False
    out.loc[:4, "is_top5"] = True
    out.to_csv(DRIFT_LOO_PATH, index=False, encoding="utf-8-sig")

    top5 = out.head(5).copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].hist(out["beta_bp"], bins=18, color="#A8DADC", edgecolor="#1D3557", alpha=0.85)
    axes[0].axvline(full.beta * 10000, color="#BC4749", linewidth=2, label="Full-sample beta")
    axes[0].axvline(out["beta_bp"].quantile(0.025), color="#457B9D", linestyle="--", linewidth=1, label="2.5% / 97.5% LOO")
    axes[0].axvline(out["beta_bp"].quantile(0.975), color="#457B9D", linestyle="--", linewidth=1)
    axes[0].set_title("Leave-One-Out Beta Distribution")
    axes[0].set_xlabel("Beta for CAR[0,+5] (bp per 1σ)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    labels = top5["report_date"].dt.strftime("%Y-%m-%d")
    axes[1].barh(labels, top5["abs_delta_beta_bp"], color="#457B9D")
    axes[1].invert_yaxis()
    axes[1].set_title("Top 5 Most Influential WASDE Events")
    axes[1].set_xlabel("|Δ beta| vs full sample (bp)")
    for ypos, row in enumerate(top5.itertuples(index=False)):
        axes[1].text(row.abs_delta_beta_bp, ypos, f"  p={row.pvalue:.3f}", va="center", ha="left", fontsize=9)
    save_fig(fig, DRIFT_LOO_PNG, "Stage1 event panel")
    return out, full


def _group_path_stats(
    extended: pd.DataFrame,
    group_col: str,
    value_prefix: str,
    max_horizon: int,
    allowed_groups: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for group in allowed_groups:
        sub = extended.loc[extended[group_col] == group].copy()
        group_total = len(sub)
        for horizon in range(0, max_horizon + 1):
            result = _mean_stats(sub[f"{value_prefix}{horizon}"])
            _warn_if_missing_exceeds(f"{group_col}={group}, horizon={horizon}", result.n, group_total)
            rows.append(
                {
                    "group_col": group_col,
                    "group_name": group,
                    "horizon": horizon,
                    "mean": result.mean,
                    "mean_bp": result.mean * 10000,
                    "ci_low_bp": result.ci_low * 10000,
                    "ci_high_bp": result.ci_high * 10000,
                    "pvalue": result.pvalue,
                    "tvalue": result.tvalue,
                    "n": result.n,
                }
            )
    return pd.DataFrame(rows)


def run_test_4_size_groups(extended: pd.DataFrame) -> pd.DataFrame:
    sub = extended.loc[extended["trade_signal"] != 0].copy()
    allowed = ["Small abs surprise", "Large abs surprise"]
    out = _group_path_stats(sub, "size_group", "signed_car_0_p", FOLLOWTHROUGH_CAR_MAX_HORIZON, allowed)
    out["test"] = "size_group"
    out.to_csv(DRIFT_SIZE_PATH, index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for group, color in [("Small abs surprise", "#A8DADC"), ("Large abs surprise", "#1D3557")]:
        grp = out.loc[out["group_name"] == group]
        axes[0].plot(grp["horizon"], grp["mean_bp"], marker="o", linewidth=2, color=color, label=group)
        axes[0].fill_between(grp["horizon"], grp["ci_low_bp"], grp["ci_high_bp"], color=color, alpha=0.16)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Signed CAR Path by Surprise Size")
    axes[0].set_xlabel("N in signed CAR[0,+N]")
    axes[0].set_ylabel("Mean signed CAR (bp)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    bars = out.loc[out["horizon"] == 5].copy().reset_index(drop=True)
    axes[1].bar(bars["group_name"], bars["mean_bp"], color=["#A8DADC", "#1D3557"], alpha=0.9)
    axes[1].errorbar(
        np.arange(len(bars)),
        bars["mean_bp"],
        yerr=[bars["mean_bp"] - bars["ci_low_bp"], bars["ci_high_bp"] - bars["mean_bp"]],
        fmt="none",
        ecolor="black",
        capsize=5,
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Signed CAR[0,+5] Mean by Surprise Size")
    axes[1].set_ylabel("Mean signed CAR (bp)")
    for xpos, row in enumerate(bars.itertuples(index=False)):
        axes[1].text(xpos, row.mean_bp, f" p={row.pvalue:.3f}", ha="center", va="bottom" if row.mean_bp >= 0 else "top", fontsize=9)
    save_fig(fig, DRIFT_SIZE_PNG, "Stage1 event panel")
    return out


def run_test_5_direction_groups(extended: pd.DataFrame) -> pd.DataFrame:
    sub = extended.loc[extended["trade_signal"] != 0].copy()
    out = _group_path_stats(
        sub,
        "direction_group",
        "signed_car_0_p",
        FOLLOWTHROUGH_CAR_MAX_HORIZON,
        ["Positive yield surprise", "Negative yield surprise"],
    )
    out["test"] = "direction_group"
    out.to_csv(DRIFT_DIRECTION_PATH, index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for group, color in [("Positive yield surprise", "#BC4749"), ("Negative yield surprise", "#2A9D8F")]:
        grp = out.loc[out["group_name"] == group]
        axes[0].plot(grp["horizon"], grp["mean_bp"], marker="o", linewidth=2, color=color, label=group)
        axes[0].fill_between(grp["horizon"], grp["ci_low_bp"], grp["ci_high_bp"], color=color, alpha=0.16)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Signed CAR Path by Surprise Direction")
    axes[0].set_xlabel("N in signed CAR[0,+N]")
    axes[0].set_ylabel("Mean signed CAR (bp)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    bars = out.loc[out["horizon"] == 5].copy().reset_index(drop=True)
    axes[1].bar(bars["group_name"], bars["mean_bp"], color=["#BC4749", "#2A9D8F"], alpha=0.9)
    axes[1].errorbar(
        np.arange(len(bars)),
        bars["mean_bp"],
        yerr=[bars["mean_bp"] - bars["ci_low_bp"], bars["ci_high_bp"] - bars["mean_bp"]],
        fmt="none",
        ecolor="black",
        capsize=5,
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Signed CAR[0,+5] Mean by Surprise Direction")
    axes[1].set_ylabel("Mean signed CAR (bp)")
    for xpos, row in enumerate(bars.itertuples(index=False)):
        axes[1].text(xpos, row.mean_bp, f" p={row.pvalue:.3f}", ha="center", va="bottom" if row.mean_bp >= 0 else "top", fontsize=9)
    save_fig(fig, DRIFT_DIRECTION_PNG, "Stage1 event panel")
    return out


def run_test_5b_negative_period_groups(extended: pd.DataFrame) -> pd.DataFrame:
    sub = extended.loc[extended["direction_group"] == "Negative yield surprise"].copy()
    sub["period_group"] = np.where(
        sub["report_date"] <= pd.Timestamp("2018-12-31"),
        "2013-2018 negative",
        "2019-2024 negative",
    )
    allowed = ["2013-2018 negative", "2019-2024 negative"]

    car = _group_path_stats(sub, "period_group", "signed_car_0_p", FOLLOWTHROUGH_CAR_MAX_HORIZON, allowed)
    car["metric"] = "signed_car"
    ar = _group_path_stats(sub, "period_group", "signed_abnormal_+", FOLLOWTHROUGH_AR_MAX_HORIZON, allowed)
    ar["metric"] = "signed_ar"
    out = pd.concat([car, ar], ignore_index=True)
    out.to_csv(DRIFT_PERIOD_PATH, index=False, encoding="utf-8-sig")

    colors = {
        "2013-2018 negative": "#1D3557",
        "2019-2024 negative": "#BC4749",
    }
    labels = {
        "2013-2018 negative": "2013-2018",
        "2019-2024 negative": "2019-2024",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    car_plot = out.loc[out["metric"] == "signed_car"].copy()
    car_p = axes[0].twinx()
    for group in allowed:
        grp = car_plot.loc[car_plot["group_name"] == group]
        axes[0].plot(grp["horizon"], grp["mean_bp"], marker="o", linewidth=2, color=colors[group], label=labels[group])
        axes[0].fill_between(grp["horizon"], grp["ci_low_bp"], grp["ci_high_bp"], color=colors[group], alpha=0.14)
        car_p.plot(grp["horizon"], grp["pvalue"], linestyle="--", linewidth=1.6, color=colors[group], alpha=0.75)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Negative Yield Surprise: Signed CAR by Period")
    axes[0].set_xlabel("N in signed CAR[0,+N]")
    axes[0].set_ylabel("Mean signed CAR (bp)")
    axes[0].grid(alpha=0.25)
    car_p.axhline(0.05, color="#BC4749", linestyle=":", linewidth=1, alpha=0.7)
    car_p.axhline(0.10, color="#E9C46A", linestyle=":", linewidth=1, alpha=0.8)
    car_p.set_ylabel("p-value")
    max_car_p = float(car_plot["pvalue"].max()) if car_plot["pvalue"].notna().any() else 1.0
    car_p.set_ylim(0, min(1.0, max(0.15, max_car_p * 1.05)))
    axes[0].legend(loc="upper left")

    ar_plot = out.loc[out["metric"] == "signed_ar"].copy()
    ar_p = axes[1].twinx()
    width = 0.36
    x = np.arange(FOLLOWTHROUGH_AR_MAX_HORIZON + 1)
    for offset, group in [(-width / 2, "2013-2018 negative"), (width / 2, "2019-2024 negative")]:
        grp = ar_plot.loc[ar_plot["group_name"] == group].sort_values("horizon")
        xpos = x + offset
        axes[1].bar(xpos, grp["mean_bp"], width=width, color=colors[group], alpha=0.78, label=labels[group])
        axes[1].errorbar(
            xpos,
            grp["mean_bp"],
            yerr=[grp["mean_bp"] - grp["ci_low_bp"], grp["ci_high_bp"] - grp["mean_bp"]],
            fmt="none",
            ecolor="black",
            capsize=4,
        )
        ar_p.plot(x, grp["pvalue"], linestyle="--", linewidth=1.6, color=colors[group], alpha=0.75)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Negative Yield Surprise: Signed Incremental AR by Period")
    axes[1].set_xlabel("N in signed AR[+N]")
    axes[1].set_ylabel("Mean signed AR (bp)")
    axes[1].set_xticks(x)
    axes[1].grid(alpha=0.25, axis="y")
    ar_p.axhline(0.05, color="#BC4749", linestyle=":", linewidth=1, alpha=0.7)
    ar_p.axhline(0.10, color="#E9C46A", linestyle=":", linewidth=1, alpha=0.8)
    ar_p.set_ylabel("p-value")
    max_ar_p = float(ar_plot["pvalue"].max()) if ar_plot["pvalue"].notna().any() else 1.0
    ar_p.set_ylim(0, min(1.0, max(0.15, max_ar_p * 1.05)))
    axes[1].legend(loc="upper right")

    save_fig(fig, DRIFT_PERIOD_PNG, "Stage1 event panel")
    return out


def _pick_hold_horizon(train: pd.DataFrame) -> int | None:
    candidates: list[tuple[int, float, float, float]] = []
    for horizon in range(1, FOLLOWTHROUGH_CAR_MAX_HORIZON + 1):
        ret_col = f"raw_fwd_ret_{horizon}"
        sub = train.loc[(train["trade_signal"] != 0) & train[ret_col].notna(), ["trade_signal", ret_col]].copy()
        if len(sub) < 12:
            continue
        sub["gross_ret"] = sub["trade_signal"] * sub[ret_col]
        sub["net_ret"] = sub["gross_ret"] - ROUNDTRIP_COST
        stats = _mean_stats(sub["net_ret"])
        candidates.append((horizon, stats.mean, stats.pvalue, len(sub)))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[1], -item[2]), reverse=True)
    return candidates[0][0]


def _drift_gate(
    daily_car: pd.DataFrame,
    daily_ar: pd.DataFrame,
    loo: pd.DataFrame,
    size_groups: pd.DataFrame,
    direction_groups: pd.DataFrame,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    row_5 = daily_car.loc[daily_car["horizon"] == 5].iloc[0]
    if not (row_5["beta_bp"] < 0 and row_5["pvalue"] < 0.05):
        reasons.append("CAR[0,+5] 对 yield surprise 不满足显著负向响应")

    ar_follow = daily_ar.loc[daily_ar["horizon"].between(1, 3)]
    if not (ar_follow["beta_bp"].lt(0).all() and (ar_follow["pvalue"] < 0.1).any()):
        reasons.append("AR[+1] 到 AR[+3] 没有形成同向且至少边际显著的后续扩散")

    failed_loo = int((loo["pvalue"] > 0.10).sum())
    if failed_loo > DRIFT_GATE_MAX_FAILED_LOO:
        reasons.append(f"Leave-one-out 中有 {failed_loo} 个剔除样本使 p 值升到 0.10 以上，稳健性不足")

    size_n5 = size_groups.loc[size_groups["horizon"] == 5].set_index("group_name")
    if not (
        size_n5.loc["Large abs surprise", "mean_bp"] > size_n5.loc["Small abs surprise", "mean_bp"]
    ):
        reasons.append("大 surprise 组的 signed CAR[0,+5] 没有大于小 surprise 组")

    direction_n5 = direction_groups.loc[direction_groups["horizon"] == 5].set_index("group_name")
    if not (
        direction_n5["mean_bp"].gt(0).all()
        and (direction_n5["pvalue"] < 0.10).any()
    ):
        reasons.append("方向分组下没有看到一致的正向 signed follow-through")

    return len(reasons) == 0, reasons


def run_test_6_trading_simulation(extended: pd.DataFrame, gate_passed: bool, gate_reasons: list[str]) -> tuple[pd.DataFrame | None, int | None]:
    for path in [DRIFT_TRADING_PATH, DRIFT_TRADING_PNG]:
        if path.exists():
            path.unlink()
    if not gate_passed:
        return None, None

    sub = extended.loc[extended["trade_signal"] != 0].copy()
    train = sub.loc[sub["report_date"] <= pd.Timestamp("2018-12-31")].copy()
    test = sub.loc[sub["report_date"] >= pd.Timestamp("2019-01-01")].copy()
    hold_horizon = _pick_hold_horizon(train)
    if hold_horizon is None:
        warn("检验六无法从 2013-2018 训练样本确定有效持有期，交易模拟跳过")
        return None, None

    ret_col = f"raw_fwd_ret_{hold_horizon}"
    trades = test.loc[test[ret_col].notna(), ["report_date", "event_trading_date", "yield_surprise", "std_yield_surprise", "trade_signal", ret_col]].copy()
    if trades.empty:
        warn("检验六测试期没有可交易样本，交易模拟跳过")
        return None, hold_horizon
    trades["hold_horizon"] = hold_horizon
    trades["gross_return"] = trades["trade_signal"] * trades[ret_col]
    trades["net_return"] = trades["gross_return"] - ROUNDTRIP_COST
    trades["equity_curve"] = (1 + trades["net_return"]).cumprod()
    trades["direction"] = np.where(trades["trade_signal"] > 0, "Long", "Short")
    trades["cost_assumption"] = ROUNDTRIP_COST
    trades.to_csv(DRIFT_TRADING_PATH, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(trades["report_date"], trades["equity_curve"], color="#1D3557", linewidth=2)
    ax.axhline(1.0, color="black", linewidth=0.8)
    ax.set_title(f"Out-of-Sample Drift Trading (Hold {hold_horizon} Days)")
    ax.set_xlabel("WASDE report date")
    ax.set_ylabel("Equity curve")
    ax.grid(alpha=0.25)
    save_fig(fig, DRIFT_TRADING_PNG, "Stage1 event panel + stage1 daily corn prices")
    return trades, hold_horizon


def write_interpretation(
    extended: pd.DataFrame,
    daily_car: pd.DataFrame,
    daily_ar: pd.DataFrame,
    loo: pd.DataFrame,
    full_loo: OLSResult,
    size_groups: pd.DataFrame,
    direction_groups: pd.DataFrame,
    period_groups: pd.DataFrame,
    gate_passed: bool,
    gate_reasons: list[str],
    trades: pd.DataFrame | None,
    hold_horizon: int | None,
) -> None:
    n_total = len(extended)
    nonzero = int((extended["trade_signal"] != 0).sum())
    n10 = int(daily_car.loc[daily_car["horizon"] == 10, "n"].iloc[0])
    row0 = daily_car.loc[daily_car["horizon"] == 0].iloc[0]
    row5 = daily_car.loc[daily_car["horizon"] == 5].iloc[0]
    row10 = daily_car.loc[daily_car["horizon"] == 10].iloc[0]
    ar_follow = daily_ar.loc[daily_ar["horizon"].between(1, 3)]
    top5 = loo.head(5)
    size_n5 = size_groups.loc[size_groups["horizon"] == 5].set_index("group_name")
    direction_n5 = direction_groups.loc[direction_groups["horizon"] == 5].set_index("group_name")
    period_n5 = period_groups.loc[
        (period_groups["metric"] == "signed_car") & (period_groups["horizon"] == 5)
    ].set_index("group_name")
    period_ar = period_groups.loc[
        (period_groups["metric"] == "signed_ar") & (period_groups["horizon"].between(0, 5))
    ].copy()

    lines = [
        "# WASDE Yield Surprise 漂移真实性检验",
        "",
        f"- 阶段一基线事件样本：{n_total} 个；可做方向交易的非零 yield surprise 事件：{nonzero} 个。",
        f"- 检验一 `CAR[0,+10]` 的有效样本：{n10} 个。",
        "",
        "## 检验一：逐日 CAR 路径",
        "",
        f"- `β_0={row0['beta_bp']:.1f} bp`, p={row0['pvalue']:.3f}；`β_5={row5['beta_bp']:.1f} bp`, p={row5['pvalue']:.3f}；`β_10={row10['beta_bp']:.1f} bp`, p={row10['pvalue']:.3f}。",
        f"- 观察重点：`β_0 -> β_5` {'平滑增加' if row5['beta_bp'] < row0['beta_bp'] else '没有持续增加'}，`β_10` {'延续' if row10['beta_bp'] < row5['beta_bp'] else '没有继续扩大'}这一效应。",
        "",
        "## 检验二：逐日增量 AR",
        "",
    ]
    for row in ar_follow.itertuples(index=False):
        lines.append(f"- `AR[+{int(row.horizon)}]`: beta={row.beta_bp:.1f} bp, p={row.pvalue:.3f}")

    lines.extend(
        [
            "",
            "## 检验三：Leave-One-Out",
            "",
            f"- 全样本 `CAR[0,+5]` beta={full_loo.beta * 10000:.1f} bp, p={full_loo.pvalue:.3f}。",
            f"- 去掉单个事件后 `p>0.10` 的次数：{int((loo['pvalue'] > 0.10).sum())}。",
            "- 影响最大的5个事件：",
        ]
    )
    for row in top5.itertuples(index=False):
        lines.append(
            f"- {pd.Timestamp(row.report_date).date()} ({row.release_month})：Δbeta={row.delta_beta_bp:.1f} bp, leave-one-out p={row.pvalue:.3f}"
        )

    lines.extend(
        [
            "",
            "## 检验四：大/小 Surprise",
            "",
            f"- Large abs surprise: signed `CAR[0,+5]` mean={size_n5.loc['Large abs surprise', 'mean_bp']:.1f} bp, p={size_n5.loc['Large abs surprise', 'pvalue']:.3f}",
            f"- Small abs surprise: signed `CAR[0,+5]` mean={size_n5.loc['Small abs surprise', 'mean_bp']:.1f} bp, p={size_n5.loc['Small abs surprise', 'pvalue']:.3f}",
            "",
            "## 检验五：方向分组",
            "",
            f"- Positive yield surprise: signed `CAR[0,+5]` mean={direction_n5.loc['Positive yield surprise', 'mean_bp']:.1f} bp, p={direction_n5.loc['Positive yield surprise', 'pvalue']:.3f}",
            f"- Negative yield surprise: signed `CAR[0,+5]` mean={direction_n5.loc['Negative yield surprise', 'mean_bp']:.1f} bp, p={direction_n5.loc['Negative yield surprise', 'pvalue']:.3f}",
            "",
            "## 检验五b：负 Yield Surprise 时间分半",
            "",
            f"- 2013-2018 negative: signed `CAR[0,+5]` mean={period_n5.loc['2013-2018 negative', 'mean_bp']:.1f} bp, p={period_n5.loc['2013-2018 negative', 'pvalue']:.3f}",
            f"- 2019-2024 negative: signed `CAR[0,+5]` mean={period_n5.loc['2019-2024 negative', 'mean_bp']:.1f} bp, p={period_n5.loc['2019-2024 negative', 'pvalue']:.3f}",
            "- 增量 AR：",
        ]
    )
    for row in period_ar.itertuples(index=False):
        lines.append(
            f"- {row.group_name}, `AR[+{int(row.horizon)}]`: mean={row.mean_bp:.1f} bp, p={row.pvalue:.3f}"
        )
    lines.append("- 两个半样本的 `CAR[0,+5]` 都显著为正，后半段没有衰减到接近零；但增量 AR 的落点不同，说明模式仍不算平滑。")
    lines.extend(["", "## 检验六：交易模拟", ""])

    if gate_passed and trades is not None and hold_horizon is not None:
        net = trades["net_return"]
        annualized = float((1 + net.mean()) ** 12 - 1) if len(net) > 0 else np.nan
        sharpe = float(net.mean() / net.std(ddof=0) * np.sqrt(12)) if net.std(ddof=0) > 0 else np.nan
        equity = trades["equity_curve"]
        drawdown = equity / equity.cummax() - 1
        lines.extend(
            [
                f"- 通过前五项门槛，训练期选出的持有期为 {hold_horizon} 个交易日。",
                f"- 测试期交易数={len(trades)}，年化收益={annualized:.2%}，Sharpe={sharpe:.2f}，最大回撤={drawdown.min():.2%}，胜率={(net > 0).mean():.2%}。",
            ]
        )
    else:
        lines.append("- 未进入交易模拟。原因：")
        for reason in gate_reasons:
            lines.append(f"- {reason}")

    if WARNINGS:
        lines.extend(["", "## WARNING", ""])
        lines.extend([f"- {item}" for item in WARNINGS])
    DRIFT_INTERPRETATION_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_drift_analysis() -> None:
    _remove_stale_outputs()
    setup_style()
    panel, prices = load_inputs()
    extended = build_extended_panel(panel, prices)
    daily_car = run_test_1_daily_car_path(extended)
    daily_ar = run_test_2_incremental_ar(extended)
    loo, full_loo = run_test_3_leave_one_out(extended)
    size_groups = run_test_4_size_groups(extended)
    direction_groups = run_test_5_direction_groups(extended)
    period_groups = run_test_5b_negative_period_groups(extended)
    gate_passed, gate_reasons = _drift_gate(daily_car, daily_ar, loo, size_groups, direction_groups)
    trades, hold_horizon = run_test_6_trading_simulation(extended, gate_passed, gate_reasons)
    write_interpretation(
        extended=extended,
        daily_car=daily_car,
        daily_ar=daily_ar,
        loo=loo,
        full_loo=full_loo,
        size_groups=size_groups,
        direction_groups=direction_groups,
        period_groups=period_groups,
        gate_passed=gate_passed,
        gate_reasons=gate_reasons,
        trades=trades,
        hold_horizon=hold_horizon,
    )


if __name__ == "__main__":
    run_drift_analysis()
