from __future__ import annotations

from dataclasses import dataclass
from html import unescape
import json
import os
import re
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

try:
    from .config import (
        EVENT_ESTIMATION_END,
        EVENT_ESTIMATION_START,
        EVENT_WINDOWS,
        GROWING_SEASON_MONTHS,
        HTML_CACHE_DIR,
        OUTPUT_DIR,
        SAMPLE_END_MONTH,
        SAMPLE_START_MONTH,
        WASDE_CACHE_DIR,
        WASDE_RELEASE_PAGE,
        WASDE_ROOT,
    )
    from .plot_utils import save_fig, setup_style
    from .utils import WARNINGS, make_session, save_warnings, warn
except ImportError:
    from config import (
        EVENT_ESTIMATION_END,
        EVENT_ESTIMATION_START,
        EVENT_WINDOWS,
        GROWING_SEASON_MONTHS,
        HTML_CACHE_DIR,
        OUTPUT_DIR,
        SAMPLE_END_MONTH,
        SAMPLE_START_MONTH,
        WASDE_CACHE_DIR,
        WASDE_RELEASE_PAGE,
        WASDE_ROOT,
    )
    from plot_utils import save_fig, setup_style
    from utils import WARNINGS, make_session, save_warnings, warn


RELEASE_CATALOG_PATH = OUTPUT_DIR / "stage1_wasde_release_catalog.csv"
WASDE_MONTHLY_PATH = OUTPUT_DIR / "stage1_wasde_monthly.csv"
PRICE_DAILY_PATH = OUTPUT_DIR / "stage1_corn_price_daily.csv"
EVENT_PANEL_PATH = OUTPUT_DIR / "stage1_event_panel.csv"
REGRESSION_PATH = OUTPUT_DIR / "stage1_regression_summary.csv"
GROUP_PATH = OUTPUT_DIR / "stage1_grouped_summary.csv"
INTERPRETATION_PATH = OUTPUT_DIR / "stage1_interpretation.md"
WARNINGS_PATH = OUTPUT_DIR / "stage1_warnings.log"


@dataclass
class RegressionResult:
    beta: float
    pvalue: float
    tvalue: float
    r2: float
    n: int


@dataclass
class Stage1Result:
    release_catalog: pd.DataFrame
    wasde_monthly: pd.DataFrame
    price_daily: pd.DataFrame
    event_panel: pd.DataFrame


def pstars(pvalue: float | None) -> str:
    if pvalue is None or np.isnan(pvalue):
        return ""
    if pvalue < 0.01:
        return "***"
    if pvalue < 0.05:
        return "**"
    if pvalue < 0.1:
        return "*"
    return ""


def month_sequence(start_month: str, end_month: str) -> list[str]:
    periods = pd.period_range(start=start_month, end=end_month, freq="M")
    return [period.strftime("%Y-%m") for period in periods]


def _xls_cache(month: str, url: str):
    suffix = ".xls"
    lower = url.lower()
    if lower.endswith(".xlsx"):
        suffix = ".xlsx"
    return WASDE_CACHE_DIR / f"{month}{suffix}"


def _clean_number(value: object) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    text = text.replace(",", "").replace("*", "").replace("(", "-").replace(")", "")
    text = re.sub(r"\s+", "", text)
    if re.fullmatch(r"[-+]?\d*\.?\d+", text):
        return float(text)
    return None


def _row_label(row: pd.Series) -> str:
    for value in row.iloc[:4].tolist():
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        text = " ".join(str(value).split()).strip()
        if text:
            return text
    return ""


def _row_numeric_tail(row: pd.Series) -> list[float]:
    label_found = False
    values: list[float] = []
    for cell in row.tolist():
        if not label_found:
            if cell is None or (isinstance(cell, float) and np.isnan(cell)):
                continue
            label_found = True
            continue
        num = _clean_number(cell)
        if num is not None:
            values.append(num)
    return values


def _extract_release_from_html(html_text: str, month: str) -> dict[str, object] | None:
    pattern = re.compile(
        r'<time datetime="(?P<dt>[^"]+)".*?</time>.*?href="(?P<href>[^"]+\.xls)"',
        re.S,
    )
    matches = []
    for match in pattern.finditer(html_text):
        report_date = pd.Timestamp(match.group("dt")).tz_localize(None).normalize()
        href = unescape(match.group("href")).replace("\\/", "/")
        if report_date.strftime("%Y-%m") != month:
            continue
        matches.append({"report_date": report_date, "xls_url": f"{WASDE_ROOT}{href}"})
    return matches[0] if matches else None


def fetch_release_record(
    month: str,
    session=None,
    warn_missing: bool = True,
    warn_on_error: bool = True,
) -> dict[str, object] | None:
    owns_session = session is None
    if session is None:
        session = make_session()

    cache_path = HTML_CACHE_DIR / f"{month}.html"
    html_text: str | None = None
    if cache_path.exists():
        html_text = cache_path.read_text(encoding="utf-8", errors="ignore")
    else:
        try:
            response = session.get(WASDE_RELEASE_PAGE, params={"date": month}, timeout=30)
            response.raise_for_status()
            html_text = response.text
            cache_path.write_text(html_text, encoding="utf-8")
            time.sleep(0.15)
        except Exception as exc:
            if warn_on_error:
                warn(f"WASDE release page 拉取失败 ({month}: {exc})")
            if owns_session:
                session.close()
            return None

    record = _extract_release_from_html(html_text, month) if html_text is not None else None
    if record is None and warn_missing:
        warn(f"{month} 未在 Cornell/ESMIS 过滤页面中匹配到 xls 版本，样本跳过")
    if record is not None:
        record["release_month"] = month
    if owns_session:
        session.close()
    return record


def fetch_release_catalog(start_month: str = SAMPLE_START_MONTH, end_month: str = SAMPLE_END_MONTH) -> pd.DataFrame:
    session = make_session()
    records: list[dict[str, object]] = []
    for month in month_sequence(start_month, end_month):
        record = fetch_release_record(month, session=session, warn_missing=True, warn_on_error=True)
        if record is None:
            continue
        records.append(record)
    if not records:
        raise RuntimeError("no WASDE releases available; online fetch failed and no local html cache was found")
    out = pd.DataFrame(records).sort_values("report_date").reset_index(drop=True)
    out.to_csv(RELEASE_CATALOG_PATH, index=False, encoding="utf-8-sig")
    return out


def download_wasde_xls(release_month: str, xls_url: str, session):
    cache_path = _xls_cache(release_month, xls_url)
    if cache_path.exists():
        return cache_path
    try:
        response = session.get(xls_url, timeout=45)
        response.raise_for_status()
        cache_path.write_bytes(response.content)
        return cache_path
    except Exception as exc:
        warn(f"WASDE xls 下载失败 ({release_month}: {exc})")
        return None


def fetch_latest_corn_wasde_snapshot(
    lookback_months: int = 12,
    anchor_date: pd.Timestamp | str | None = None,
) -> dict[str, object]:
    session = make_session()
    anchor_ts = pd.Timestamp.today() if anchor_date is None else pd.Timestamp(anchor_date)
    recent_months = [
        (anchor_ts.to_period("M") - offset).strftime("%Y-%m")
        for offset in range(max(1, lookback_months))
    ]
    failures: list[str] = []

    try:
        for month in recent_months:
            record = fetch_release_record(month, session=session, warn_missing=False, warn_on_error=False)
            if record is None:
                continue
            path = download_wasde_xls(month, str(record["xls_url"]), session)
            if path is None:
                failures.append(f"{month}: xls download failed")
                continue
            try:
                parsed = parse_corn_sheet(path)
            except Exception as exc:
                failures.append(f"{month}: parse failed ({exc})")
                continue
            return {
                "report_date": pd.Timestamp(record["report_date"]),
                "report_month": pd.Timestamp(record["report_date"]).to_period("M").to_timestamp("M"),
                **record,
                **parsed,
            }
    finally:
        session.close()

    attempted = ", ".join(recent_months[: min(lookback_months, 6)])
    detail = f"；最近失败: {'; '.join(failures[-3:])}" if failures else ""
    raise RuntimeError(f"最近 {lookback_months} 个月未找到可解析的 WASDE 玉米报告（检查月份: {attempted}）{detail}")


def parse_corn_sheet(path) -> dict[str, object]:
    sheet = pd.read_excel(path, sheet_name="Page 12", header=None)
    corn_idx = None
    for idx in range(len(sheet)):
        if _row_label(sheet.iloc[idx]).strip().upper() == "CORN":
            corn_idx = idx
            break
    if corn_idx is None:
        raise ValueError("CORN section not found in Page 12")

    header_values = [str(value).strip() for value in sheet.iloc[corn_idx].tolist() if pd.notna(value)]
    month_values = [str(value).strip() for value in sheet.iloc[corn_idx + 1].tolist() if pd.notna(value)]
    marketing_year = header_values[-1] if header_values else ""
    prior_label = month_values[-2] if len(month_values) >= 2 else ""
    current_label = month_values[-1] if month_values else ""

    rows = {}
    for idx in range(corn_idx + 1, min(corn_idx + 22, len(sheet))):
        label = _row_label(sheet.iloc[idx])
        if label:
            rows[label] = _row_numeric_tail(sheet.iloc[idx])

    def tail_pair(label: str) -> tuple[float, float]:
        values = rows.get(label, [])
        if len(values) < 2:
            raise ValueError(f"{label} values unavailable")
        return values[-2], values[-1]

    area_planted_prev, area_planted_curr = tail_pair("Area Planted")
    area_harvested_prev, area_harvested_curr = tail_pair("Area Harvested")
    yield_prev, yield_curr = tail_pair("Yield per Harvested Acre")
    production_prev, production_curr = tail_pair("Production")
    ending_prev, ending_curr = tail_pair("Ending Stocks")

    return {
        "marketing_year": marketing_year,
        "previous_label": prior_label,
        "current_label": current_label,
        "area_planted_prev": area_planted_prev,
        "area_planted_curr": area_planted_curr,
        "area_harvested_prev": area_harvested_prev,
        "area_harvested_curr": area_harvested_curr,
        "yield_prev": yield_prev,
        "yield_curr": yield_curr,
        "production_prev": production_prev,
        "production_curr": production_curr,
        "ending_stocks_prev": ending_prev,
        "ending_stocks_curr": ending_curr,
        "production_surprise": production_curr - production_prev,
        "yield_surprise": yield_curr - yield_prev,
        "ending_stocks_surprise": ending_curr - ending_prev,
    }


def build_wasde_monthly(catalog: pd.DataFrame) -> pd.DataFrame:
    session = make_session()
    rows: list[dict[str, object]] = []
    for record in catalog.to_dict("records"):
        release_month = str(record["release_month"])
        path = download_wasde_xls(release_month, str(record["xls_url"]), session)
        if path is None:
            continue
        try:
            parsed = parse_corn_sheet(path)
        except Exception as exc:
            warn(f"WASDE xls 解析失败 ({release_month}: {exc})")
            continue
        rows.append(
            {
                "report_date": pd.Timestamp(record["report_date"]),
                "report_month": pd.Timestamp(record["report_date"]).to_period("M").to_timestamp("M"),
                "release_month": release_month,
                "xls_url": record["xls_url"],
                **parsed,
            }
        )
    out = pd.DataFrame(rows).sort_values("report_date").reset_index(drop=True)
    if out.empty:
        raise RuntimeError("corn WASDE monthly history unavailable")
    for col in ["production_surprise", "yield_surprise", "ending_stocks_surprise"]:
        std = out[col].std(ddof=0)
        out[f"std_{col}"] = np.nan if std is None or std == 0 or np.isnan(std) else out[col] / std
    out.to_csv(WASDE_MONTHLY_PATH, index=False, encoding="utf-8-sig")
    return out


def fetch_corn_prices(start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame:
    if PRICE_DAILY_PATH.exists():
        cached = pd.read_csv(PRICE_DAILY_PATH, parse_dates=["date"])
        if cached["date"].min() <= start_date and cached["date"].max() >= end_date:
            return cached

    yahoo = _fetch_yahoo_corn_prices(start_date, end_date)
    if yahoo is not None and len(yahoo) >= 500:
        yahoo.to_csv(PRICE_DAILY_PATH, index=False, encoding="utf-8-sig")
        return yahoo

    sina = _fetch_sina_corn_prices(start_date, end_date)
    if sina is not None and len(sina) >= 200:
        sina.to_csv(PRICE_DAILY_PATH, index=False, encoding="utf-8-sig")
        return sina

    if PRICE_DAILY_PATH.exists():
        warn("Corn 价格在线拉取失败，改用本地缓存 stage1_corn_price_daily.csv")
        return pd.read_csv(PRICE_DAILY_PATH, parse_dates=["date"])
    raise RuntimeError("corn daily price data unavailable")


def _fetch_yahoo_corn_prices(start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame | None:
    session = make_session()
    params = {
        "period1": int((start_date - pd.Timedelta(days=30)).timestamp()),
        "period2": int((end_date + pd.Timedelta(days=30)).timestamp()),
        "interval": "1d",
        "includeAdjustedClose": "true",
    }
    try:
        response = session.get("https://query1.finance.yahoo.com/v8/finance/chart/ZC=F", params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        result = payload["chart"]["result"][0]
        timezone = result["meta"].get("exchangeTimezoneName", "America/New_York")
        timestamps = result.get("timestamp", [])
        quote = result["indicators"]["quote"][0]
        frame = pd.DataFrame({"timestamp": timestamps, "close": quote["close"]})
        frame["date"] = pd.to_datetime(frame["timestamp"], unit="s", utc=True).dt.tz_convert(timezone).dt.tz_localize(None).dt.normalize()
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        frame = frame[["date", "close"]].dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
        frame["source"] = "Yahoo Finance chart API"
        if frame.empty:
            raise ValueError("Yahoo 返回空价格序列")
        return frame
    except Exception as exc:
        warn(f"Yahoo ZC=F 价格获取失败 ({exc})")
        return None


def _fetch_sina_corn_prices(start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame | None:
    session = make_session()
    today = pd.Timestamp.today()
    date_tag = f"{today.year}_{today.month}_{today.day}"
    url = f"https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_S{date_tag}=/GlobalFuturesService.getGlobalFuturesDailyKLine"
    try:
        response = session.get(url, params={"symbol": "C", "_": date_tag, "source": "web"}, timeout=30)
        response.raise_for_status()
        text = response.text
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end == -1:
            raise ValueError("Sina JSONP payload malformed")
        payload = json.loads(text[start : end + 1])
        frame = pd.DataFrame(payload)
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        frame = frame[["date", "close"]].dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
        frame["source"] = "Sina GlobalFuturesService symbol=C"
        if frame.empty:
            raise ValueError("Sina 返回空价格序列")
        if frame["date"].min() > start_date + pd.Timedelta(days=365):
            warn(
                "Sina 玉米期货序列覆盖不足，起点为 "
                f"{frame['date'].min().date()}，晚于事件研究所需起点 {start_date.date()}"
            )
        return frame
    except Exception as exc:
        warn(f"Sina 玉米价格获取失败 ({exc})")
        return None


def _ols(y: pd.Series, x: pd.Series) -> RegressionResult:
    frame = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    if len(frame) < 8:
        return RegressionResult(np.nan, np.nan, np.nan, np.nan, len(frame))
    model = sm.OLS(frame["y"], sm.add_constant(frame["x"])).fit(cov_type="HC1")
    return RegressionResult(
        beta=float(model.params["x"]),
        pvalue=float(model.pvalues["x"]),
        tvalue=float(model.tvalues["x"]),
        r2=float(model.rsquared),
        n=len(frame),
    )


def build_event_panel(wasde: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    px = prices.copy().sort_values("date").reset_index(drop=True)
    px["ret_1d"] = px["close"].pct_change()
    price_dates = px["date"].to_numpy(dtype="datetime64[ns]")
    rows: list[dict[str, object]] = []
    for report in wasde.to_dict("records"):
        report_date = pd.Timestamp(report["report_date"]).normalize()
        event_idx = int(np.searchsorted(price_dates, np.datetime64(report_date), side="left"))
        if event_idx >= len(px):
            continue
        if event_idx + 5 >= len(px) or event_idx + EVENT_ESTIMATION_START < 1:
            continue
        estimation = px.iloc[event_idx + EVENT_ESTIMATION_START : event_idx + EVENT_ESTIMATION_END + 1]["ret_1d"].dropna()
        if len(estimation) < 25:
            continue
        benchmark = float(estimation.mean())
        abnormal_map: dict[int, float] = {}
        valid = True
        for offset in range(-5, 6):
            idx = event_idx + offset
            ret = px.iloc[idx]["ret_1d"]
            if pd.isna(ret):
                valid = False
                break
            abnormal_map[offset] = float(ret - benchmark)
        if not valid:
            continue
        row = {
            "report_date": report_date,
            "event_trading_date": pd.Timestamp(px.iloc[event_idx]["date"]),
            "benchmark_mean_return": benchmark,
            **report,
        }
        for offset, abnormal in abnormal_map.items():
            row[f"abnormal_{offset:+d}"] = abnormal
        for name, (start, end) in EVENT_WINDOWS.items():
            row[name] = sum(abnormal_map[offset] for offset in range(start, end + 1))
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("report_date").reset_index(drop=True)
    if out.empty:
        raise RuntimeError("event panel unavailable")
    out.to_csv(EVENT_PANEL_PATH, index=False, encoding="utf-8-sig")
    return out


def regression_summary(event_panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    surprise_map = {
        "production": "std_production_surprise",
        "yield": "std_yield_surprise",
        "ending_stocks": "std_ending_stocks_surprise",
    }
    for surprise_name, surprise_col in surprise_map.items():
        for window_name in EVENT_WINDOWS:
            result = _ols(event_panel[window_name], event_panel[surprise_col])
            rows.append(
                {
                    "surprise": surprise_name,
                    "window": window_name,
                    "beta": result.beta,
                    "tvalue": result.tvalue,
                    "pvalue": result.pvalue,
                    "pstars": pstars(result.pvalue),
                    "r2": result.r2,
                    "n": result.n,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(REGRESSION_PATH, index=False, encoding="utf-8-sig")
    return out


def grouped_summary(event_panel: pd.DataFrame) -> pd.DataFrame:
    panel = event_panel.copy()
    panel["production_sign"] = np.where(panel["production_surprise"] >= 0, "positive", "negative")
    panel["season_group"] = np.where(panel["report_date"].dt.month.isin(GROWING_SEASON_MONTHS), "May-Aug", "Other")
    try:
        panel["abs_prod_bucket"] = pd.qcut(panel["production_surprise"].abs(), q=3, labels=["Small", "Medium", "Large"])
    except ValueError:
        panel["abs_prod_bucket"] = "All"

    rows: list[dict[str, object]] = []
    for group_type, col in [
        ("production_sign", "production_sign"),
        ("season_group", "season_group"),
        ("abs_production_size", "abs_prod_bucket"),
    ]:
        grouped = panel.groupby(col, dropna=False, observed=False)
        for group_name, sub in grouped:
            for window_name in EVENT_WINDOWS:
                rows.append(
                    {
                        "group_type": group_type,
                        "group_name": group_name,
                        "window": window_name,
                        "count": len(sub),
                        "mean": float(sub[window_name].mean()),
                        "median": float(sub[window_name].median()),
                        "std": float(sub[window_name].std(ddof=0)),
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(GROUP_PATH, index=False, encoding="utf-8-sig")
    return out


def plot_surprise_scatter(event_panel: pd.DataFrame, regressions: pd.DataFrame) -> None:
    subset = regressions[regressions["surprise"] == "production"].set_index("window")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, window in zip(axes, ["car_0_0", "car_m5_m1"]):
        x = event_panel["std_production_surprise"]
        y = event_panel[window] * 10000
        ax.scatter(x, y, color="#2A9D8F", alpha=0.75, s=32)
        frame = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
        if len(frame) >= 8:
            model = sm.OLS(frame["y"], sm.add_constant(frame["x"])).fit()
            grid = np.linspace(frame["x"].min(), frame["x"].max(), 200)
            ax.plot(grid, model.params["const"] + model.params["x"] * grid, color="#BC4749", linewidth=2)
        row = subset.loc[window]
        ax.set_title(f"{window} vs. 标准化产量 surprise")
        ax.set_xlabel("标准化产量 surprise")
        ax.set_ylabel("CAR (bp)")
        ax.grid(alpha=0.25)
        ax.text(
            0.03,
            0.95,
            f"beta={row['beta'] * 10000:.1f}bp{row['pstars']}\np={row['pvalue']:.3f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.3", "fc": "#F1FAEE", "ec": "#457B9D"},
        )
    save_fig(fig, OUTPUT_DIR / "stage1_production_surprise_scatter.png", "USDA WASDE + Yahoo Finance ZC=F")


def plot_event_profile(event_panel: pd.DataFrame) -> None:
    panel = event_panel.copy()
    panel["production_sign"] = np.where(panel["production_surprise"] >= 0, "positive", "negative")
    fig, ax = plt.subplots(figsize=(10, 5))
    offsets = list(range(-5, 6))
    for label, color in [("positive", "#BC4749"), ("negative", "#2A9D8F")]:
        sub = panel.loc[panel["production_sign"] == label]
        means = [sub[f"abnormal_{offset:+d}"].mean() * 10000 for offset in offsets]
        ax.plot(offsets, means, marker="o", linewidth=2, label=label, color=color)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("产量 surprise 方向分组的平均异常收益路径")
    ax.set_xlabel("相对报告日的交易日")
    ax.set_ylabel("平均异常收益 (bp)")
    ax.legend()
    ax.grid(alpha=0.25)
    save_fig(fig, OUTPUT_DIR / "stage1_event_profile.png", "USDA WASDE + Yahoo Finance ZC=F")


def write_interpretation(stage1: Stage1Result, regressions: pd.DataFrame) -> None:
    prod = regressions[regressions["surprise"] == "production"].set_index("window")
    coverage = (
        f"WASDE 样本 {stage1.wasde_monthly['report_date'].min().date()} 至 "
        f"{stage1.wasde_monthly['report_date'].max().date()}，"
        f"事件样本 {len(stage1.event_panel)} 个。"
    )
    lines = [
        "# 阶段一结论",
        "",
        coverage,
        "",
        "## 关键回归",
        "",
        f"- `CAR[0,0] ~ std_production_surprise`：beta={prod.loc['car_0_0', 'beta'] * 10000:.1f} bp, p={prod.loc['car_0_0', 'pvalue']:.4f}{prod.loc['car_0_0', 'pstars']}",
        f"- `CAR[-1,+1] ~ std_production_surprise`：beta={prod.loc['car_m1_p1', 'beta'] * 10000:.1f} bp, p={prod.loc['car_m1_p1', 'pvalue']:.4f}{prod.loc['car_m1_p1', 'pstars']}",
        f"- `CAR[0,+5] ~ std_production_surprise`：beta={prod.loc['car_0_p5', 'beta'] * 10000:.1f} bp, p={prod.loc['car_0_p5', 'pvalue']:.4f}{prod.loc['car_0_p5', 'pstars']}",
        f"- `CAR[-5,-1] ~ std_production_surprise`：beta={prod.loc['car_m5_m1', 'beta'] * 10000:.1f} bp, p={prod.loc['car_m5_m1', 'pvalue']:.4f}{prod.loc['car_m5_m1', 'pstars']}",
        "",
        "## 解释",
        "",
        "- 若 `CAR[0,0]` 或 `CAR[-1,+1]` 对产量 surprise 显著为负，说明 USDA 新增供给信息会压低价格。",
        "- 若 `CAR[-5,-1]` 已显著，说明报告前存在定价漂移；这不等于内幕信息，但说明公开渠道信息可能已被部分吸收。",
        "- 本实现使用日收盘价，无法分离报告发布时间前后的盘中跳变；因此这是保守版事件研究。",
    ]
    if WARNINGS:
        lines.extend(["", "## WARNING", ""])
        lines.extend([f"- {item}" for item in WARNINGS])
    INTERPRETATION_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_stage1(start_month: str = SAMPLE_START_MONTH, end_month: str = SAMPLE_END_MONTH) -> Stage1Result:
    setup_style()
    catalog = fetch_release_catalog(start_month, end_month)
    wasde = build_wasde_monthly(catalog)
    price_start = wasde["report_date"].min() + pd.Timedelta(days=EVENT_ESTIMATION_START - 10)
    price_end = wasde["report_date"].max() + pd.Timedelta(days=10)
    prices = fetch_corn_prices(price_start, price_end)
    event_panel = build_event_panel(wasde, prices)
    regressions = regression_summary(event_panel)
    grouped_summary(event_panel)
    plot_surprise_scatter(event_panel, regressions)
    plot_event_profile(event_panel)
    result = Stage1Result(catalog, wasde, prices, event_panel)
    write_interpretation(result, regressions)
    save_warnings(WARNINGS_PATH)
    return result


if __name__ == "__main__":
    run_stage1()
