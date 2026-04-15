from __future__ import annotations

from dataclasses import dataclass
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

try:
    from .config import MANUAL_DIR, OUTPUT_DIR, PREDICTOR_TEMPLATE_COLUMNS
    from .plot_utils import save_fig, setup_style
    from .utils import WARNINGS, warn
except ImportError:
    from config import MANUAL_DIR, OUTPUT_DIR, PREDICTOR_TEMPLATE_COLUMNS
    from plot_utils import save_fig, setup_style
    from utils import WARNINGS, warn


PREDICTOR_TEMPLATE_PATH = MANUAL_DIR / "remote_sensing_predictors_template.csv"
PREDICTOR_INPUT_PATH = MANUAL_DIR / "remote_sensing_predictors.csv"
STAGE2_PANEL_PATH = OUTPUT_DIR / "stage2_predictor_panel.csv"
STAGE2_OOS_PATH = OUTPUT_DIR / "stage2_oos_predictions.csv"
STAGE2_SUMMARY_PATH = OUTPUT_DIR / "stage2_summary.csv"
STAGE3_PANEL_PATH = OUTPUT_DIR / "stage3_price_panel.csv"
STAGE3_SUMMARY_PATH = OUTPUT_DIR / "stage3_summary.csv"
INTERPRETATION_PATH = OUTPUT_DIR / "stage23_interpretation.md"


@dataclass
class ModelResult:
    model_name: str
    n: int
    r2: float
    adj_r2: float
    coefficients: list[dict[str, object]]


def _cleanup_stage23_outputs() -> None:
    for path in [
        STAGE2_PANEL_PATH,
        STAGE2_OOS_PATH,
        OUTPUT_DIR / "stage2_oos_predictions.png",
        STAGE2_SUMMARY_PATH,
        STAGE3_PANEL_PATH,
        STAGE3_SUMMARY_PATH,
    ]:
        if path.exists():
            path.unlink()


def ensure_predictor_template() -> None:
    if PREDICTOR_TEMPLATE_PATH.exists():
        return
    template = pd.DataFrame(
        [
            {
                "date": "2024-07-31",
                "signal_date": "2024-08-01",
                "ndvi_anomaly": "",
                "precip_anomaly": "",
                "temp_anomaly": "",
                "pdsi": "",
                "inventory_to_use": "",
                "basis": "",
                "notes": "date 填观测月份月末；stage2 自动用 t-1 月预测下一期 WASDE",
            },
            {
                "date": "2024-08-31",
                "signal_date": "2024-09-03",
                "ndvi_anomaly": "",
                "precip_anomaly": "",
                "temp_anomaly": "",
                "pdsi": "",
                "inventory_to_use": "",
                "basis": "",
                "notes": "signal_date 用该月信息真正公开的日期；stage3 用它对齐未来20交易日收益",
            },
        ],
        columns=PREDICTOR_TEMPLATE_COLUMNS,
    )
    template.to_csv(PREDICTOR_TEMPLATE_PATH, index=False, encoding="utf-8-sig")


def load_predictor_panel() -> pd.DataFrame | None:
    ensure_predictor_template()
    if not PREDICTOR_INPUT_PATH.exists():
        warn("未发现 data/manual/remote_sensing_predictors.csv；阶段二/三跳过，已写入模板文件")
        return None
    panel = pd.read_csv(PREDICTOR_INPUT_PATH)
    if "date" not in panel.columns:
        warn("remote_sensing_predictors.csv 缺少 date 列；阶段二/三跳过")
        return None
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
    if "signal_date" in panel.columns:
        panel["signal_date"] = pd.to_datetime(panel["signal_date"], errors="coerce")
    else:
        panel["signal_date"] = pd.NaT
    for col in panel.columns:
        if col in {"date", "signal_date", "notes"}:
            continue
        panel[col] = pd.to_numeric(panel[col], errors="coerce")
    panel["date"] = panel["date"].dt.to_period("M").dt.to_timestamp("M")
    panel = panel.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if panel.empty:
        warn("remote_sensing_predictors.csv 为空；阶段二/三跳过")
        return None
    return panel


def _fit_ols(frame: pd.DataFrame, y_col: str, x_cols: list[str], model_name: str) -> ModelResult | None:
    cols = [y_col, *x_cols]
    subset = frame[cols].dropna()
    if len(subset) < max(12, len(x_cols) + 8):
        return None
    model = sm.OLS(subset[y_col], sm.add_constant(subset[x_cols])).fit(cov_type="HC1")
    coefficients = []
    for variable in ["const", *x_cols]:
        coefficients.append(
            {
                "model_name": model_name,
                "variable": variable,
                "coef": float(model.params[variable]),
                "tvalue": float(model.tvalues[variable]),
                "pvalue": float(model.pvalues[variable]),
            }
        )
    return ModelResult(
        model_name=model_name,
        n=len(subset),
        r2=float(model.rsquared),
        adj_r2=float(model.rsquared_adj),
        coefficients=coefficients,
    )


def build_stage2_panel(wasde: pd.DataFrame, predictors: pd.DataFrame) -> pd.DataFrame:
    pred = predictors.copy()
    pred["report_month"] = pred["date"] + pd.offsets.MonthEnd(1)
    target = wasde[
        [
            "report_date",
            "report_month",
            "production_surprise",
            "yield_surprise",
            "ending_stocks_surprise",
        ]
    ].copy()
    merged = target.merge(pred, on="report_month", how="left", suffixes=("", "_raw"))
    merged = merged.sort_values("report_date").reset_index(drop=True)
    merged["production_surprise_lag1"] = merged["production_surprise"].shift(1)
    merged.to_csv(STAGE2_PANEL_PATH, index=False, encoding="utf-8-sig")
    return merged


def rolling_oos_predictions(frame: pd.DataFrame, target_col: str, feature_cols: list[str], train_size: int = 60) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    frame = frame.sort_values("report_date").reset_index(drop=True)
    for idx in range(train_size, len(frame)):
        train = frame.iloc[idx - train_size : idx].copy()
        test = frame.iloc[[idx]].copy()
        if test[target_col].isna().all():
            continue
        train_model = train[[target_col, *feature_cols]].dropna()
        train_ar1 = train[[target_col, "production_surprise_lag1"]].dropna()
        train_mean = train[target_col].dropna()
        if len(train_model) < max(24, len(feature_cols) + 10) or len(train_ar1) < 24 or len(train_mean) < 24:
            continue
        if test[feature_cols].isna().any(axis=None):
            continue
        if test["production_surprise_lag1"].isna().any():
            continue
        model = sm.OLS(train_model[target_col], sm.add_constant(train_model[feature_cols])).fit()
        ar1_model = sm.OLS(train_ar1[target_col], sm.add_constant(train_ar1[["production_surprise_lag1"]])).fit()
        pred_model = float(model.predict(sm.add_constant(test[feature_cols], has_constant="add")).iloc[0])
        pred_ar1 = float(ar1_model.predict(sm.add_constant(test[["production_surprise_lag1"]], has_constant="add")).iloc[0])
        pred_mean = float(train_mean.mean())
        actual = float(test[target_col].iloc[0])
        rows.append(
            {
                "report_date": test["report_date"].iloc[0],
                "actual": actual,
                "pred_model": pred_model,
                "pred_ar1": pred_ar1,
                "pred_mean": pred_mean,
            }
        )
    return pd.DataFrame(rows)


def plot_stage2_oos(predictions: pd.DataFrame) -> None:
    if predictions.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(predictions["report_date"], predictions["actual"], label="Actual surprise", color="#1D3557")
    ax.plot(predictions["report_date"], predictions["pred_model"], label="RS/climate model", color="#2A9D8F")
    ax.plot(predictions["report_date"], predictions["pred_ar1"], label="AR(1) benchmark", color="#BC4749", alpha=0.8)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title("阶段二滚动样本外预测")
    ax.set_ylabel("WASDE production surprise")
    ax.legend()
    ax.grid(alpha=0.25)
    save_fig(fig, OUTPUT_DIR / "stage2_oos_predictions.png", "用户提供的遥感/气候月度表 + Stage1 WASDE")


def summarize_stage2(stage2_panel: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [col for col in ["ndvi_anomaly", "precip_anomaly", "temp_anomaly", "pdsi"] if col in stage2_panel.columns]
    rows: list[dict[str, object]] = []
    if len(feature_cols) < 2:
        warn("阶段二可用 predictors 少于2列，无法运行完整遥感/气候回归")
        for path in [STAGE2_SUMMARY_PATH, STAGE2_OOS_PATH, OUTPUT_DIR / "stage2_oos_predictions.png"]:
            if path.exists():
                path.unlink()
        return pd.DataFrame()

    models = [
        _fit_ols(stage2_panel, "production_surprise", feature_cols, "stage2_full"),
        _fit_ols(stage2_panel, "production_surprise", ["production_surprise_lag1"], "stage2_ar1"),
    ]
    for result in [item for item in models if item is not None]:
        rows.append(
            {
                "model_name": result.model_name,
                "n": result.n,
                "r2": result.r2,
                "adj_r2": result.adj_r2,
                "metric": "model",
                "variable": "all",
                "coef": np.nan,
                "tvalue": np.nan,
                "pvalue": np.nan,
            }
        )
        rows.extend(result.coefficients)

    predictions = rolling_oos_predictions(stage2_panel, "production_surprise", feature_cols)
    if not predictions.empty:
        sse_model = float(((predictions["actual"] - predictions["pred_model"]) ** 2).sum())
        sse_ar1 = float(((predictions["actual"] - predictions["pred_ar1"]) ** 2).sum())
        sse_mean = float(((predictions["actual"] - predictions["pred_mean"]) ** 2).sum())
        rows.extend(
            [
                {
                    "model_name": "stage2_oos",
                    "n": len(predictions),
                    "r2": np.nan,
                    "adj_r2": np.nan,
                    "metric": "oos_r2_vs_ar1",
                    "variable": "production_surprise",
                    "coef": np.nan if sse_ar1 == 0 else 1 - sse_model / sse_ar1,
                    "tvalue": np.nan,
                    "pvalue": np.nan,
                },
                {
                    "model_name": "stage2_oos",
                    "n": len(predictions),
                    "r2": np.nan,
                    "adj_r2": np.nan,
                    "metric": "oos_r2_vs_mean",
                    "variable": "production_surprise",
                    "coef": np.nan if sse_mean == 0 else 1 - sse_model / sse_mean,
                    "tvalue": np.nan,
                    "pvalue": np.nan,
                },
            ]
        )
        predictions.to_csv(STAGE2_OOS_PATH, index=False, encoding="utf-8-sig")
        plot_stage2_oos(predictions)
    out = pd.DataFrame(rows)
    if not out.empty:
        out.to_csv(STAGE2_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    elif STAGE2_SUMMARY_PATH.exists():
        STAGE2_SUMMARY_PATH.unlink()
    return out


def forward_return(prices: pd.DataFrame, signal_date: pd.Timestamp, horizon: int = 20) -> float | None:
    px = prices.sort_values("date").reset_index(drop=True)
    dates = px["date"].to_numpy(dtype="datetime64[ns]")
    idx = int(np.searchsorted(dates, np.datetime64(signal_date.normalize()), side="left"))
    if idx >= len(px) or idx + horizon >= len(px):
        return None
    start = float(px.iloc[idx]["close"])
    end = float(px.iloc[idx + horizon]["close"])
    if start <= 0 or end <= 0:
        return None
    return end / start - 1


def build_stage3_panel(wasde: pd.DataFrame, predictors: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    panel = predictors.copy()
    panel["signal_date"] = panel["signal_date"].fillna(panel["date"])
    panel["signal_date"] = pd.to_datetime(panel["signal_date"], errors="coerce")
    panel["report_month"] = panel["signal_date"].dt.to_period("M").dt.to_timestamp("M")
    panel["forward_20d_return"] = panel["signal_date"].apply(lambda x: forward_return(prices, x) if pd.notna(x) else np.nan)
    known = wasde[["report_date", "production_surprise", "ending_stocks_curr"]].copy()
    known = known.sort_values("report_date").rename(
        columns={
            "report_date": "latest_wasde_date",
            "production_surprise": "known_production_surprise",
            "ending_stocks_curr": "known_ending_stocks",
        }
    )
    panel = panel.sort_values("signal_date")
    panel = pd.merge_asof(panel, known, left_on="signal_date", right_on="latest_wasde_date", direction="backward")
    panel.to_csv(STAGE3_PANEL_PATH, index=False, encoding="utf-8-sig")
    return panel


def summarize_stage3(stage3_panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    control_cols = [col for col in ["inventory_to_use", "basis", "known_production_surprise", "known_ending_stocks"] if col in stage3_panel.columns]
    ndvi_model_cols = [col for col in ["ndvi_anomaly", *control_cols] if col in stage3_panel.columns]
    climate_model_cols = [col for col in ["ndvi_anomaly", "precip_anomaly", "temp_anomaly", "pdsi", *control_cols] if col in stage3_panel.columns]
    models = []
    if "ndvi_anomaly" in stage3_panel.columns:
        models.append(_fit_ols(stage3_panel, "forward_20d_return", ndvi_model_cols, "stage3_ndvi_plus_controls"))
    if len(climate_model_cols) >= 4:
        models.append(_fit_ols(stage3_panel, "forward_20d_return", climate_model_cols, "stage3_full"))
    if not any(model is not None for model in models):
        warn("阶段三缺少足够的 predictor/control 列或样本量不足，跳过价格直接检验")
        if STAGE3_SUMMARY_PATH.exists():
            STAGE3_SUMMARY_PATH.unlink()
        return pd.DataFrame()
    for result in [item for item in models if item is not None]:
        rows.append(
            {
                "model_name": result.model_name,
                "n": result.n,
                "r2": result.r2,
                "adj_r2": result.adj_r2,
                "metric": "model",
                "variable": "all",
                "coef": np.nan,
                "tvalue": np.nan,
                "pvalue": np.nan,
            }
        )
        rows.extend(result.coefficients)
    out = pd.DataFrame(rows)
    out.to_csv(STAGE3_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    return out


def write_interpretation(stage2_summary: pd.DataFrame, stage3_summary: pd.DataFrame) -> None:
    lines = [
        "# 阶段二/三说明",
        "",
        "- 阶段二固定使用 `t-1` 月 predictors 预测 `t` 月 WASDE production surprise。",
        "- 阶段三默认使用 `signal_date` 对齐未来 20 个交易日收益；若未提供，则退化为 `date`。",
        "- NDVI/气象原始抓取未在当前脚本内硬编码，原因是实际可用日期和空间聚合口径必须由研究者先固定，否则容易引入前视偏差。",
    ]
    if stage2_summary.empty:
        lines.extend(["", "- 阶段二当前未运行：缺少 `data/manual/remote_sensing_predictors.csv` 或样本不足。"])
    if stage3_summary.empty:
        lines.extend(["", "- 阶段三当前未运行：缺少足够的 predictors/control/signal_date 样本。"])
    if WARNINGS:
        lines.extend(["", "## WARNING", ""])
        lines.extend([f"- {item}" for item in WARNINGS])
    INTERPRETATION_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_stage23(wasde: pd.DataFrame, prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    setup_style()
    predictors = load_predictor_panel()
    if predictors is None:
        _cleanup_stage23_outputs()
        write_interpretation(pd.DataFrame(), pd.DataFrame())
        return pd.DataFrame(), pd.DataFrame()
    stage2_panel = build_stage2_panel(wasde, predictors)
    stage2_summary = summarize_stage2(stage2_panel)
    stage3_panel = build_stage3_panel(wasde, predictors, prices)
    stage3_summary = summarize_stage3(stage3_panel)
    write_interpretation(stage2_summary, stage3_summary)
    return stage2_summary, stage3_summary


if __name__ == "__main__":
    raise SystemExit("请先运行 main.py 或在交互环境中调用 run_stage23()")
