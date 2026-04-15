from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from .config import OUTPUT_DIR
    from .stage1_event_study import fetch_latest_corn_wasde_snapshot
except ImportError:
    from config import OUTPUT_DIR
    from stage1_event_study import fetch_latest_corn_wasde_snapshot


APP_TITLE = "WASDE Corn Yield Surprise Monitor"
APP_WARNING = "信息工具，非交易信号。历史统计基于 2013-2024 CBOT 玉米日收盘事件研究。"


def _require_output(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path.name}。请先在项目目录运行 `python main.py` 生成预计算输出。")
    return path


@st.cache_data(show_spinner=False)
def load_monitor_data() -> dict[str, pd.DataFrame | str]:
    history = pd.read_csv(_require_output(OUTPUT_DIR / "stage1_event_panel.csv"), parse_dates=["report_date", "event_trading_date"])
    direction = pd.read_csv(_require_output(OUTPUT_DIR / "drift_by_direction.csv"))
    period = pd.read_csv(_require_output(OUTPUT_DIR / "drift_by_period.csv"))
    beta_path = pd.read_csv(_require_output(OUTPUT_DIR / "drift_daily_beta_path.csv"))
    warnings_path = OUTPUT_DIR / "warnings.log"
    warnings_text = warnings_path.read_text(encoding="utf-8").strip() if warnings_path.exists() else ""
    return {
        "history": history.sort_values("report_date").reset_index(drop=True),
        "direction": direction,
        "period": period,
        "beta_path": beta_path.sort_values("horizon").reset_index(drop=True),
        "warnings_text": warnings_text,
    }


def snapshot_from_history_row(row: pd.Series) -> dict[str, object]:
    return {
        "report_date": pd.Timestamp(row["report_date"]),
        "yield_prev": float(row["yield_prev"]),
        "yield_curr": float(row["yield_curr"]),
        "yield_surprise": float(row["yield_surprise"]),
        "std_yield_surprise": float(row["std_yield_surprise"]),
        "source_label": "本地历史最近一期",
    }


def compute_snapshot_metrics(snapshot: dict[str, object], history: pd.DataFrame) -> dict[str, object]:
    hist_surprise = pd.to_numeric(history["yield_surprise"], errors="coerce").dropna()
    hist_std = float(hist_surprise.std(ddof=0)) if len(hist_surprise) > 1 else np.nan
    raw_surprise = float(snapshot["yield_surprise"])
    std_surprise = snapshot.get("std_yield_surprise")
    if std_surprise is None or pd.isna(std_surprise):
        std_surprise = raw_surprise / hist_std if hist_std and not np.isnan(hist_std) else np.nan
    std_surprise = float(std_surprise) if std_surprise is not None else np.nan
    percentile = float((hist_surprise <= raw_surprise).mean() * 100) if not hist_surprise.empty else np.nan

    if raw_surprise < 0:
        direction_key = "negative"
        direction_label = "负 surprise"
        implication = "yield下调 -> 历史上对应利多方向"
    elif raw_surprise > 0:
        direction_key = "positive"
        direction_label = "正 surprise"
        implication = "yield上调 -> 历史上对应利空方向"
    else:
        direction_key = "neutral"
        direction_label = "零 surprise"
        implication = "与上月持平"

    return {
        **snapshot,
        "std_surprise": std_surprise,
        "std_yield_surprise": std_surprise,
        "percentile": percentile,
        "direction_key": direction_key,
        "direction_label": direction_label,
        "direction_implication": implication,
        "is_large": bool(not np.isnan(std_surprise) and abs(std_surprise) > 1.5),
    }


def significance_badge(pvalue: float) -> str:
    if pvalue < 0.05:
        return "✅ 显著"
    if pvalue < 0.10:
        return "⚠️ 边际显著"
    return "❌ 不显著"


def describe_negative_period_trend(first_mean: float, second_mean: float, second_p: float) -> str:
    if second_mean <= 0:
        return "后半段消失"
    if second_p >= 0.10:
        return "后半段不稳健"
    ratio = second_mean / first_mean if first_mean else np.nan
    if not np.isnan(ratio) and ratio >= 0.85:
        return "基本稳定"
    if not np.isnan(ratio) and ratio >= 0.55:
        return "略降但仍存在"
    return "明显衰减"


def setup_page() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🌽", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; padding-bottom: 2.25rem; max-width: 1180px;}
        .monitor-card, .stat-card {
            border-radius: 24px;
            padding: 1.2rem 1.35rem;
            border: 1px solid rgba(17, 24, 39, 0.10);
            box-shadow: 0 14px 34px rgba(15, 23, 42, 0.08);
        }
        .monitor-card.negative, .stat-card.negative {
            background: linear-gradient(135deg, #e8f7ec 0%, #d7f0de 100%);
        }
        .monitor-card.positive, .stat-card.positive {
            background: linear-gradient(135deg, #f3f4f6 0%, #e8ebef 100%);
        }
        .monitor-card.neutral {
            background: linear-gradient(135deg, #f8fafc 0%, #eef2f7 100%);
        }
        .monitor-card.large {
            border: 3px solid #c1121f;
        }
        .eyebrow {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #4b5563;
            margin-bottom: 0.35rem;
        }
        .card-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #111827;
            margin-bottom: 0.2rem;
        }
        .subtle {
            color: #4b5563;
            font-size: 0.96rem;
        }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
            gap: 0.75rem 1rem;
            margin-top: 1rem;
        }
        .metric-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #6b7280;
        }
        .metric-value {
            font-size: 1.1rem;
            font-weight: 700;
            color: #111827;
            margin-top: 0.15rem;
        }
        .pill {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-right: 0.4rem;
        }
        .pill.green {background: #cdeed5; color: #0f5132;}
        .pill.gray {background: #e5e7eb; color: #374151;}
        .pill.red {background: #ffd8dd; color: #9f1239;}
        .card-warning {
            margin-top: 1rem;
            padding-top: 0.8rem;
            border-top: 1px solid rgba(17, 24, 39, 0.09);
            color: #7f1d1d;
            font-weight: 600;
        }
        .stat-line {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.18rem 0;
            color: #111827;
        }
        .stat-line .label {color: #4b5563;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_latest_card(snapshot_metrics: dict[str, object]) -> None:
    tone = snapshot_metrics["direction_key"]
    pill_class = "green" if tone == "negative" else "gray" if tone == "positive" else "gray"
    large_pill = '<span class="pill red">大 surprise</span>' if snapshot_metrics["is_large"] else ""
    std_text = "N/A" if np.isnan(snapshot_metrics["std_surprise"]) else f"{snapshot_metrics['std_surprise']:+.2f}σ"
    pct_text = "N/A" if np.isnan(snapshot_metrics["percentile"]) else f"{snapshot_metrics['percentile']:.0f}%"
    card_class = f"monitor-card {tone}" + (" large" if snapshot_metrics["is_large"] else "")

    st.markdown(
        f"""
        <div class="{card_class}">
            <div class="eyebrow">Latest report snapshot</div>
            <div class="card-title">🌽 {APP_TITLE}</div>
            <div class="subtle">来源: {snapshot_metrics.get("source_label", "实时抓取")}</div>
            <div style="margin-top:0.8rem;">
                <span class="pill {pill_class}">{snapshot_metrics['direction_label']}</span>
                {large_pill}
            </div>
            <div class="metric-grid">
                <div>
                    <div class="metric-label">最新报告</div>
                    <div class="metric-value">{pd.Timestamp(snapshot_metrics['report_date']).strftime("%Y-%m-%d")}</div>
                </div>
                <div>
                    <div class="metric-label">Yield 估计</div>
                    <div class="metric-value">{snapshot_metrics['yield_curr']:.1f} bu/acre</div>
                </div>
                <div>
                    <div class="metric-label">上月 Yield</div>
                    <div class="metric-value">{snapshot_metrics['yield_prev']:.1f} bu/acre</div>
                </div>
                <div>
                    <div class="metric-label">Surprise</div>
                    <div class="metric-value">{snapshot_metrics['yield_surprise']:+.1f} bu/acre ({std_text})</div>
                </div>
                <div>
                    <div class="metric-label">历史百分位</div>
                    <div class="metric-value">{pct_text}</div>
                </div>
                <div>
                    <div class="metric-label">方向解释</div>
                    <div class="metric-value">{snapshot_metrics['direction_implication']}</div>
                </div>
            </div>
            <div class="card-warning">⚠️ {APP_WARNING}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_reference_cards(direction: pd.DataFrame, period: pd.DataFrame) -> None:
    direction_h5 = direction.loc[direction["horizon"] == 5].set_index("group_name")
    period_h5 = period.loc[(period["metric"] == "signed_car") & (period["horizon"] == 5)].set_index("group_name")

    neg = direction_h5.loc["Negative yield surprise"]
    pos = direction_h5.loc["Positive yield surprise"]
    neg_first = period_h5.loc["2013-2018 negative"]
    neg_second = period_h5.loc["2019-2024 negative"]
    trend_text = describe_negative_period_trend(float(neg_first["mean_bp"]), float(neg_second["mean_bp"]), float(neg_second["pvalue"]))

    neg_html = f"""
    <div class="stat-card negative">
        <div class="eyebrow">Historical reference</div>
        <div class="card-title">负 surprise 组 (yield↓)</div>
        <div class="stat-line"><span class="label">历史样本</span><strong>{int(neg['n'])} 次</strong></div>
        <div class="stat-line"><span class="label">CAR[0,+5]</span><strong>{neg['mean_bp']:.1f} bp</strong></div>
        <div class="stat-line"><span class="label">p 值</span><strong>{neg['pvalue']:.4f}</strong></div>
        <div class="stat-line"><span class="label">状态</span><strong>{significance_badge(float(neg['pvalue']))}</strong></div>
        <div class="stat-line"><span class="label">前半段</span><strong>{neg_first['mean_bp']:.1f} bp {'✅' if neg_first['pvalue'] < 0.05 else '❌'}</strong></div>
        <div class="stat-line"><span class="label">后半段</span><strong>{neg_second['mean_bp']:.1f} bp {'✅' if neg_second['pvalue'] < 0.05 else '❌'}</strong></div>
        <div class="stat-line"><span class="label">趋势</span><strong>{trend_text}</strong></div>
    </div>
    """

    pos_html = f"""
    <div class="stat-card positive">
        <div class="eyebrow">Historical reference</div>
        <div class="card-title">正 surprise 组 (yield↑)</div>
        <div class="stat-line"><span class="label">历史样本</span><strong>{int(pos['n'])} 次</strong></div>
        <div class="stat-line"><span class="label">CAR[0,+5]</span><strong>{pos['mean_bp']:.1f} bp</strong></div>
        <div class="stat-line"><span class="label">p 值</span><strong>{pos['pvalue']:.3f}</strong></div>
        <div class="stat-line"><span class="label">状态</span><strong>{significance_badge(float(pos['pvalue']))}</strong></div>
        <div class="stat-line"><span class="label">历史结论</span><strong>未见稳定后续漂移</strong></div>
    </div>
    """

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(neg_html, unsafe_allow_html=True)
    with col2:
        st.markdown(pos_html, unsafe_allow_html=True)


def prepare_timeline_frame(history: pd.DataFrame, latest_snapshot: dict[str, object] | None) -> pd.DataFrame:
    frame = history[["report_date", "yield_surprise", "std_yield_surprise", "car_0_p5"]].copy()
    frame["car_0_p5_bp"] = frame["car_0_p5"] * 10000
    frame["direction"] = np.where(
        frame["yield_surprise"] < 0,
        "Negative yield surprise",
        np.where(frame["yield_surprise"] > 0, "Positive yield surprise", "Zero surprise"),
    )
    frame["is_latest"] = False

    if latest_snapshot is None:
        latest_idx = frame["report_date"].idxmax()
        frame.loc[latest_idx, "is_latest"] = True
        return frame

    latest_date = pd.Timestamp(latest_snapshot["report_date"]).normalize()
    latest_std = latest_snapshot.get("std_yield_surprise", latest_snapshot.get("std_surprise", np.nan))
    latest_std = float(latest_std) if latest_std is not None and not pd.isna(latest_std) else np.nan
    match = frame["report_date"].dt.normalize() == latest_date
    if match.any():
        frame.loc[match, "is_latest"] = True
        frame.loc[match, "yield_surprise"] = float(latest_snapshot["yield_surprise"])
        frame.loc[match, "std_yield_surprise"] = latest_std
        return frame

    extra = pd.DataFrame(
        [
            {
                "report_date": latest_date,
                "yield_surprise": float(latest_snapshot["yield_surprise"]),
                "std_yield_surprise": latest_std,
                "car_0_p5": np.nan,
                "car_0_p5_bp": np.nan,
                "direction": "Negative yield surprise" if latest_snapshot["yield_surprise"] < 0 else "Positive yield surprise",
                "is_latest": True,
            }
        ]
    )
    return pd.concat([frame, extra], ignore_index=True).sort_values("report_date").reset_index(drop=True)


def render_surprise_timeline(history: pd.DataFrame, latest_snapshot: dict[str, object] | None) -> None:
    frame = prepare_timeline_frame(history, latest_snapshot)
    fig = go.Figure()
    palette = {
        "Negative yield surprise": "#2A9D8F",
        "Positive yield surprise": "#9CA3AF",
        "Zero surprise": "#CBD5E1",
    }

    for direction in ["Negative yield surprise", "Positive yield surprise", "Zero surprise"]:
        sub = frame.loc[(frame["direction"] == direction) & (~frame["is_latest"])].copy()
        if sub.empty:
            continue
        hover = [
            (
                f"日期: {date:%Y-%m-%d}<br>"
                f"原始 surprise: {surprise:+.1f} bu/acre<br>"
                f"CAR[0,+5]: {'N/A' if pd.isna(car) else f'{car:.1f} bp'}"
            )
            for date, surprise, car in zip(sub["report_date"], sub["yield_surprise"], sub["car_0_p5_bp"])
        ]
        fig.add_trace(
            go.Scatter(
                x=sub["report_date"],
                y=sub["std_yield_surprise"],
                mode="markers",
                name=direction,
                marker={"size": 9, "color": palette[direction], "opacity": 0.82},
                hovertemplate="%{text}<extra></extra>",
                text=hover,
            )
        )

    latest = frame.loc[frame["is_latest"]].tail(1)
    if not latest.empty:
        row = latest.iloc[0]
        latest_color = palette.get(str(row["direction"]), "#E76F51")
        car_label = "N/A" if pd.isna(row["car_0_p5_bp"]) else f"{row['car_0_p5_bp']:.1f} bp"
        fig.add_trace(
            go.Scatter(
                x=[row["report_date"]],
                y=[row["std_yield_surprise"]],
                mode="markers",
                name="Latest",
                marker={"size": 16, "color": latest_color, "line": {"color": "#111827", "width": 2}},
                hovertemplate=(
                    f"日期: {row['report_date']:%Y-%m-%d}<br>"
                    f"原始 surprise: {row['yield_surprise']:+.1f} bu/acre<br>"
                    f"CAR[0,+5]: {car_label}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis_title="报告日期",
        yaxis_title="标准化 yield surprise",
        legend_title="方向",
        height=420,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_yaxes(zeroline=True, zerolinewidth=1, zerolinecolor="#CBD5E1", gridcolor="#E5E7EB")
    fig.update_xaxes(gridcolor="#F3F4F6")
    st.plotly_chart(fig, use_container_width=True)


def render_beta_path(beta_path: pd.DataFrame) -> None:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=beta_path["horizon"],
            y=beta_path["ci_high_bp"],
            mode="lines",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=beta_path["horizon"],
            y=beta_path["ci_low_bp"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(29, 53, 87, 0.14)",
            hoverinfo="skip",
            name="95% CI",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=beta_path["horizon"],
            y=beta_path["beta_bp"],
            mode="lines+markers",
            line={"color": "#1D3557", "width": 3},
            marker={"size": 8, "color": "#1D3557"},
            name="β (bp / 1σ)",
            customdata=np.column_stack([beta_path["pvalue"]]),
            hovertemplate="Day +%{x}<br>β=%{y:.1f} bp / 1σ<br>p=%{customdata[0]:.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_width=1, line_color="#6B7280")
    fig.update_layout(
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis_title="Day",
        yaxis_title="β (bp / 1σ)",
        height=420,
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend_title="路径",
    )
    fig.update_xaxes(dtick=1, gridcolor="#F3F4F6")
    fig.update_yaxes(gridcolor="#E5E7EB")
    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    setup_page()
    st.title(f"🌽 {APP_TITLE}")
    st.warning(APP_WARNING)

    try:
        bundle = load_monitor_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    history = bundle["history"]
    direction = bundle["direction"]
    period = bundle["period"]
    beta_path = bundle["beta_path"]
    warnings_text = bundle["warnings_text"]

    st.caption(
        f"历史样本覆盖 {history['report_date'].min():%Y-%m-%d} 到 {history['report_date'].max():%Y-%m-%d}；"
        f" 页面启动只读取 `output/` 预计算结果，点击按钮才访问 USDA。"
    )

    button_col, meta_col = st.columns([1.2, 2.2])
    with button_col:
        fetch_clicked = st.button("抓取最新WASDE", type="primary", use_container_width=True)
    with meta_col:
        st.caption("每次点击只抓最近一期报告，不会全量重跑历史回测。")

    if fetch_clicked:
        with st.spinner("正在抓取USDA网站..."):
            try:
                latest_snapshot = fetch_latest_corn_wasde_snapshot()
                latest_snapshot["source_label"] = "USDA 实时抓取"
                st.session_state["latest_snapshot"] = latest_snapshot
                st.session_state["latest_fetch_error"] = ""
            except Exception as exc:
                st.session_state["latest_fetch_error"] = str(exc)

    error_message = st.session_state.get("latest_fetch_error", "")
    if error_message:
        st.error(f"抓取失败: {error_message}")
        st.warning("请手动检查 USDA WASDE 发布页或网络可达性。")

    current_snapshot = st.session_state.get("latest_snapshot")
    if current_snapshot is None:
        current_snapshot = snapshot_from_history_row(history.iloc[-1])
    snapshot_metrics = compute_snapshot_metrics(current_snapshot, history)
    render_latest_card(snapshot_metrics)

    st.markdown("## 历史参考卡片")
    render_reference_cards(direction, period)

    st.markdown("## 历史 Surprise 时间线")
    render_surprise_timeline(history, snapshot_metrics if current_snapshot.get("source_label") == "USDA 实时抓取" else None)

    st.markdown("## 逐日 CAR 路径")
    render_beta_path(beta_path)

    if warnings_text:
        with st.expander("历史构建 WARNING / 运行说明"):
            st.code(warnings_text)


if __name__ == "__main__":
    main()
