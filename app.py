from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:
    from .config import OUTPUT_DIR
    from .stage1_event_study import fetch_corn_prices, fetch_latest_corn_wasde_snapshot
except ImportError:
    from config import OUTPUT_DIR
    from stage1_event_study import fetch_corn_prices, fetch_latest_corn_wasde_snapshot


APP_TITLE = "🌽 玉米WASDE报告追踪"
APP_WARNING = "信息工具，非交易信号。"
LATEST_SIGNAL_PATH = OUTPUT_DIR / "latest_signal.json"
VERIFICATION_LOG_PATH = OUTPUT_DIR / "verification_log.csv"
VERIFICATION_COLUMNS = [
    "report_date",
    "surprise_bu",
    "surprise_text",
    "direction_key",
    "direction_symbol",
    "days_elapsed",
    "current_return_pct",
    "display_move",
    "judgement",
    "report_close",
    "latest_close",
    "report_trade_date",
    "latest_trade_date",
]


def _require_output(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path.name}。请先在项目目录运行 `python main.py` 生成预计算输出。")
    return path


@st.cache_data(show_spinner=False)
def load_history() -> pd.DataFrame:
    history = pd.read_csv(
        _require_output(OUTPUT_DIR / "stage1_event_panel.csv"),
        parse_dates=["report_date", "event_trading_date"],
    )
    return history.sort_values("report_date").reset_index(drop=True)


def empty_verification_log() -> pd.DataFrame:
    return pd.DataFrame(columns=VERIFICATION_COLUMNS)


def normalize_verification_log(log: pd.DataFrame) -> pd.DataFrame:
    frame = log.copy()
    for col in VERIFICATION_COLUMNS:
        if col not in frame.columns:
            frame[col] = np.nan

    for col in ["report_date", "report_trade_date", "latest_trade_date"]:
        frame[col] = pd.to_datetime(frame[col], errors="coerce")

    for col in ["surprise_bu", "days_elapsed", "current_return_pct", "report_close", "latest_close"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    for col in ["surprise_text", "direction_key", "direction_symbol", "display_move", "judgement"]:
        frame[col] = frame[col].where(frame[col].notna(), "")

    return frame[VERIFICATION_COLUMNS]


def load_verification_log() -> pd.DataFrame:
    if not VERIFICATION_LOG_PATH.exists():
        return empty_verification_log()
    log = pd.read_csv(
        VERIFICATION_LOG_PATH,
        parse_dates=["report_date", "report_trade_date", "latest_trade_date"],
    )
    log = normalize_verification_log(log)
    return log.sort_values("report_date", ascending=False).reset_index(drop=True)


def save_verification_log(log: pd.DataFrame) -> None:
    log = normalize_verification_log(log)
    if not log.empty:
        log = log.sort_values("report_date", ascending=False).reset_index(drop=True)
    VERIFICATION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(VERIFICATION_LOG_PATH, index=False, encoding="utf-8-sig")


def load_latest_signal() -> dict[str, object] | None:
    if not LATEST_SIGNAL_PATH.exists():
        return None
    try:
        payload = json.loads(LATEST_SIGNAL_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
    return normalize_signal(payload)


def save_latest_signal(signal: dict[str, object]) -> None:
    payload = dict(signal)
    for key in ["report_date", "report_month"]:
        if key in payload and payload[key] is not None:
            payload[key] = pd.Timestamp(payload[key]).strftime("%Y-%m-%d")
    LATEST_SIGNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    LATEST_SIGNAL_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_signal(signal: dict[str, object] | None) -> dict[str, object] | None:
    if signal is None:
        return None
    out = dict(signal)
    if "report_date" in out and out["report_date"] is not None:
        out["report_date"] = pd.Timestamp(out["report_date"])
    if "report_month" in out and out["report_month"] is not None:
        out["report_month"] = pd.Timestamp(out["report_month"])
    return out


def format_pct(value: float) -> str:
    return f"{value:+.2f}%"


def magnitude_label(std_surprise: float) -> str:
    abs_std = abs(std_surprise) if not pd.isna(std_surprise) else np.nan
    if pd.isna(abs_std) or abs_std < 0.5:
        return "偏小"
    if abs_std < 1.5:
        return "中等"
    return "偏大"


def compute_snapshot_metrics(snapshot: dict[str, object], history: pd.DataFrame) -> dict[str, object]:
    hist_surprise = pd.to_numeric(history["yield_surprise"], errors="coerce").dropna()
    hist_std = float(hist_surprise.std(ddof=0)) if len(hist_surprise) > 1 else np.nan
    raw_surprise = float(snapshot["yield_surprise"])
    std_surprise = snapshot.get("std_yield_surprise")
    if std_surprise is None or pd.isna(std_surprise):
        std_surprise = raw_surprise / hist_std if hist_std and not np.isnan(hist_std) else np.nan
    std_surprise = float(std_surprise) if std_surprise is not None else np.nan

    if raw_surprise < 0:
        direction_key = "negative"
        headline = "📉 本月单产下调了"
    elif raw_surprise > 0:
        direction_key = "positive"
        headline = "📈 本月单产上调了"
    else:
        direction_key = "neutral"
        headline = "➡️ 本月单产没变"

    return {
        **snapshot,
        "report_date": pd.Timestamp(snapshot["report_date"]),
        "yield_prev": float(snapshot["yield_prev"]),
        "yield_curr": float(snapshot["yield_curr"]),
        "yield_surprise": raw_surprise,
        "std_surprise": std_surprise,
        "std_yield_surprise": std_surprise,
        "size_label": magnitude_label(std_surprise),
        "direction_key": direction_key,
        "headline": headline,
        "source_label": snapshot.get("source_label", "实时抓取"),
    }


def build_history_summary(history: pd.DataFrame) -> dict[str, dict[str, float]]:
    def summarize(group: pd.DataFrame) -> dict[str, float]:
        count = len(group)
        up_count = int((group["car_0_p5"] > 0).sum()) if count else 0
        return {
            "count": count,
            "avg_move_pct": float(group["car_0_p5"].mean() * 100) if count else 0.0,
            "up_count": up_count,
            "up_rate": float(up_count / count) if count else np.nan,
        }

    return {
        "negative": summarize(history.loc[history["yield_surprise"] < 0]),
        "positive": summarize(history.loc[history["yield_surprise"] > 0]),
        "neutral": summarize(history.loc[history["yield_surprise"] == 0]),
    }


def setup_page() -> None:
    st.set_page_config(page_title="玉米WASDE报告追踪", page_icon="🌽", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 980px;}
        .stButton > button {
            border-radius: 999px;
            min-height: 3.1rem;
            font-size: 1rem;
            font-weight: 700;
        }
        .panel {
            border-radius: 24px;
            padding: 1.3rem 1.45rem;
            margin-top: 1rem;
            border: 1px solid rgba(17, 24, 39, 0.08);
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
        }
        .panel.green {
            background: linear-gradient(135deg, #e5f6e8 0%, #d6efdc 100%);
            color: #0f5132;
        }
        .panel.gray {
            background: linear-gradient(135deg, #f3f4f6 0%, #e5e7eb 100%);
            color: #374151;
        }
        .panel.red {
            background: linear-gradient(135deg, #fde8ea 0%, #f9d2d7 100%);
            color: #8a1c2e;
        }
        .panel-title {
            font-size: 1.95rem;
            font-weight: 800;
            line-height: 1.25;
            margin-bottom: 0.85rem;
        }
        .panel-line {
            font-size: 1.1rem;
            line-height: 1.75;
            margin: 0.15rem 0;
        }
        .panel-big {
            font-size: 1.2rem;
            font-weight: 700;
            margin: 0.45rem 0 0.65rem 0;
        }
        .panel-tip {
            font-size: 1.05rem;
            font-weight: 700;
            margin-top: 0.75rem;
        }
        .table-title {
            font-size: 1.05rem;
            font-weight: 700;
            margin-top: 1.5rem;
            margin-bottom: 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_signal_card(signal: dict[str, object], summary: dict[str, dict[str, float]]) -> None:
    prev_yield = signal["yield_prev"]
    curr_yield = signal["yield_curr"]
    surprise = signal["yield_surprise"]

    if signal["direction_key"] == "negative":
        hist = summary["negative"]
        html = f"""
        <div class="panel green">
            <div class="panel-title">{signal['headline']}</div>
            <div class="panel-line">上月: <strong>{prev_yield:.1f}</strong>　本月: <strong>{curr_yield:.1f}</strong></div>
            <div class="panel-big">下调幅度: <strong>{surprise:+.1f} 蒲式耳/英亩（{signal['size_label']}）</strong></div>
            <div class="panel-line">历史规律：这种情况出现过 <strong>{hist['count']}</strong> 次，之后5天玉米平均涨了 <strong>{hist['avg_move_pct']:.1f}%</strong>。</div>
            <div class="panel-line"><strong>{hist['count']}</strong> 次里有 <strong>{hist['up_count']}</strong> 次确实涨了（<strong>{hist['up_rate']:.0%}</strong>）。</div>
            <div class="panel-tip">👉 过5天再来点下面的按钮看看这次应验没有</div>
        </div>
        """
    elif signal["direction_key"] == "positive":
        hist = summary["positive"]
        html = f"""
        <div class="panel gray">
            <div class="panel-title">{signal['headline']}</div>
            <div class="panel-line">上月: <strong>{prev_yield:.1f}</strong>　本月: <strong>{curr_yield:.1f}</strong></div>
            <div class="panel-big">上调幅度: <strong>{surprise:+.1f} 蒲式耳/英亩（{signal['size_label']}）</strong></div>
            <div class="panel-line">历史规律：这种情况出现过 <strong>{hist['count']}</strong> 次，之后5天没有明显的价格规律。</div>
            <div class="panel-line">单产上调的消息市场通常当天就消化完了。</div>
            <div class="panel-tip">👉 这次大概率没什么后续，但可以过几天验证</div>
        </div>
        """
    else:
        html = f"""
        <div class="panel gray">
            <div class="panel-title">{signal['headline']}</div>
            <div class="panel-line">上月: <strong>{prev_yield:.1f}</strong>　本月: <strong>{curr_yield:.1f}</strong></div>
            <div class="panel-big">没有新信息，不用关注。</div>
        </div>
        """
    st.markdown(html, unsafe_allow_html=True)


def get_active_signal() -> dict[str, object] | None:
    signal = st.session_state.get("latest_signal")
    if signal is not None:
        return normalize_signal(signal)
    signal = load_latest_signal()
    if signal is not None:
        st.session_state["latest_signal"] = signal
    return signal


def persist_active_signal(signal: dict[str, object]) -> None:
    st.session_state["latest_signal"] = signal
    save_latest_signal(signal)


def fetch_latest_signal(history: pd.DataFrame) -> dict[str, object]:
    snapshot = fetch_latest_corn_wasde_snapshot()
    snapshot["source_label"] = "USDA 实时抓取"
    return compute_snapshot_metrics(snapshot, history)


def fetch_validation_result(signal: dict[str, object]) -> dict[str, object]:
    report_date = pd.Timestamp(signal["report_date"]).normalize()
    today = pd.Timestamp.today().normalize()
    prices = fetch_corn_prices(report_date - pd.Timedelta(days=10), today)
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    prices = prices.dropna(subset=["date", "close"]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if prices.empty:
        raise RuntimeError("没有拿到玉米期货价格，暂时无法验证。")

    price_dates = prices["date"].to_numpy(dtype="datetime64[ns]")
    start_idx = int(np.searchsorted(price_dates, np.datetime64(report_date), side="left"))
    if start_idx >= len(prices):
        raise RuntimeError("报告日之后没有可用收盘价。")

    start_row = prices.iloc[start_idx]
    end_row = prices.iloc[-1]
    start_close = float(start_row["close"])
    end_close = float(end_row["close"])
    if start_close <= 0:
        raise RuntimeError("报告日收盘价异常，无法计算变动。")

    return {
        "report_trade_date": pd.Timestamp(start_row["date"]),
        "latest_trade_date": pd.Timestamp(end_row["date"]),
        "report_close": start_close,
        "latest_close": end_close,
        "days_elapsed": int((pd.Timestamp(end_row["date"]) - report_date).days),
        "current_return_pct": (end_close / start_close - 1.0) * 100,
    }


def compare_negative_result(current_return_pct: float, history_avg_pct: float) -> str:
    if current_return_pct <= 0:
        return "和历史规律不一致"
    diff = current_return_pct - history_avg_pct
    if abs(diff) <= 0.8:
        return "基本吻合"
    if diff > 0:
        return "比历史平均更强"
    return "比历史平均偏弱"


def compare_positive_result(current_return_pct: float) -> str:
    if abs(current_return_pct) <= 1.5:
        return "符合“没有明显规律”的预期"
    return "这次波动偏大，但历史上单产上调后本就不稳定"


def build_verification_record(signal: dict[str, object], validation: dict[str, object]) -> dict[str, object]:
    current_return_pct = float(validation["current_return_pct"])
    if signal["direction_key"] == "negative":
        judgement = "✅" if current_return_pct > 0 else "❌"
    elif signal["direction_key"] == "positive":
        judgement = "—"
    else:
        judgement = "—"

    return {
        "report_date": pd.Timestamp(signal["report_date"]),
        "surprise_bu": float(signal["yield_surprise"]),
        "surprise_text": f"{signal['yield_surprise']:+.1f}",
        "direction_key": signal["direction_key"],
        "direction_symbol": "↓" if signal["direction_key"] == "negative" else "↑" if signal["direction_key"] == "positive" else "→",
        "days_elapsed": int(validation["days_elapsed"]),
        "current_return_pct": current_return_pct,
        "display_move": f"{format_pct(current_return_pct)}（第{int(validation['days_elapsed'])}天）",
        "judgement": judgement,
        "report_close": float(validation["report_close"]),
        "latest_close": float(validation["latest_close"]),
        "report_trade_date": pd.Timestamp(validation["report_trade_date"]),
        "latest_trade_date": pd.Timestamp(validation["latest_trade_date"]),
    }


def upsert_verification_log(log: pd.DataFrame, record: dict[str, object]) -> pd.DataFrame:
    frame = normalize_verification_log(log)
    if not frame.empty:
        same_report = frame["report_date"].dt.normalize() == pd.Timestamp(record["report_date"]).normalize()
        frame = frame.loc[~same_report].copy()
    frame = pd.concat([pd.DataFrame([record]), frame], ignore_index=True)
    frame = normalize_verification_log(frame)
    return frame.sort_values("report_date", ascending=False).reset_index(drop=True)


def summarize_verification_log(log: pd.DataFrame) -> dict[str, float]:
    log = normalize_verification_log(log)
    if log.empty:
        return {"total": 0, "hit_count": 0, "miss_count": 0, "win_rate": np.nan}
    judged = log.loc[(log["direction_key"] == "negative") & (log["judgement"].isin(["✅", "❌"]))].copy()
    hit_count = int((judged["judgement"] == "✅").sum())
    miss_count = int((judged["judgement"] == "❌").sum())
    total = len(log)
    win_rate = float(hit_count / len(judged)) if len(judged) else np.nan
    return {"total": total, "hit_count": hit_count, "miss_count": miss_count, "win_rate": win_rate}


def render_verification_card(
    signal: dict[str, object],
    record: dict[str, object],
    summary: dict[str, dict[str, float]],
    verification_stats: dict[str, float],
) -> None:
    days_elapsed = int(record["days_elapsed"])
    current_return_pct = float(record["current_return_pct"])
    report_close = float(record["report_close"])
    latest_close = float(record["latest_close"])

    if signal["direction_key"] == "negative":
        tone = "green" if record["judgement"] == "✅" else "red"
        history_avg = summary["negative"]["avg_move_pct"]
        compare_text = compare_negative_result(current_return_pct, history_avg)
        html = f"""
        <div class="panel {tone}">
            <div class="panel-title">验证结果（距报告发布已过{days_elapsed}天）</div>
            <div class="panel-line">报告日收盘价: <strong>{report_close:.1f}</strong></div>
            <div class="panel-line">今天收盘价: <strong>{latest_close:.1f}</strong></div>
            <div class="panel-big">变动: <strong>{format_pct(current_return_pct)} {record['judgement']}</strong></div>
            <div class="panel-line">历史平均: <strong>{history_avg:+.2f}%</strong></div>
            <div class="panel-line">本次 vs 历史: <strong>{compare_text}</strong></div>
            <div class="panel-line">📊 这是第 <strong>{verification_stats['total']}</strong> 次验证，累计验证记录：应验 <strong>{verification_stats['hit_count']}</strong> 次，未应验 <strong>{verification_stats['miss_count']}</strong> 次，胜率 <strong>{verification_stats['win_rate']:.0%}</strong></div>
        </div>
        """
    elif signal["direction_key"] == "positive":
        html = f"""
        <div class="panel gray">
            <div class="panel-title">验证结果（距报告发布已过{days_elapsed}天）</div>
            <div class="panel-line">报告日收盘价: <strong>{report_close:.1f}</strong></div>
            <div class="panel-line">今天收盘价: <strong>{latest_close:.1f}</strong></div>
            <div class="panel-big">变动: <strong>{format_pct(current_return_pct)}</strong></div>
            <div class="panel-line">历史规律：单产上调后没有稳定模式。</div>
            <div class="panel-line">本次结果：<strong>{compare_positive_result(current_return_pct)}</strong></div>
        </div>
        """
    else:
        html = f"""
        <div class="panel gray">
            <div class="panel-title">验证结果（距报告发布已过{days_elapsed}天）</div>
            <div class="panel-line">报告日收盘价: <strong>{report_close:.1f}</strong></div>
            <div class="panel-line">今天收盘价: <strong>{latest_close:.1f}</strong></div>
            <div class="panel-big">变动: <strong>{format_pct(current_return_pct)}</strong></div>
            <div class="panel-line">上次单产没变，这次不做判断。</div>
        </div>
        """
    st.markdown(html, unsafe_allow_html=True)


def format_verification_table(log: pd.DataFrame) -> pd.DataFrame:
    log = normalize_verification_log(log)
    if log.empty:
        return pd.DataFrame(columns=["报告日", "单产变化", "方向", "到今天变动", "应验？"])
    table = log.copy().sort_values("report_date", ascending=False)
    return pd.DataFrame(
        {
            "报告日": table["report_date"].dt.strftime("%Y-%m-%d").fillna(""),
            "单产变化": table["surprise_text"].map(lambda x: f"{x} 蒲式耳/英亩"),
            "方向": table["direction_symbol"],
            "到今天变动": table["display_move"],
            "应验？": table["judgement"],
        }
    )


def main() -> None:
    setup_page()
    st.title(APP_TITLE)

    try:
        history = load_history()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    summary = build_history_summary(history)
    verification_log = load_verification_log()

    col1, col2 = st.columns(2)
    if col1.button("报告出了，看看这次怎样", type="primary", use_container_width=True):
        with st.spinner("正在抓取最新WASDE..."):
            try:
                latest_signal = fetch_latest_signal(history)
                persist_active_signal(latest_signal)
                st.session_state["latest_fetch_error"] = ""
            except Exception as exc:
                st.session_state["latest_fetch_error"] = str(exc)

    if col2.button("过了几天了，验证一下", use_container_width=True):
        active_signal = get_active_signal()
        if active_signal is None:
            st.warning("请先点上面的按钮获取最新报告。")
        else:
            with st.spinner("正在抓玉米期货价格..."):
                try:
                    validation = fetch_validation_result(active_signal)
                    record = build_verification_record(active_signal, validation)
                    verification_log = upsert_verification_log(verification_log, record)
                    try:
                        save_verification_log(verification_log)
                    except Exception as exc:
                        st.warning(f"验证记录暂时只保存在当前会话里：{exc}")
                    st.session_state["last_verification"] = record
                    st.session_state["verification_error"] = ""
                except Exception as exc:
                    st.session_state["verification_error"] = str(exc)

    fetch_error = st.session_state.get("latest_fetch_error", "")
    if fetch_error:
        st.error(f"抓取失败：{fetch_error}")

    verification_error = st.session_state.get("verification_error", "")
    if verification_error:
        st.error(f"验证失败：{verification_error}")

    active_signal = get_active_signal()
    if active_signal is not None:
        render_signal_card(active_signal, summary)

    last_verification = st.session_state.get("last_verification")
    if last_verification is None and not verification_log.empty and active_signal is not None:
        latest_row = verification_log.iloc[0].to_dict()
        last_verification = {
            **latest_row,
            "report_date": pd.Timestamp(latest_row["report_date"]),
            "report_trade_date": pd.Timestamp(latest_row["report_trade_date"]),
            "latest_trade_date": pd.Timestamp(latest_row["latest_trade_date"]),
        }
    should_render_verification = False
    if last_verification is not None and active_signal is not None:
        should_render_verification = (
            pd.Timestamp(last_verification["report_date"]).normalize()
            == pd.Timestamp(active_signal["report_date"]).normalize()
        )
    if should_render_verification:
        verification_stats = summarize_verification_log(verification_log)
        render_verification_card({"direction_key": last_verification["direction_key"]}, last_verification, summary, verification_stats)

    st.markdown('<div class="table-title">历史验证记录</div>', unsafe_allow_html=True)
    table = format_verification_table(verification_log)
    if table.empty:
        st.caption("还没有验证记录。")
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)

    st.caption(f"{APP_WARNING} 验证记录默认写在当前应用的本地文件里，应用重启后可能会丢失。")


if __name__ == "__main__":
    main()
