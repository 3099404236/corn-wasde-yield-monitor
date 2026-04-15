from __future__ import annotations

try:
    from .config import OUTPUT_DIR
    from .drift_analysis import run_drift_analysis
    from .stage1_event_study import run_stage1
    from .stage23_predictive_tests import run_stage23
    from .utils import WARNINGS, save_warnings
except ImportError:
    from config import OUTPUT_DIR
    from drift_analysis import run_drift_analysis
    from stage1_event_study import run_stage1
    from stage23_predictive_tests import run_stage23
    from utils import WARNINGS, save_warnings


def write_summary() -> None:
    lines = [
        "# Corn WASDE / Remote Sensing Research Run",
        "",
        "- `stage1_wasde_release_catalog.csv`: 月度报告发布日期与 xls 链接",
        "- `stage1_wasde_monthly.csv`: 提取后的玉米产量/单产/库存历史",
        "- `stage1_event_panel.csv`: 事件窗口异常收益面板",
        "- `stage1_regression_summary.csv`: surprise 对 CAR 的主回归",
        "- `stage1_grouped_summary.csv`: 分组检验汇总",
        "- `stage2_summary.csv`: 遥感/气候预测 WASDE surprise 的回归与 OOS 指标",
        "- `stage3_summary.csv`: 遥感/气候直接预测价格的回归结果",
        "- `drift_daily_beta_path.csv`: yield surprise 后续漂移的逐日 CAR beta 路径",
        "- `drift_incremental_ar.csv`: yield surprise 的逐日增量 AR 回归",
        "- `drift_leave_one_out.csv`: `CAR[0,+5]` 的 leave-one-out 稳健性",
        "- `drift_by_surprise_size.csv`: 大/小 surprise 的 signed CAR 路径与均值",
        "- `drift_by_direction.csv`: 正/负 yield surprise 的 signed CAR 路径与均值",
        "- `drift_by_period.csv`: 负 yield surprise 在 2013-2018 / 2019-2024 的 signed CAR 与增量 AR",
        "- `drift_interpretation.md`: 六项真实性检验的综合判断",
        "",
    ]
    if WARNINGS:
        lines.append("## WARNING")
        lines.append("")
        lines.extend([f"- {item}" for item in WARNINGS])
    (OUTPUT_DIR / "summary_judgement.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    stage1 = run_stage1()
    run_stage23(stage1.wasde_monthly, stage1.price_daily)
    run_drift_analysis()
    save_warnings(OUTPUT_DIR / "warnings.log")
    write_summary()


if __name__ == "__main__":
    main()
