# 玉米期货 / WASDE / 遥感预测研究

预计算历史输出：

```bash
cd /home/czf/dasanxia/market/corn_wasde_remote_sensing
python main.py
```

启动 Streamlit 监控面板：

```bash
cd /home/czf/dasanxia/market/corn_wasde_remote_sensing
streamlit run app.py
```

输出：

- `output/stage1_wasde_release_catalog.csv`
- `output/stage1_wasde_monthly.csv`
- `output/stage1_event_panel.csv`
- `output/stage1_regression_summary.csv`
- `output/stage1_grouped_summary.csv`
- `output/stage1_interpretation.md`
- `output/stage2_summary.csv`
- `output/stage2_oos_predictions.csv`
- `output/stage3_summary.csv`
- `output/drift_daily_beta_path.csv`
- `output/drift_daily_beta_path.png`
- `output/drift_incremental_ar.csv`
- `output/drift_incremental_ar.png`
- `output/drift_leave_one_out.csv`
- `output/drift_leave_one_out.png`
- `output/drift_by_surprise_size.csv`
- `output/drift_by_surprise_size.png`
- `output/drift_by_direction.csv`
- `output/drift_by_direction.png`
- `output/drift_by_period.csv`
- `output/drift_by_period.png`
- `output/drift_interpretation.md`
- `output/stage23_interpretation.md`
- `output/warnings.log`
- `app.py`
- `requirements.txt`

## 已实现内容

### 阶段一

- 通过 USDA ESMIS/Cornell `?date=YYYY-MM` 页面逐月抓取 WASDE 发布日期与 `xls` 链接。
- 直接解析 `Page 12` 的美国玉米表，提取：
  - `production`
  - `yield per harvested acre`
  - `ending stocks`
- 使用 `surprise_t = 本月估计 - 上月估计` 构造三类 surprise。
- 通过 Yahoo Finance chart API 的 `ZC=F` 获取日度价格；若失败则退化到新浪外盘玉米 `symbol=C`。
- 生成事件窗口：
  - `CAR[-5,-1]`
  - `CAR[-1,+1]`
  - `CAR[0,0]`
  - `CAR[0,+5]`
- 回归与分组：
  - surprise → CAR 主回归
  - 正/负 surprise 非对称性
  - 生长季（5-8月）vs 其他月份
  - 按 `abs(surprise)` 分桶

### 阶段二 / 三

- 阶段二、三现在走“研究者先定口径，再喂入面板”的模式。
- 脚本会自动写出模板文件：
  - [`data/manual/remote_sensing_predictors_template.csv`](/home/czf/dasanxia/market/corn_wasde_remote_sensing/data/manual/remote_sensing_predictors_template.csv)
- 你只需复制为 `remote_sensing_predictors.csv` 并填数，脚本就会：
  - 用 `t-1` 月 predictors 预测 `t` 月 WASDE production surprise
  - 跑 60 个月滚动样本外预测
  - 计算相对 AR(1) 与相对均值基准的 OOS R²
  - 用 `signal_date` 对齐未来 20 个交易日收益做阶段三回归

### Yield Drift 后续检验

- `main.py` 现在会在阶段一之后自动跑一组补充漂移检验：
  - `CAR[0,+N]` 的逐日 beta 路径，`N=0..10`
  - `AR[+N]` 的逐日增量回归，`N=0..5`
  - `CAR[0,+5]` 的 leave-one-out 稳健性
  - 大/小 surprise 的 signed CAR 路径
  - 正/负 yield surprise 的 signed CAR 路径
  - 负 yield surprise 在 `2013-2018` 与 `2019-2024` 的 signed CAR / 增量 AR 对比
- 交易模拟只会在前五项检验同时通过时才生成：
  - `output/drift_trading_simulation.csv`
  - `output/drift_trading_equity_curve.png`

### Streamlit 监控面板

- `app.py` 启动时只读取 `output/` 下的预计算 CSV，不会在线重跑全样本历史。
- 点击 `抓取最新WASDE` 按钮时，才会调用 `stage1_event_study.py` 中的单期抓取 helper：
  - 最近若干个月的 WASDE 发布页筛选
  - 最新一期 `xls` 下载
  - `Page 12` 玉米表解析
- 页面包含四块：
  - 最新报告速览卡
  - 正/负 surprise 历史参考卡
  - 历史 yield surprise 时间线
  - `CAR[0,+N]` beta 路径图
- 如果在线抓取失败，页面会用 `st.error` 明确报错，不会静默降级。

## Streamlit Cloud

部署步骤：

1. 把 `corn_wasde_remote_sensing/` 推到 GitHub。
2. 在 Streamlit Cloud 里选择仓库，并把入口指向 `corn_wasde_remote_sensing/app.py`。
3. 依赖文件使用 `corn_wasde_remote_sensing/requirements.txt`。
4. 首次部署前，建议先本地运行 `python main.py`，把 `output/` 下的预计算文件一并提交。

注意：

- 免费版存在休眠和冷启动，这不是代码问题。
- `app.py` 依赖 `output/stage1_event_panel.csv`、`output/drift_by_direction.csv`、`output/drift_by_period.csv`、`output/drift_daily_beta_path.csv`；缺任何一个都会提示先运行 `python main.py`。

## 模板字段

`remote_sensing_predictors.csv` 支持这些列：

- `date`: 观测月份月末。阶段二会自动把 `date + 1个月` 对齐到下一期 WASDE。
- `signal_date`: 该月信息真正对市场公开可得的日期。阶段三用它对齐未来 20 个交易日收益。可留空，留空则退化为 `date`。
- `ndvi_anomaly`
- `precip_anomaly`
- `temp_anomaly`
- `pdsi`
- `inventory_to_use`
- `basis`
- `notes`

## 方法约束

- 阶段一使用日收盘价，不是分钟级事件研究，所以 `CAR[0,0]` 是“报告日收盘相对前一交易日收盘”的保守近似。
- 阶段二/三不内嵌 NDVI 或 NOAA 原始抓取逻辑，原因是：
  - NDVI 合成日期与真正公开日期需要研究前固定；
  - 州权重、玉米带口径、缺失插补都会改变结果；
  - 若脚本擅自自动补全，容易形成后视优化。
- 所有在线抓取失败都会触发 `WARNING`，并优先尝试本地缓存。
