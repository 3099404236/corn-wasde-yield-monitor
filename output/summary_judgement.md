# Corn WASDE / Remote Sensing Research Run

- `stage1_wasde_release_catalog.csv`: 月度报告发布日期与 xls 链接
- `stage1_wasde_monthly.csv`: 提取后的玉米产量/单产/库存历史
- `stage1_event_panel.csv`: 事件窗口异常收益面板
- `stage1_regression_summary.csv`: surprise 对 CAR 的主回归
- `stage1_grouped_summary.csv`: 分组检验汇总
- `stage2_summary.csv`: 遥感/气候预测 WASDE surprise 的回归与 OOS 指标
- `stage3_summary.csv`: 遥感/气候直接预测价格的回归结果
- `drift_daily_beta_path.csv`: yield surprise 后续漂移的逐日 CAR beta 路径
- `drift_incremental_ar.csv`: yield surprise 的逐日增量 AR 回归
- `drift_leave_one_out.csv`: `CAR[0,+5]` 的 leave-one-out 稳健性
- `drift_by_surprise_size.csv`: 大/小 surprise 的 signed CAR 路径与均值
- `drift_by_direction.csv`: 正/负 yield surprise 的 signed CAR 路径与均值
- `drift_by_period.csv`: 负 yield surprise 在 2013-2018 / 2019-2024 的 signed CAR 与增量 AR
- `drift_interpretation.md`: 六项真实性检验的综合判断

## WARNING

- 2013-10 未在 Cornell/ESMIS 过滤页面中匹配到 xls 版本，样本跳过
- 2019-01 未在 Cornell/ESMIS 过滤页面中匹配到 xls 版本，样本跳过
- Yahoo ZC=F 价格获取失败 (HTTPSConnectionPool(host='query1.finance.yahoo.com', port=443): Max retries exceeded with url: /v8/finance/chart/ZC=F?period1=1349222400&period2=1737244800&interval=1d&includeAdjustedClose=true (Caused by NameResolutionError("<urllib3.connection.HTTPSConnection object at 0x73cf004d7770>: Failed to resolve 'query1.finance.yahoo.com' ([Errno -2] Name or service not known)")))
- Sina 玉米价格获取失败 (HTTPSConnectionPool(host='stock2.finance.sina.com.cn', port=443): Max retries exceeded with url: /futures/api/jsonp.php/var%20_S2026_4_14=/GlobalFuturesService.getGlobalFuturesDailyKLine?symbol=C&_=2026_4_14&source=web (Caused by NameResolutionError("<urllib3.connection.HTTPSConnection object at 0x73ceffc26990>: Failed to resolve 'stock2.finance.sina.com.cn' ([Errno -2] Name or service not known)")))
- Corn 价格在线拉取失败，改用本地缓存 stage1_corn_price_daily.csv
- 未发现 data/manual/remote_sensing_predictors.csv；阶段二/三跳过，已写入模板文件