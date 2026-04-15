# 阶段二/三说明

- 阶段二固定使用 `t-1` 月 predictors 预测 `t` 月 WASDE production surprise。
- 阶段三默认使用 `signal_date` 对齐未来 20 个交易日收益；若未提供，则退化为 `date`。
- NDVI/气象原始抓取未在当前脚本内硬编码，原因是实际可用日期和空间聚合口径必须由研究者先固定，否则容易引入前视偏差。

- 阶段二当前未运行：缺少 `data/manual/remote_sensing_predictors.csv` 或样本不足。

- 阶段三当前未运行：缺少足够的 predictors/control/signal_date 样本。

## WARNING

- 2013-10 未在 Cornell/ESMIS 过滤页面中匹配到 xls 版本，样本跳过
- 2019-01 未在 Cornell/ESMIS 过滤页面中匹配到 xls 版本，样本跳过
- Yahoo ZC=F 价格获取失败 (HTTPSConnectionPool(host='query1.finance.yahoo.com', port=443): Max retries exceeded with url: /v8/finance/chart/ZC=F?period1=1349222400&period2=1737244800&interval=1d&includeAdjustedClose=true (Caused by NameResolutionError("<urllib3.connection.HTTPSConnection object at 0x73cf004d7770>: Failed to resolve 'query1.finance.yahoo.com' ([Errno -2] Name or service not known)")))
- Sina 玉米价格获取失败 (HTTPSConnectionPool(host='stock2.finance.sina.com.cn', port=443): Max retries exceeded with url: /futures/api/jsonp.php/var%20_S2026_4_14=/GlobalFuturesService.getGlobalFuturesDailyKLine?symbol=C&_=2026_4_14&source=web (Caused by NameResolutionError("<urllib3.connection.HTTPSConnection object at 0x73ceffc26990>: Failed to resolve 'stock2.finance.sina.com.cn' ([Errno -2] Name or service not known)")))
- Corn 价格在线拉取失败，改用本地缓存 stage1_corn_price_daily.csv
- 未发现 data/manual/remote_sensing_predictors.csv；阶段二/三跳过，已写入模板文件