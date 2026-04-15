# 阶段一结论

WASDE 样本 2013-01-11 至 2024-12-10，事件样本 139 个。

## 关键回归

- `CAR[0,0] ~ std_production_surprise`：beta=-16.4 bp, p=0.2926
- `CAR[-1,+1] ~ std_production_surprise`：beta=-0.1 bp, p=0.9982
- `CAR[0,+5] ~ std_production_surprise`：beta=-58.5 bp, p=0.2085
- `CAR[-5,-1] ~ std_production_surprise`：beta=0.5 bp, p=0.9833

## 解释

- 若 `CAR[0,0]` 或 `CAR[-1,+1]` 对产量 surprise 显著为负，说明 USDA 新增供给信息会压低价格。
- 若 `CAR[-5,-1]` 已显著，说明报告前存在定价漂移；这不等于内幕信息，但说明公开渠道信息可能已被部分吸收。
- 本实现使用日收盘价，无法分离报告发布时间前后的盘中跳变；因此这是保守版事件研究。

## WARNING

- 2013-10 未在 Cornell/ESMIS 过滤页面中匹配到 xls 版本，样本跳过
- 2019-01 未在 Cornell/ESMIS 过滤页面中匹配到 xls 版本，样本跳过
- Yahoo ZC=F 价格获取失败 (HTTPSConnectionPool(host='query1.finance.yahoo.com', port=443): Max retries exceeded with url: /v8/finance/chart/ZC=F?period1=1349222400&period2=1737244800&interval=1d&includeAdjustedClose=true (Caused by NameResolutionError("<urllib3.connection.HTTPSConnection object at 0x73cf004d7770>: Failed to resolve 'query1.finance.yahoo.com' ([Errno -2] Name or service not known)")))
- Sina 玉米价格获取失败 (HTTPSConnectionPool(host='stock2.finance.sina.com.cn', port=443): Max retries exceeded with url: /futures/api/jsonp.php/var%20_S2026_4_14=/GlobalFuturesService.getGlobalFuturesDailyKLine?symbol=C&_=2026_4_14&source=web (Caused by NameResolutionError("<urllib3.connection.HTTPSConnection object at 0x73ceffc26990>: Failed to resolve 'stock2.finance.sina.com.cn' ([Errno -2] Name or service not known)")))
- Corn 价格在线拉取失败，改用本地缓存 stage1_corn_price_daily.csv