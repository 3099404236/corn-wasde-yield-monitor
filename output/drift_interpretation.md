# WASDE Yield Surprise 漂移真实性检验

- 阶段一基线事件样本：139 个；可做方向交易的非零 yield surprise 事件：71 个。
- 检验一 `CAR[0,+10]` 的有效样本：139 个。

## 检验一：逐日 CAR 路径

- `β_0=-29.0 bp`, p=0.090；`β_5=-99.7 bp`, p=0.026；`β_10=-78.2 bp`, p=0.116。
- 观察重点：`β_0 -> β_5` 平滑增加，`β_10` 没有继续扩大这一效应。

## 检验二：逐日增量 AR

- `AR[+1]`: beta=16.2 bp, p=0.538
- `AR[+2]`: beta=-24.6 bp, p=0.030
- `AR[+3]`: beta=-51.8 bp, p=0.040

## 检验三：Leave-One-Out

- 全样本 `CAR[0,+5]` beta=-99.7 bp, p=0.026。
- 去掉单个事件后 `p>0.10` 的次数：0。
- 影响最大的5个事件：
- 2013-05-10 (2013-05)：Δbeta=-74.1 bp, leave-one-out p=0.048
- 2021-05-12 (2021-05)：Δbeta=20.7 bp, leave-one-out p=0.016
- 2023-05-12 (2023-05)：Δbeta=15.2 bp, leave-one-out p=0.025
- 2020-05-12 (2020-05)：Δbeta=-13.3 bp, leave-one-out p=0.029
- 2016-08-12 (2016-08)：Δbeta=-10.3 bp, leave-one-out p=0.026

## 检验四：大/小 Surprise

- Large abs surprise: signed `CAR[0,+5]` mean=175.7 bp, p=0.060
- Small abs surprise: signed `CAR[0,+5]` mean=113.2 bp, p=0.110

## 检验五：方向分组

- Positive yield surprise: signed `CAR[0,+5]` mean=52.4 bp, p=0.565
- Negative yield surprise: signed `CAR[0,+5]` mean=234.7 bp, p=0.000

## 检验五b：负 Yield Surprise 时间分半

- 2013-2018 negative: signed `CAR[0,+5]` mean=252.0 bp, p=0.007
- 2019-2024 negative: signed `CAR[0,+5]` mean=218.4 bp, p=0.026
- 增量 AR：
- 2013-2018 negative, `AR[+0]`: mean=44.8 bp, p=0.314
- 2013-2018 negative, `AR[+1]`: mean=-41.5 bp, p=0.370
- 2013-2018 negative, `AR[+2]`: mean=112.5 bp, p=0.000
- 2013-2018 negative, `AR[+3]`: mean=73.1 bp, p=0.102
- 2013-2018 negative, `AR[+4]`: mean=22.3 bp, p=0.495
- 2013-2018 negative, `AR[+5]`: mean=40.8 bp, p=0.250
- 2019-2024 negative, `AR[+0]`: mean=100.9 bp, p=0.038
- 2019-2024 negative, `AR[+1]`: mean=20.1 bp, p=0.702
- 2019-2024 negative, `AR[+2]`: mean=57.7 bp, p=0.253
- 2019-2024 negative, `AR[+3]`: mean=-72.1 bp, p=0.482
- 2019-2024 negative, `AR[+4]`: mean=66.1 bp, p=0.110
- 2019-2024 negative, `AR[+5]`: mean=45.8 bp, p=0.173
- 两个半样本的 `CAR[0,+5]` 都显著为正，后半段没有衰减到接近零；但增量 AR 的落点不同，说明模式仍不算平滑。

## 检验六：交易模拟

- 未进入交易模拟。原因：
- AR[+1] 到 AR[+3] 没有形成同向且至少边际显著的后续扩散

## WARNING

- 2013-10 未在 Cornell/ESMIS 过滤页面中匹配到 xls 版本，样本跳过
- 2019-01 未在 Cornell/ESMIS 过滤页面中匹配到 xls 版本，样本跳过
- Yahoo ZC=F 价格获取失败 (HTTPSConnectionPool(host='query1.finance.yahoo.com', port=443): Max retries exceeded with url: /v8/finance/chart/ZC=F?period1=1349222400&period2=1737244800&interval=1d&includeAdjustedClose=true (Caused by NameResolutionError("<urllib3.connection.HTTPSConnection object at 0x73cf004d7770>: Failed to resolve 'query1.finance.yahoo.com' ([Errno -2] Name or service not known)")))
- Sina 玉米价格获取失败 (HTTPSConnectionPool(host='stock2.finance.sina.com.cn', port=443): Max retries exceeded with url: /futures/api/jsonp.php/var%20_S2026_4_14=/GlobalFuturesService.getGlobalFuturesDailyKLine?symbol=C&_=2026_4_14&source=web (Caused by NameResolutionError("<urllib3.connection.HTTPSConnection object at 0x73ceffc26990>: Failed to resolve 'stock2.finance.sina.com.cn' ([Errno -2] Name or service not known)")))
- Corn 价格在线拉取失败，改用本地缓存 stage1_corn_price_daily.csv
- 未发现 data/manual/remote_sensing_predictors.csv；阶段二/三跳过，已写入模板文件