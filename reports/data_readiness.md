> 已被 spotlight 方案更新：主任务改为提前一小时预测到达延误分钟数，最新状态见 spotlight_progress.md。以下保留早期核查记录。

# 数据就绪核查（2026-11-30）

## 已核实的证据

- 官方论文：https://arxiv.org/html/2510.26616v2
- 官方仓库：https://github.com/Flnny/Delay-data
- 官方数据入口：https://www.kaggle.com/datasets/flnny123/mfddmulti-modal-flight-delay-dataset
- Kaggle 文件清单的第一页已保存至 data/metadata/kaggle-files.json。它包含全部九个年度表格 CSV；其他模态的列表尚未翻页读取。
- 2022、2023、2024 文件大小分别为 1,782,648,882、1,847,433,387、1,748,350,586 字节，合计约 5.38 GB（十进制）。尚未下载全年文件。
- 每年已读取前 2 MiB 并解析完整行，结果见 sample_audit.md / sample_audit.json。三个样本字段列表一致，均为 34 列。论文中的 22 个模型输入不等于原始 CSV 列数。
- 样本明显集中于少数航线，不能用于训练正式模型或估计总体分布。文件顺序不能当作时间顺序。

## 第一版字段决策

|字段|决策|理由或处理|
|---|---|---|
|FL_DATE|保留|时间划分并提取日历特征；显式解析日期|
|OP_CARRIER, OP_CARRIER_FL_NUM|保留|计划航司、航班号；按类别处理|
|ORIGIN, DEST|保留|机场身份；派生有向航线|
|CRS_DEP_TIME, CRS_ARR_TIME|保留|计划时刻；提取当地钟点，不先假设跨机场时间戳属于同一时区|
|CRS_ELAPSED_TIME|保留|计划航程；不直接相减两机场当地时间计算航程|
|MONTH, DAY_OF_MONTH, DAY_OF_WEEK|校验后使用或从日期重建|避免与 FL_DATE 不一致及重复输入|
|O_LATITUDE, O_LONGITUDE, D_LATITUDE, D_LONGITUDE|保留|静态地理属性；检查机场坐标一致性|
|ORIGIN_INDEX, DEST_INDEX|不直接使用|基于训练期 IATA 自建映射并设置 unknown；避免依赖不明的全局编码|
|FLIGHTS|暂不使用|核实全量唯一值和语义；可能是常数|
|ARR_DELAY|仅作为标签|y = 1[ARR_DELAY > 15]，缺失或非有限值剔除并计数|
|DEP_TIME, DEP_DELAY, TAXI_OUT, WHEELS_OFF, WHEELS_ON, TAXI_IN, ARR_TIME, ACTUAL_ELAPSED_TIME, AIR_TIME|排除|不能保证在计划起飞前可用|
|O_TEMP, O_PRCP, O_WSPD, D_TEMP, D_PRCP, D_WSPD|暂时排除|未核实观测时间、预报发布时间和匹配逻辑；不能把事后实测当预测前可用天气|

## 清洗及评估约定

1. 先按 FL_DATE 划分训练 2022、验证 2023、测试 2024，再拟合编码、填补、缩放、聚类和图。
2. 不执行官方 data_pro.py 中对 ARR_DELAY 的 1%–99% 裁剪；严重延误也是分类任务的一部分。该脚本对输入表整体拟合编码和缩放，不能直接照搬到我们的跨年评估。
3. 标签阈值沿用 proposal 的严格 >15，不擅自改为 >=15。
4. 34 个字段中没有 CANCELLED 或 DIVERTED。不能据此断言没有取消、备降航班，也不能确认上游是否已删掉或填补这些记录。当前任务范围暂定为有有效到达延误标签的记录，取消和备降的上游处理仍待核实。
5. 全量扫描时分别报告完全重复记录和候选业务键重复（日期、航司、航班号、起终点、计划起飞时刻）；业务键冲突需检查，不能直接删除。
6. 当前没有测得全年行数、总体延误率、缺失率、路线频次或 N×d；不得将论文统计或前缀样本代替最终实验统计。

## 下一阶段的具体执行

先完整下载 2022 年原始 CSV，以分块方式扫描全量：按月行数、有效标签比例、缺失值、候选重复键、机场和航线频次。根据内存和计算资源确定样本规模。

若需要缩小数据，按年/月对全体航线采用固定种子的可复现抽样，保留跨季节覆盖；不要只取文件头。稀疏度分组的计数口径（全训练年频次还是训练子集频次）必须固定并在报告中声明。

之后用相同规则处理 2023 和 2024，再生成最终数据概况与模型输入表。标签只用于清洗和评估，不用于挑选效果更好的测试子集。

## 复现

无第三方依赖：

```sh
python3 scripts/audit_sample.py
```

小样本来源使用 HTTP Range bytes=0-2097151，URL 模板：

```text
https://www.kaggle.com/api/v1/datasets/download/flnny123/mfddmulti-modal-flight-delay-dataset?fileName=Aeolus%2FFlight_Tab%2Fflight_with_weather_YEAR.csv
```

原始前缀与去掉不完整末行的 CSV 均保存在 data/sample/，SHA-256 见 JSON 报告。官方参考脚本仅作为证据保存在 data/metadata/，没有运行它们。
