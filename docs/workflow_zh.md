# 已验证的完整阶段流程

本流程将已审计的真实 Aeolus UTC 记录连接到合并后的分层双图网络。它完成“数据准备 → 检查 → 冻结训练词表/图 → 构造小时历史桶 → 匹配样本 → 训练与消融 → 恢复最佳模型 → 导出指标/预测”。

当前运行范围是 2022 年一月开发窗口，目的是确认整个研究组件可以联通；2023 和 2024 尚未完整准备，不能称为项目的最终跨年实验。

## 一条命令运行

在仓库根目录，已有 2022 原始 CSV、机场元数据和审计文件时：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-workflow.txt
.venv/bin/python -u scripts/run_workflow.py --epochs 3
```

如果虚拟环境已经配置好，直接运行最后一行。该命令默认执行全部测试和全部八种模型。完整重扫 2022 并重新生成 UTC 窗口可加 `--refresh-data`。只调试部分模型可用：

```sh
.venv/bin/python -u scripts/run_workflow.py --epochs 3 --models full no_graph mlp catboost
```

重新运行会替换本阶段同名缓存、模型和报告；不会删除原始 CSV，也不会自动提交或上传 Git。

## 输入及前置条件

- data/raw/flight_with_weather_2022.csv：完整 2022 CSV。
- data/metadata/openflights_airports.dat：IANA 时区与坐标映射。
- reports/time_anomalies.json：已审计的 12 条异常源行号。
- data/processed/history_2022_jan.jsonl：UTC 归一化后的两周上下文；缺失时流程自动从完整 CSV 生成。

全年重复审计是耗时较长的独立数据准备步骤，结果已保存在 reports/duplicate_audit_2022.json。首次换数据源时需重新执行，不应将现有审计报告应用到另一个 CSV。

## 流程做了什么

1. 用 pytest 运行本地历史测试和远端 GNN 的因果、图、前后向、训练测试。失败即停止。
2. 检查跨时区计划日期边界及异常行排除情况。
3. 将审计过的 UTC 秒转换为新网络使用的 UTC 分钟；从 IANA 时区恢复当地计划时刻。此入口绕过远端 CSV loader 的近似 DST/经度规则。
4. 训练运营日期为 1 月 3–9 日，验证为 1 月 10–13 日；训练目标的实际到达必须早于最早验证 cutoff。
5. 只用训练记录构造机场/航司/cell 词表和双图，冻结后用于验证。未知实体造成的目标剔除会在报告中计数。
6. 使用完整两周上下文构造共同时间轴，所有模型共享同一批目标行及历史桶。验证期已发生事件可更新历史，不更新权重。
7. 运行 full、airport_only、airline_only、flat_cell、no_graph、stpn_airport、mlp、catboost，并保留中位数/均值常数对照。
8. 神经模型恢复验证 MAE 最佳的 checkpoint，再计算指标和导出预测；保存源行 ID 以便逐航班配对核查。
9. 自动重算保存预测的指标，并重新加载每个模型核对预测；失败即停止，结果写入 reports/workflow_validation.json。

## 已统一与尚未统一的设置

本阶段训练标签不裁剪，所有模型使用相同原始分钟标签；神经模型与 CatBoost 均使用平方误差目标，并按开发集 MAE 选择模型。神经模型固定三轮、单个种子、小隐藏层，只用于端到端运行验证。

远端预处理代码对历史延误输入仍有 [-60, 360] 裁剪，各模型读取同一套经过该处理的历史。神经网络读六个历史小时桶，表格基线读取其汇总；时间桶上界可能早于精确 cutoff。这与原先精确 cutoff 的 1/3/6 小时滚动摘要实验不同，因此两个报告的指标不能直接当作公平模型对照。

当前保留远端网络设计，不声称所有消融在参数量、读出路径或信息量上已完全公平。正式研究需要进一步审查这些控制。

## 输出

- reports/workflow_january.md：本阶段简表。
- reports/workflow_january.json：设置、版本、源数据哈希、样本数、图规模、指标及限制。
- data/processed/integrated_january/：词表、双图、训练/验证快照、checkpoint、训练曲线、逐航班预测。
- 先前 reports/baselines_january.md：独立的三种子滚动摘要实验，继续保留。

大数据和 checkpoint 不进入 Git。代码、配置、文档和小型指标报告可以上传。

## 阶段完成与项目完成的区别

该流程完成说明审计数据与模型已经连接，并能实际训练、评估和保存结果。它不说明新模型优于基线，也不替代多季节和最终 2024 留出测试。接下来应统一正式时间处理入口、扩展多季节、核查消融公平性，并最后冻结实验设置后评估 2024。

本次实际运行结果：全部网络均可完成训练与 checkpoint 恢复，但完整模型没有优于常数预测，也没有优于无图对照。三轮单种子结果只证明流程可运行，不能支持新增图结构有效的结论。
