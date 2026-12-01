# Flight delay prediction with airport + airline context

项目当前工作、结果与剩余事项见 [项目阶段工作说明](reports/project_status.md)。

当前执行方案以团队提供的 spotlight 为准：在计划起飞前一小时预测到达延误分钟数，评估机场与航司近期运行上下文的贡献。proposal.tex 保留旧方案，尚未同步为回归任务。

## 已实现

- 2022 年完整原始 CSV 下载与流式概况扫描。
- 机场 IANA 时区映射，UTC 事件时间重建与一致性检查。
- 连续两周、覆盖源文件中全部航司和机场的历史窗口；前两天用于预热。
- 起终点各自的 carrier–airport 状态，以及同机场其他航司、同航司其他机场的历史摘要。
- 1/3/6 小时内已观测起飞/到达次数、平均延误、观测掩码，以及逾期未起飞数量。
- 截止时间、分组、夏令时测试与线性回归流程验证。

## 复现

Python 3.9+，预处理和历史特征只使用标准库。线性模型另需 numpy、pandas、scikit-learn。

```sh
python3 scripts/prepare_history.py data/raw/flight_with_weather_2022.csv
python3 scripts/build_history_features.py data/processed/history_2022_jan.jsonl
python3 -m unittest discover -s tests -v
python3 scripts/pilot_regression.py
```

数据和中间特征通过 .gitignore 排除；核查报告保留在 reports/。数据获取入口和时间假设见 reports/spotlight_progress.md。原先的 sample_audit 与 data_readiness 是旧 proposal 阶段核查；其中二分类目标不再作为主任务。

## 当前基线与审计

依赖固定在 requirements.txt；本轮 NumPy 2.0.2 在本机产生矩阵运算警告，已切换到虚拟环境内的 1.26.4 并重新训练，运行时将 RuntimeWarning 当作错误。

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/audit_duplicates.py --database data/processed/duplicate_audit_fresh.sqlite
.venv/bin/python scripts/prepare_history.py data/raw/flight_with_weather_2022.csv
.venv/bin/python scripts/audit_window.py
.venv/bin/python scripts/build_history_features.py data/processed/history_2022_jan.jsonl
.venv/bin/python scripts/verify_history.py
.venv/bin/python -W error::RuntimeWarning scripts/run_baselines.py
.venv/bin/python scripts/summarize_baselines.py
.venv/bin/python -W error::RuntimeWarning scripts/validate_baselines.py
```

重复审计需要一个尚不存在的 SQLite 路径，避免混合不同扫描的数据。它会扫描全年原始 CSV，并记录当前 normalize 规则下窗口内的异常。

完整结果见 reports/baselines_january.md。CatBoost 与 one-hot MLP 均有五组匹配输入、三个随机种子；验证集用于早停，是开发结果。模型与逐航班预测保存在 data/processed/baselines/。
