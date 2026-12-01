"""Summarize development ablations without presenting them as held-out results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
r=json.loads(Path('reports/baselines_january.json').read_text())
df=pd.DataFrame(r['results'])
assert len(df)==32,'Expected 2 constants + 2 families x 5 configs x 3 seeds'
summary=df[df.family!='constant'].groupby(['family','config'])[['mae','rmse']].agg(['mean','std'])
lines=['# CatBoost / MLP 一月开发集基线', '',
       '**这是开发集实验，不是最终跨年测试；同一验证集用于早停选择。**', '',
       f"训练 {r['train_rows']:,} 条，验证 {r['validation_rows']:,} 条。训练运营日期 1 月 3–9 日，验证 1 月 10–13 日。训练标签必须早于最早验证截止时刻，未截断极端延误或负延误。", '',
       '两类模型都运行 534、535、536 三个随机种子。下表为均值 ± 样本标准差，单位为分钟；随机种子差异不代表跨日期泛化置信区间。', '',
       '|模型|输入|MAE|RMSE|','|---|---|---:|---:|']
labels={'A_base':'A 基础属性','B_own':'B + 自身历史','C_airport':'C + 同机场其他航司','D_airline':'D + 同航司其他机场','E_both':'E + 两类上下文'}
for _,x in df[df.family=='constant'].iterrows():
    lines.append(f"|常数|训练{x['config']}|{x.mae:.3f}|{x.rmse:.3f}|")
for (family,config),row in summary.iterrows():
    lines.append('|%s|%s|%.3f ± %.3f|%.3f ± %.3f|'%(family,labels[config],row[('mae','mean')],row[('mae','std')],row[('rmse','mean')],row[('rmse','std')]))
lines+=['','## 匹配种子的上下文增益','','以下差值为扩展模型减 B（自身历史），负数表示误差下降。','','|模型|比较|ΔMAE|ΔRMSE|RMSE 改善种子数|','|---|---|---:|---:|---:|']
for family in ('CatBoost','MLP'):
    subset=df[df.family==family]
    b=subset[subset.config=='B_own'].set_index('seed')
    for config in ('C_airport','D_airline','E_both'):
        e=subset[subset.config==config].set_index('seed')
        delta=e[['mae','rmse']]-b[['mae','rmse']]
        lines.append('|%s|%s − B|%.3f|%.3f|%d/3|'%(family,config[0],delta.mae.mean(),delta.rmse.mean(),sum(delta.rmse<0)))
lines += ['', '## 结果解释', '', '加入两类上下文应与 B 自身历史对照比较，不能只和 A 基础属性比较。常数预测若优于模型，则当前数据不足以支持模型已经实用有效。', '']
median = df[(df.family=='constant') & (df.config=='median')].iloc[0]
if all(summary[('mae','mean')] > median.mae) and all(summary[('rmse','mean')] > median.rmse):
    lines += ['本轮所有模型组合的种子均值，在 MAE 和 RMSE 上都未超过训练中位数常数预测。上下文相对 B 的改善属于开发集上的有限证据；下一步应检查多季节分布及更长训练历史，而不是直接声称预测能力已优于简单基线。', '']
lines += ['基础 CatBoost 的三个种子均在第一棵树取得最佳验证 RMSE，MLP 多数组合也在很早的 epoch 最佳。当前短窗口下的分布变化和早停行为应在扩展数据后重新检验。', '']
lines+=['','## 实验设置与边界','',
        '- 相同目标航班、预测截止时刻和历史特征构造。天气不使用。输入不含实际起降时刻、目标延误、标签可用时间或行 ID。',
        '- 基础属性包含航司、起终点、航班号、航线、计划航程、计划起飞小时和星期。历史统计为 1/3/6 小时的已观测起降次数、平均延误、观测掩码及逾期数量。',
        '- CatBoost：平方误差目标，深度 6，学习率 0.05，最多 400 棵树，验证 RMSE 连续 40 轮不改善时停止。',
        '- MLP：one-hot 类别输入，隐藏层 64/32、ReLU、Adam、batch 512、学习率 0.001、alpha 0.01。训练目标标准化，输入缩放仅拟合训练集。最多 30 epochs，验证 RMSE 连续 6 epochs 不改善时停止，恢复最佳权重。此 MLP 尚未使用可训练机场/航司 embedding。',
        '- 模型权重只用训练目标更新；验证期已发生事件可滚动更新历史。类别词表及缩放参数仅来自训练集。',
        '- 两类模型按 RMSE 训练/早停；训练中位数常数对 MAE 是必要的对照，不能只比较有利指标。',
        '- 2022 年原始记录未发现完全重复或候选业务键冲突。窗口内 12 条时间不一致记录已排除。',
        '- 共同时区的计划日期覆盖已通过检查；上一年跨年极端延误造成的历史遗漏仍未知。取消/备降的上游处理与观测发布延迟也未解决。',
        '- 本轮参数固定，未做大规模调参；最终结论仍需多季节与 2022/2023/2024 跨年实验。', '',
        '训练期平均延误约 +14.11 分钟（中位数 −2），验证期约 −6.28 分钟（中位数 −12），详见 baseline_target_distribution.json。', '',
        '完整参数、版本、特征名单与每个种子结果见 baselines_january.json；预测和模型保存在 data/processed/baselines/（不纳入 Git）。', '']
lines += ['', '## 按验证日期检查', '', '|日期|航班数|目标平均延误|目标延误中位数|常数中位数 MAE|CatBoost E MAE|MLP E MAE|', '|---|---:|---:|---:|---:|---:|---:|']
pred = pd.read_csv('data/processed/baselines/validation_predictions.csv')
for day, group in pred.groupby('date'):
    y=group['target_arr_delay'].to_numpy()
    cb=np.mean([np.mean(np.abs(group[f'CatBoost_E_both_{seed}'].to_numpy()-y)) for seed in r['seeds']])
    mlp=np.mean([np.mean(np.abs(group[f'MLP_E_both_{seed}'].to_numpy()-y)) for seed in r['seeds']])
    lines.append('|%s|%d|%.2f|%.2f|%.2f|%.2f|%.2f|'%(day,len(y),y.mean(),np.median(y),np.mean(np.abs(group['median'].to_numpy()-y)),cb,mlp))
lines += ['', '按日检查仅描述这四个验证日期，不足以证明跨季节稳定性。', '']
Path('reports/baselines_january.md').write_text('\n'.join(lines))
print(summary.to_string())
