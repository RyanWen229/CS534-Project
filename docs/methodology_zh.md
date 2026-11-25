# 项目方法论详解（内部交流版）：基于分层双图时空网络的航班延误预测

> **对应英文文档**：`docs/methodology.md`、`docs/aeolus_dataset_guide.md`  
> **核心代码**：`src/flight_delay/models/hierarchical_gnn.py`、`src/flight_delay/data/graph_builder.py`、`src/flight_delay/data/preprocessing.py`

---

## 一、任务设定与严格防泄漏约束（对齐 Spotlight PDF）

1. **核心业务直觉**  
   一架航班最终是否到达延误，通常由两股力量共同驱动：
   - **机场侧（物理基础设施与空域）**：出发/到达机场本身的跑道拥堵、地面停飞令（GDP）、区域恶劣天气，以及邻近机场/繁忙航路传导过来的空域拥堵。
   - **航司侧（组织调度与机队流转）**：同一航空公司在不同机场之间的飞机周转（tail rotation）、机组衔接、枢纽瘫痪或系统故障。

2. **形式化预测任务**
   - **预测目标**：连续值回归——单班次航班的到达延误分钟数 $y_f = \text{ARR\_DELAY}_f \in \mathbb{R}$。
   - **预测截断时间（Prediction Cutoff）**：严格设定在**计划起飞前 1 小时**：
     $$t^{\text{cut}}_f = t^{\text{dep}}_f - 60\text{ min}.$$
   - **时间划分（按自然年严格时序切分）**：
     - 训练集：**2022 年**（约 670 万班次；所有词表、图结构、边权仅在 2022 年拟合后冻结）
     - 验证集（调参 & 早停）：**2023 年**（约 680 万班次）
     - 最终测试集：**2024 年所有可用日期**（完全留出，不做异常值剔除）
   - **评估指标**：主指标为 **MAE（分钟）** 与 **RMSE（分钟）**，辅以 P90 绝对误差、重度延误（`>15 min`）F1，以及**按周分块自助法（Weekly Block-Bootstrap）**计算的配对 95% 置信区间（保留同一周内极端天气/系统性事件的相关性）。

3. **我们在 Aeolus 数据集上排掉的 3 个关键泄漏坑**
   - **坑 1：本地时间 vs. UTC 跨时区错位**  
     Aeolus（源自美国 BTS）中的 `CRS_DEP_TIME`、`DEP_TIME`、`ARR_TIME` 均为**机场当地时间**。如果直接用美东（ATL）和美西（LAX）的本地时间比大小，会产生最高 3–6 小时的因果倒置（未来信息泄漏）。  
     **我们的处理**：在 `aeolus_schema.py` 中基于主要枢纽标准时区表 + 经度回退 + 美国夏令时规则，将所有时间戳统一转为 **UTC 纪元分钟**；同时用 `sched_dep_utc + DEP_DELAY` 和 `sched_arr_utc + ARR_DELAY` 反推实际起降 UTC 时间，彻底避免红眼航班/跨午夜延误的 `HHMM` 回绕 bug。
   - **坑 2：历史统计的时间边界**  
     我们将时间离散化为均匀 UTC 时间桶（默认 $\Delta = 60\text{ min}$）。若目标航班 $f$ 的截断时间 $t^{\text{cut}}_f$ 落在桶 $b$（即 $[b\Delta, (b+1)\Delta)$），模型**只允许读取严格早于 $b$ 的历史桶 $[b-K, \dots, b-1]$**（对应时间上限 $b\Delta \le t^{\text{cut}}_f$）。这在数学上保证了 100% 零未来泄漏（我们在 `tests/test_pipeline.py` 里专门写了“篡改未来延误验证历史特征比特级不变”的单元测试）。
   - **坑 3：逾期未起飞（Overdue Departures）的无泄漏构造**  
     Spotlight 里强调的“overdue departures”是非常强的实时拥堵信号：在截断时刻 $T_b$，某航班 $j$ 计划起飞时间 $\le T_b$，但实际起飞时间 $> T_b$（或取消/缺失）。此时我们**不能偷看它最终延误了多久**，但运营方**确实能观测到“它还没飞，且截至 $T_b$ 至少已经晚了 $T_b - t^{\text{sched\_dep}}_j$ 分钟”**。我们在 `preprocessing.py` 中用 $O(N)$ 向量化扫描精确构造了这一无泄漏特征。
   - **补充（天气特征开关）**：Aeolus 中的 Meteostat 天气按小时匹配，目的地天气可能隐含截断后的实际观测，因此默认 `use_weather: false` 保证绝对因果纯净，同时保留 `--use-weather` 作为可选消融实验。

---

## 二、深度回应导师质疑：为什么扁平 GNN 会丢失层级信息？

> **导师原话**：*"You're using nodes and GNNs, but seems to lose some of the hierarchical information as it was posed with airport and airline relations. It's not clear that GNN covers that."*

### 1. 初版 Spotlight 方案的盲区
在 Spotlight 初版草图中，节点是 **航司–机场单元（Carrier–Airport Cell）** $v = (c, a)$（例如 `Delta@ATL`、`United@ATL`、`Delta@ORD`），并定义了两类扁平连边：
- `same_airport`：同机场的不同航司两两相连；
- `same_airline`：同航司的不同机场两两相连。

如果直接在这种图上跑标准 GNN，会暴露三个结构性缺陷，恰好对应导师的质疑：
1. **层级关系塌缩（Part-of Hierarchy Lost）**：  
   民航运行天然是**三层嵌套结构**：`单班航班 (Flight)` $\subset$ `航司在某机场的运营单元 (Carrier–Airport Cell)` $\subset$ `{机场宏观实体 (Airport), 航司宏观实体 (Airline)}`。扁平 GNN 把“归属于同一个机场/航司”降格为无权全连接团（clique），模型里**根本没有显式的机场级父节点 $s_a(t)$ 和航司级父节点 $s_c(t)$**，无法把“整个机场的物理拥堵”和“整个航司的系统性紊乱”从局部单元中解耦出来。
2. **丢失外部机场邻域拓扑（我们想建的图 1）**：  
   `same_airport` 边只在**同一个机场内部**连不同航司，完全没有连接**不同机场之间**的邻域关系（比如 EWR/JFK/LGA 同区域天气波及、或 ORD $\to$ ATL 的主干航路传导）。而现有代表性机场图模型（如 STPN [Wu et al., 2024]、DST-GAT [Sun et al., 2022]）的核心恰恰在于机场间空间与航路传播。
3. **丢失航司内部的有向流量拓扑（我们想建的图 2）**：  
   `same_airline` 扁平团把 Delta 的所有站点一视同仁地连起来。但现实中，Delta 在小支线机场的延误对 ATL 枢纽几乎无影响，而从 Delta 主力上游站点高频流入 ATL 的航班流（承载飞机周转与机组衔接）才是延误传导的真正主干。

---

## 三、改进后的核心架构：`HierDualFlightNet`（三层分层双图时空网络）

结合异构/超图层级消息传递思想（R-GCN、HGT、AllSet）与多图时空延误预测文献（STPN、DST-GAT、SGDAN、Aeolus），我们设计了 **自底向上汇聚 $\to$ 宏观双图传播 $\to$ 自顶向下门控广播 $\to$ 航班级读出** 的完整五阶段架构：

```text
【Level 2：宏观实体层 & 两张业务图】
  机场父节点 s_a(t)  <====  图 1：机场邻域图 G_apt（有向入港航路流量 + 400km 地理近邻）
  航司父节点 s_c(t)  <====  图 2：航司流量图 G_flow（同航司跨机场有向航班流 (c,a') -> (c,a)）
         ▲  自底向上分层汇聚（流量先验 + 注意力）       │  自顶向下门控广播（可学习 Sigmoid 门控）
         │                                            ▼
【Level 1：中观运营单元层】
  航司–机场单元 z_{c,a}(t)  ───────────────────────▶  融合更新后状态 h_{c,a}(t)
  （共享时序编码器 GRU + 时间注意力，输入过去 K=6 小时 12 维因果特征 + 观测 mask）
                                                      │  提取出发/到达端状态 + 父节点状态
                                                      ▼
【Level 0：微观单航班预测层】
  [h_{c,o}, h_{c,d}, s̃_o, s̃_d, s_c, φ(T_f)]  ──▶  MLP  ──▶  预测 ARR_DELAY（分钟）
```

### 五个阶段的详细拆解

#### 阶段 1：Level 1 共享时序编码器（`SharedTemporalEncoder`）
- **输入**：每个活跃的 `(carrier, airport)` 单元在过去 $K=6$ 个时间桶内的 12 维严格因果特征：
  1. 已到达航班延误均值、标准差（`arr_delay_mean`, `arr_delay_std`）
  2. 已起飞航班延误均值、标准差（`dep_delay_mean`, `dep_delay_std`）
  3. $\log(1+\text{到达数})$、$\log(1+\text{起飞数})$、$\log(1+\text{计划起飞数})$
  4. $\log(1+\text{逾期未起飞数})$、平均已逾期分钟数（`overdue_mean_min`）
  5. 三维观测掩码（`mask_arr`, `mask_dep`, `mask_overdue`），让网络严格区分“延误为 0 分钟”和“该小时没有观测到航班”。
- **编码方式**：所有单元共享同一个 GRU（可选 1D-CNN）+ 时间步注意力池化，并拼接静态 `carrier_emb` 与 `airport_emb`，输出局部单元状态 $\mathbf{z}_{c,a}(b) \in \mathbb{R}^d$。

#### 阶段 2：Level 1 $\to$ Level 2 自底向上分层汇聚（`HierarchicalBottomUpPool`）
不通过扁平团做两两传递，而是将下层单元显式汇聚到上层两个父节点集合：
- **机场父节点** $\mathbf{s}_a(b)$：对机场 $a$ 下的所有航司单元 $\{z_{c,a}\}_{c \in \mathcal{C}(a)}$ 做**流量先验 + 注意力加权求和**（大基地航司权重自然更高，也能动态关注当前突发异常的航司）：
  $$\alpha^{\text{apt}}_{c \to a} = \text{softmax}_{c \in \mathcal{C}(a)}\!\left(\mathbf{q}_{\text{apt}}^\top \tanh(\mathbf{W}_{\text{apt}} \mathbf{z}_{c,a}) + \gamma_{\text{apt}} \log(1 + n_{c,a})\right).$$
  同时顺带算出**留一法同机场友商状态（Leave-One-Out Peer State）** $\mathbf{s}^{-c}_a(b)$，即“在机场 $a$ 除自己 $c$ 以外的其他航司汇总”，既精准对应 Spotlight 的 *Other carriers, same airport*，又避免了自身特征重复叠加。
- **航司父节点** $\mathbf{s}_c(b)$：同理，将航司 $c$ 在所有机场的单元 $\{z_{c,a}\}_{a \in \mathcal{A}(c)}$ 汇聚为航司全局健康状态 $\mathbf{s}_c(b)$。

#### 阶段 3：Level 2 宏观双图传播（`BatchedEdgeGATLayer`，纯 PyTorch 多头 GATv2）
两张图均**仅用 2022 训练集时刻表与经纬度构建（完全不用延误标签），并在 2023/2024 冻结**：
- **图 1：机场邻域图 $\mathcal{G}_{\text{apt}} = (\mathcal{A}, \mathcal{E}_{\text{apt}})$**
  - **建边规则**：若机场 $a'$ 是 $a$ 的 Top-15 入港航路来源，**或**两机场球面距离（Haversine）$\le 400\text{ km}$，则建立有向边 $a' \to a$。
  - **3 维边特征**：`[log1p(入港航路班次), exp(-距离/250km), 是否存在直飞航路]`。
  - **消息传递**：在机场父节点 $\mathbf{s}_a(b)$ 上运行带边特征的多头注意力 GATv2 + 残差层归一化，得到吸收了周边与上游机场传导信息的 $\tilde{\mathbf{s}}_a(b)$。
- **图 2：航司流量图 $\mathcal{G}_{\text{flow}} = (\mathcal{V}_{\text{cell}}, \mathcal{E}_{\text{flow}})$**
  - **建边规则**：对每个运营单元 $(c, a)$，保留同一航司 $c$ 飞入 $a$ 的 Top-12 上游来源站点，建立有向流边 $(c, a') \to (c, a)$。
  - **3 维边特征**：`[log1p(该航司 a'->a 班次), 该来源占航司 c 在 a 总入港量的比例, 平均计划航时]`。
  - **消息传递**：沿航司真实流向传播上游站点的运营压力，得到航司流消息 $\mathbf{m}^{\text{flow}}_{c,a}(b)$。

#### 阶段 4：Level 2 $\to$ Level 1 自顶向下门控广播（Top-Down Gated Fusion）
将上层信息广播回每个单元 $(c, a)$，拼出两路上下文：
- **机场层级上下文**：$\mathbf{u}^{\text{apt}}_{c,a} = \text{Proj}_{\text{apt}}([\mathbf{s}^{-c}_a(b),\; \tilde{\mathbf{s}}_a(b)])$（本地友商状态 + 邻域传播后的机场宏观状态）
- **航司层级上下文**：$\mathbf{u}^{\text{air}}_{c,a} = \text{Proj}_{\text{air}}([\mathbf{m}^{\text{flow}}_{c,a}(b),\; \mathbf{s}_c(b)])$（上游航司流传播 + 航司全局状态）

通过可学习的 Sigmoid 门控融合：
$$\mathbf{h}_{c,a}(b) = \text{LayerNorm}\!\left(\mathbf{z}_{c,a}(b) + \mathbf{g}^{\text{apt}}_{c,a} \odot \mathbf{u}^{\text{apt}}_{c,a} + \mathbf{g}^{\text{air}}_{c,a} \odot \mathbf{u}^{\text{air}}_{c,a}\right).$$
> **汇报亮点（可解释性）**：后续在 2024 测试集上可以抽样可视化门控权重 $\mathbf{g}^{\text{apt}}$ 与 $\mathbf{g}^{\text{air}}$——看模型在“局部暴风雪”日子里是否自动提高机场门控，而在“单一航司枢纽/IT 故障”日子里是否自动提高航司门控！

#### 阶段 5：Level 1 $\to$ Level 0 单航班预测读出
对截断桶 $b$ 中的目标航班 $f = (c, o, d, t^{\text{dep}}_f)$，直接索引拼出：
$$\hat{y}_f = \text{MLP}\!\left(\left[\mathbf{h}_{c,o}(b),\; \mathbf{h}_{c,d}(b),\; \tilde{\mathbf{s}}_o(b),\; \tilde{\mathbf{s}}_d(b),\; \mathbf{s}_c(b),\; \phi(T_f)\right]\right),$$
其中 $\phi(T_f)$ 包含目标航班的航司/起降机场 embedding、计划起降时间的周期 sin/cos 编码、星期、月份、计划航时和航线球面距离。  
**冷启动优雅回退**：如果 2023/2024 出现训练期从未见过的 `(carrier, airport)` 组合（`cell_id == -1`），系统自动回退读取该机场的宏观父节点状态 $\tilde{\mathbf{s}}_o(b)$ 或 $\tilde{\mathbf{s}}_d(b)$，不会崩溃也不丢信息。

---

## 四、受控消融与基线实验设计（怎么用数据说服导师）

所有模型共享**完全一致的 2022/2023/2024 切分、完全一致的 60 分钟截断、完全一致的测试航班集合**，通过 `scripts/train.py --model <name>` 一键切换：

| 实验编号 / 模型名 | 层级父节点 | 图 1 ($\mathcal{G}_{\text{apt}}$) | 图 2 ($\mathcal{G}_{\text{flow}}$) | 这个对比要回答的核心问题 |
| :--- | :---: | :---: | :---: | :--- |
| `catboost` | 否（30 维对齐历史汇总） | 否 | 否 | 强表格树模型基线：给足同样的历史统计，图神经网络是否还更强？ |
| `mlp` | 否（30 维对齐历史汇总） | 否 | 否 | 神经表格基线：排除“只是神经网络比树好”的干扰 |
| `stpn_airport` | 纯机场（无航司单元） | 是 | 否 | 代表 STPN / DST-GAT 类纯机场图模型：细分到航司–机场单元是否必要？ |
| `no_graph` | 否（仅单元时序 GRU） | 否 | 否 | 仅靠自身单元历史序列能到什么水平？ |
| `flat_cell` | 否（Spotlight 扁平团） | 否 | 否 | **直接回答导师质疑**：显式三层架构 + 外部双图，是否显著优于扁平 Cell GNN？ |
| `airport_only` | 仅机场层级 | 是 | 否 | Spotlight 消融：只保留机场侧上下文 |
| `airline_only` | 仅航司层级 | 否 | 是 | Spotlight 消融：只保留航司侧上下文 |
| `full` (`HierDualFlightNet`) | 机场 + 航司双层级 | 是 | 是 | 完整模型：检验两张图 + 分层汇聚是否存在互补增益 |

---

## 五、Google Colab GPU 为什么能高效跑完 670 万条/年？

如果按“每班航班建一张图”的朴素写法，2022 年 670 万班次需要 670 万次 GNN 前向传播，Colab 根本跑不动。

我们在 `dataset.py` 中采用了 **快照共享批处理（Snapshot-Shared Batching）**：
1. **按小时桶聚合**：一年只有 $365 \times 24 = 8{,}760$ 个小时快照；美国国内活跃的 `(carrier, airport)` 单元约 $1{,}200\text{–}1{,}800$ 个。
2. **极小内存占用**：整个 2022 年的三维张量 `(8760, ~1600, 12)` 存成 `float16` 只有约 **330 MB**（含 6 小时窗口切片按需拼接，内存毫无压力）。
3. **一次图传播服务上千航班**：每个 batch 采样 $B_{\text{snap}} = 24$ 个时间快照，**整张双图 GNN 只跑 24 次**，然后用向量化索引一次性为这 24 个小时内的 **1.5 万–3 万班航班**读出预测值！
4. **纯 PyTorch + AMP 混合精度**：不依赖 `torch_geometric` / `DGL`（彻底避开 Colab CUDA 版本冲突）。在免费版 Colab T4 上，**完整 2022 年一个 epoch 仅需约 25–45 秒**，15 个 epoch 约 8–11 分钟；L4/A100 上 2–5 分钟即可训完一个模型。

---

## 六、供团队内部讨论的几个开放决策点

在 Colab 跑通全量 2022–2024 数据后，团队可以重点讨论并决定以下细节：
1. **时间桶粒度**：默认 `bin_minutes=60`（速度快、每桶样本稳），是否值得在验证集上对比 `bin_minutes=30`（捕捉更细粒度的短时延误抬升）？
2. **损失函数选择**：默认使用 `HuberLoss(delta=15.0)`（对 15 分钟以内平滑拟合、对极端 5 小时延误线性抗噪），是否需要对比纯 `L1Loss`（直接优化 MAE）与 `MSELoss`（直接优化 RMSE）？
3. **分组误差分析（Final Report 亮点）**：除了总体 MAE/RMSE，建议在 2024 测试集上按**稀疏航线 vs. 热门航线**、**枢纽机场 vs. 支线机场**、**恶劣天气/高峰日 vs. 正常日**拆解 `full` 相对 `flat_cell` 和 `catboost` 的增益来源。
4. **天气消融**：主实验保持 `use_weather=false` 保证 100% 截断纯净，附录里补一组 `use_weather=true` 对比，既严谨又能回应读者对天气变量的疑问。
