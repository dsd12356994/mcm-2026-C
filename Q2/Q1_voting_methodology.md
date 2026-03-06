## 问题1（投票方法比较：Rank-merge vs. Percent-merge）方法说明

对应代码：`q1_voting_method_comparison.py`  
输入数据：`fan_vote_estimates.csv`（来自第一问的观众票数/占比估计 + 每周评委占比）

---

### 1. 我使用了哪些“模型”

本方案由三类模块构成：

- **规则/赛制计算模块**：Rank-merge 与 Percent-merge 的周级合并与淘汰规则
- **统计检验与一致性度量模块**：Jaccard、Kappa、McNemar、Spearman/Kendall
- **后续周次表现预测（插补）模块**：采用 **方案A：层级增长曲线模型（随机截距 + 随机斜率）**，用于补齐选手在真实淘汰后的后续周次表现，从而支持“反事实整季模拟”

- **Percent（百分比合并法，S3–S27）**  
  **综合百分比（保留版本）**：`total_percent = judge_share + fan_share`（代码列名 `percent_sum`），**越高越好**  
  （为保证表格清晰，文档与代码中不再保留“加权版”百分比。）

- **Rank（排名合并法，S1、S2、S28–S34）**  
  `total_rank = judge_rank + vote_rank`（这里 `vote_rank` 对应 `fan_share` 的名次），**越低越好**。

- **淘汰预测（按赛季分段的 Bottom‑k 规则）**  
  - **S1、S2、S28–S34（rank 合并）**：淘汰为 `total_rank` **最高的 \(k\)** 人（因为越低越好）  
- **S3–S27（percent 合并）**：淘汰为 `total_percent` **最低的 \(k\)** 人（因为越高越好）  
  - **\(k\)** 由数据中当周真实淘汰人数推断（见第 3 节）

- **一致性与差异评估（统计指标/检验）**  
  - **Spearman / Kendall**：比较两种方法给出的“赛季累计名次”的一致性  
  - **Jaccard**：比较两种方法在“当周预测淘汰集合”上的一致性  
  - **Cohen’s Kappa**：把“是否被预测淘汰”视为二分类标签，评价一致性（超越简单准确率）  
  - **McNemar**：对“配对二分类结果”做显著性检验，判断两方法在淘汰判定上是否存在系统性差异

---

### 2. 数据预处理与归一化（你要求的“必需项”）

你的 `fan_vote_estimates.csv` 已经提供了（周级、已归一化）：

- `judge_share`：当周评委得分占比（组内归一化后）  
- `fan_share`：当周观众票数占比（组内归一化后）

因此在“观察到的周级对比”里，可直接使用 share 作为已归一化输入。

但为了进行“反事实整季模拟”（选手若未被真实淘汰，需要其后续周次表现），还需要引入：
- `processed_data.csv` 中的 `week*_total_score`（评委总分，宽表）
- `fan_vote_estimates.csv` 中的 `fan_votes`（观众票数估计）

并通过增长曲线模型对缺失周次进行预测/插补，再在每周对仍在赛选手做归一化得到 \(\hat{judge\_share},\hat{fan\_share}\)。

---

### 3. 关键规则与数学公式

#### 3.1 Percent（百分比合并法）：综合百分比（保留版本）

对任意赛季 \(s\)、周次 \(t\)、选手 \(i\)，定义：

- 评委占比：\(J_{s,t,i}\)（即 `judge_share`）
- 观众占比：\(F_{s,t,i}\)（即 `fan_share`）
- （本版本不再引入额外权重参数）

综合百分比定义为：

\[
S^{(pct,sum)}_{s,t,i} = J_{s,t,i} + F_{s,t,i}
\]

选择只保留该版本的理由：
- **清晰性**：表格/文字只出现一个 `total_percent` 指标，读者不需要理解额外参数。
- **一致性**：`judge_share` 与 `fan_share` 本身已是同一周内的归一化占比，直接相加就是最自然的“百分比合并”。
- **避免无效冗余**：在权重固定（例如 0.5/0.5）时，加权版与基础版仅差一个常数倍，排序与淘汰集合完全相同；保留两者会让结果表重复而不增信息。

#### 3.2 Rank（排名合并法）：名次合并（越低越好）

在同一周的参赛人数为 \(n_{s,t}\)。

1) 先对占比排序得到名次（1 为最好）：

\[
r^{(J)}_{s,t,i} = \text{rank\_desc}(J_{s,t,i}),\quad
r^{(F)}_{s,t,i} = \text{rank\_desc}(F_{s,t,i})
\]

（实现里使用 `pandas.rank`，默认 ties 用 `average`，可通过 `--tie-method` 修改。）

2) 名次合并得到总名次得分（越低越好）：

\[
\text{total\_rank}_{s,t,i} = r^{(J)}_{s,t,i} + r^{(F)}_{s,t,i}
\]

> 说明：代码里仍保留了“名次 \(\rightarrow\) 积分（越高越好）”的 `ranking_points` 作为**辅助指标/次级排序**，但赛季分段规则下的 Rank 合并主指标是 `total_rank`。

#### 3.3 每周淘汰人数 \(k\) 的推断（赛制规则的“弱形式”）

数据提供 `eliminated_this_week`（True/False）。我对每个赛季-周次统计：

\[
k_{s,t} = \sum_i \mathbf{1}(\text{eliminated\_this\_week}_{s,t,i} = 1)
\]

但在很多赛季的最后一周（决赛/总决赛），数据往往会把多名决赛选手都标为 True（因为他们最终也“结束比赛”）。  
因此我做了一个保守处理：

- 若 \(t\) 是该赛季最后一周，则视为“决赛周”，令 \(k_{s,t}=0\)，**不做淘汰预测**。

#### 3.4 Bottom‑k 淘汰规则

在非决赛周（按赛季分段）：

- **Rank 合并赛季（S1、S2、S28–S34）**：`total_rank` 越低越好 ⇒ **淘汰 `total_rank` 最大的 \(k_{s,t}\) 人**
- **Percent 合并赛季（S3–S27）**：`total_percent`（代码列名 `percent_sum`）越高越好 ⇒ **淘汰 `total_percent` 最小的 \(k_{s,t}\) 人**

为减少“完全相等”导致的随机翻转，我在排序时加入了确定性的**次级排序（tiebreaker）**（并最终以名字保证确定性）。当前代码的次级参考为：

- **Rank 合并（主键 `total_rank`，越低越好）**：`judge_rank`、`fan_rank`、`percent_sum`、`judge_share`、`fan_share`
- **Percent 合并（主键 `percent_sum`，越高越好）**：`judge_share`、`fan_share`、`total_rank`、`judge_rank`、`fan_rank`

---

### 4. 评价指标与统计检验（公式 + 解释）

#### 4.1 赛季累计名次与冠军

本问题有两种“赛季层面”的口径（代码也分别输出）：

- **观察到的周级对比（Observed-week）**：仍然只在数据真实出现的周次上累加（可复现、无额外假设）
- **反事实整季模拟（Simulation）**：使用增长曲线模型补齐后续周次表现，再按赛制逐周淘汰，得到完整淘汰顺序与最终冠军

**Observed-week** 的累计口径为：对每个选手在其**实际出现过的周次**累加主指标，得到赛季累计：

\[
C^{(pct)}_{s,i}=\sum_t \text{total\_percent}_{s,t,i},\quad
C^{(rank)}_{s,i}=\sum_t \text{total\_rank}_{s,t,i}
\]

然后在赛季内分别得到两种方法的赛季累计名次：

\[
R^{(pct)}_{s,i}=\text{rank\_desc}(C^{(pct)}_{s,i}),\quad
R^{(rank)}_{s,i}=\text{rank\_asc}(C^{(rank)}_{s,i})
\]

冠军定义为累计名次为 1 的选手。并记录“冠军是否一致”。

**Simulation** 口径下，冠军与最终名次来自“逐周淘汰直到决赛周”的模拟结果（更贴近题目要求的反事实讨论）。

#### 4.2 Spearman / Kendall：两方法排名相关性

对同一赛季的选手集合，计算：

- Spearman 相关：\(\rho_s = \text{Spearman}(R^{(rank)}_s, R^{(pct)}_s)\)
- Kendall tau：\(\tau_s = \text{Kendall}(R^{(rank)}_s, R^{(pct)}_s)\)

它们衡量“两个排序的一致程度”，越接近 1 越一致。

#### 4.3 淘汰集合一致性：Jaccard

对某周的两方法预测淘汰集合 \(A_{s,t}\)（rank）与 \(B_{s,t}\)（pct）：

\[
J(A_{s,t},B_{s,t})=\frac{|A_{s,t}\cap B_{s,t}|}{|A_{s,t}\cup B_{s,t}|}
\]

并同时计算与真实淘汰集合的 Jaccard，用于描述“与真实一致度”。

#### 4.4 Cohen’s Kappa：二分类一致性

把每个（赛季, 周次, 选手）样本的“是否被预测淘汰”视为二分类标签：

- \(Y^{(rank)}\in\{0,1\}\)
- \(Y^{(pct)}\in\{0,1\}\)
- 以及真实 \(Y^{(actual)}\)

Kappa 定义为：

\[
\kappa=\frac{p_o-p_e}{1-p_e}
\]

- \(p_o\)：观察到的一致率（两标签相同的比例）  
- \(p_e\)：按边际分布推算的随机一致率  

解释：比起直接看准确率，Kappa 能更公平地处理“类别极不平衡”（每周淘汰人数远小于未淘汰人数）的情况。

#### 4.5 McNemar：配对二分类差异显著性检验

对两种方法在同一批样本上的预测结果，构造 2×2 表中不一致的两格：

- \(b\)：方法1=1、方法2=0 的个数  
- \(c\)：方法1=0、方法2=1 的个数

连续性校正版本的统计量：

\[
\chi^2=\frac{(|b-c|-1)^2}{b+c}
\]

并用 \(\chi^2(1)\) 分布计算 \(p\) 值，判断两方法是否存在显著差异。

---

### 5. 整体逻辑流程（从输入到输出）

1) 读取 `fan_vote_estimates.csv`（含 `judge_share`/`fan_share`/`fan_votes`）与 `processed_data.csv`（含 `week*_total_score`）  
2) 按（season, week）统计真实淘汰人数 \(k_{s,t}\)，并把赛季最后一周设为决赛周 \(k=0\)  
3) **Observed-week 对比**：直接在每周真实参赛者上计算 `percent_sum` 与 `total_rank`，并用 Bottom‑k 给出两法周级淘汰对比  
4) **增长曲线插补（方案A）**：对每一季分别拟合
   - `fan_votes` 的层级增长曲线（预测各选手各周观众“强度”）
   - `judge_total_score` 的层级增长曲线（预测各选手各周评委“强度”）
   然后在每周对仍在赛选手做归一化得到 \(\hat{judge\_share},\hat{fan\_share}\)  
5) **Simulation 反事实整季**：在预测的 \(\hat{judge\_share},\hat{fan\_share}\) 上，分别用 Rank-merge 与 Percent-merge 逐周淘汰直到决赛周，得到完整淘汰顺序与冠军  
6) 输出：
   - Observed-week：`week_comparison_observed.csv`、`season_summary_observed.csv`、`global_stats_observed.txt` + 对应图  
   - Simulation：`week_simulation.csv`、`season_summary_simulation.csv`、`global_stats_simulation.txt` + 对应图

---

### 6. 关键限制（为什么我这样做）

由于你的数据是“真实赛季进程记录”，选手被真实淘汰后通常**缺少后续周次的评委占比与观众占比**。  
因此在不引入额外假设（如“用平均值补齐后续周数据”或“用模型预测后续表现”）的前提下，无法严格模拟“如果换投票规则，后续每周参赛阵容如何变化”的反事实淘汰路径。

所以本脚本将比较聚焦于两类“稳健、可复现”的结论：

- **同一周、同一批选手**下，两方法对淘汰集合/名次的差异与一致性  
- 在“仅用实际出现周次累加”的意义下，两方法的赛季累计名次相关性与冠军一致性

