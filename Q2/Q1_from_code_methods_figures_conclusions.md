## Q1：基于代码 `q1_voting_method_comparison.py` 的数学方法、逻辑流程、图表与结论

对应输出目录（本次运行示例）：`outputs_q1_growth/`

---

### 1. 任务目标（代码实现口径）

代码输出分为两部分：

- **Observed-week**：在“该周真实出现的参赛选手集合上”做周级比较（不需要预测缺失周次）
- **Simulation（方案A）**：用层级增长曲线预测/插补缺失周次表现后，做“反事实整季淘汰模拟”

两部分都会对 **S1–S34** 的每一季，同时计算：

- **Rank-merge（排名合并法）** 的当周淘汰预测
- **Percent-merge（百分比合并法）** 的当周淘汰预测

并给出：
- 两法之间的差异/一致性（淘汰集合、累计名次、冠军等）
- 两法与真实淘汰之间的一致性（Kappa、McNemar、Jaccard）
- 按题目要求的“分段赛季规则”下的 **applied（实际采用）** 预测与真实的一致性（用于评估“该季采用哪种规则更合适”）

> 说明：Simulation 部分已经通过“方案A：层级增长曲线（随机截距+随机斜率）”对缺失周次进行了预测/插补，因此可以进行完整的反事实淘汰路径模拟。

---

### 2. 输入数据与预处理

输入文件：
- `fan_vote_estimates.csv`（长表，含 `judge_share`/`fan_share`/`fan_votes`）
- `processed_data.csv`（宽表，含 `week*_total_score`）

关键字段：
- `season, week, celebrity_name`
- `judge_share`：该周评委得分占比（已归一化）
- `fan_share`：该周观众票数占比（已归一化，来自第一问估计）
- `eliminated_this_week`：该周真实淘汰（或赛季结束标记）

预处理要点：
- `judge_share`、`fan_share` 必须非空（代码会检查 NaN）
- `eliminated_this_week` 会被解析为布尔值

---

### 3. 赛季分段规则（题目要求的“赛制差异”）

代码内置集合：
- **Rank-merge 赛季**：S1、S2、S28–S34
- **Percent-merge 赛季**：S3–S27

因此在 `week_comparison.csv` 里额外输出：
- `applied_method`：该季按规则应采用 `rank_merge` 或 `percent_merge`
- `applied_predicted_eliminated`：按该季“应采用方法”得到的淘汰预测

---

### 4. 数学定义（两种投票合并法）

#### 4.1 Percent-merge（百分比合并法，越高越好）

对赛季 \(s\)、周次 \(t\)、选手 \(i\)：

- 评委占比：\(J_{s,t,i}\)（`judge_share`）
- 观众占比：\(F_{s,t,i}\)（`fan_share`）

综合百分比（代码列名 `percent_sum`）：

\[
S^{(pct)}_{s,t,i} = J_{s,t,i} + F_{s,t,i}
\]

**越大越好**。

#### 4.2 Rank-merge（排名合并法，越低越好）

在每个（赛季 \(s\)、周次 \(t\)）的参赛集合内，按占比降序得到名次（1最好）：

\[
r^{(J)}_{s,t,i}=\mathrm{rank\_desc}(J_{s,t,i}),\quad
r^{(F)}_{s,t,i}=\mathrm{rank\_desc}(F_{s,t,i})
\]

总名次得分（代码列名 `total_rank`）：

\[
S^{(rank)}_{s,t,i}=r^{(J)}_{s,t,i}+r^{(F)}_{s,t,i}
\]

**越小越好**（名次越靠前，总和越小）。

> ties 处理：使用 `pandas.rank`，默认 `average`（可用 `--tie-method` 调整）。

---

### 5. 每周淘汰人数 \(k\) 的推断与“决赛周”处理

该周真实淘汰人数：
\[
k_{s,t}=\sum_i \mathbf{1}(\text{eliminated\_this\_week}_{s,t,i}=1)
\]

决赛周处理：
- 令每季最后一周为 `is_finale_week=True`
- 决赛周设置 \(k_{s,t}=0\)（不做淘汰预测）

---

### 6. 淘汰预测规则（Bottom‑k / Worst‑k）

在非决赛周，使用“最差 \(k\)”规则：

- **Percent-merge（越高越好）**：淘汰 \(S^{(pct)}\) **最小** 的 \(k\) 人
- **Rank-merge（越低越好）**：淘汰 \(S^{(rank)}\) **最大** 的 \(k\) 人

为避免完全相等导致的不稳定翻转，排序加入确定性的 tiebreaker，并最终以 `celebrity_name` 兜底保证确定性。

---

### 7. 评价指标与统计检验

#### 7.1 淘汰集合一致性（Jaccard）

对某周两集合 \(A,B\)：
\[
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
\]

代码计算：
- `jaccard_rank_pct`：两法预测淘汰集合一致性
- `jaccard_rank_actual`：rank vs 真实
- `jaccard_pct_actual`：pct vs 真实
- `jaccard_applied_actual`：applied vs 真实

#### 7.2 二分类一致性（Cohen’s Kappa）

把每个（季、周、选手）的“是否被预测淘汰”当作二分类标签，Kappa：
\[
\kappa=\frac{p_o-p_e}{1-p_e}
\]

#### 7.3 配对差异检验（McNemar）

对配对二分类结果，取不一致计数 \(b,c\)，连续性校正：
\[
\chi^2=\frac{(|b-c|-1)^2}{b+c}
\]
并用 \(\chi^2(1)\) 求 \(p\) 值。

#### 7.4 赛季累计名次与相关性（Spearman / Kendall）

累计值：
- Percent：\(C^{(pct)}_{s,i}=\sum_t S^{(pct)}_{s,t,i}\)（越大越好）
- Rank：\(C^{(rank)}_{s,i}=\sum_t S^{(rank)}_{s,t,i}\)（越小越好）

赛季累计名次：
- \(R^{(pct)}_{s,i}=\mathrm{rank\_desc}(C^{(pct)}_{s,i})\)
- \(R^{(rank)}_{s,i}=\mathrm{rank\_asc}(C^{(rank)}_{s,i})\)

再对两套累计名次计算 Spearman / Kendall。

---

### 8. 代码生成的表格与图表

#### 8.1 表格输出（CSV）

- **Observed-week**
  - `outputs_q1_growth/week_comparison_observed.csv`
  - `outputs_q1_growth/season_summary_observed.csv`
  - `outputs_q1_growth/global_stats_observed.txt`

- **Simulation**
  - `outputs_q1_growth/week_simulation.csv`
  - `outputs_q1_growth/season_summary_simulation.csv`
  - `outputs_q1_growth/global_stats_simulation.txt`

#### 8.2 图表输出（PNG）

- **Observed-week**
  - `outputs_q1_growth/scatter_cumulative_ranks_observed.png`
  - `outputs_q1_growth/boxplot_rank_diff_by_season_observed.png`
  - `outputs_q1_growth/season_metrics_heatmap_observed.png`

- **Simulation**
  - `outputs_q1_growth/scatter_simulated_final_ranks.png`
  - `outputs_q1_growth/boxplot_simulated_rank_diff_by_season.png`
  - `outputs_q1_growth/season_metrics_heatmap_simulation.png`

---

### 9. 本次运行的关键结论（来自 `outputs_q1_growth`）

#### 9.1 覆盖范围与对比是否“全赛季双方法”

- 覆盖赛季数：**34**（S1–S34）
- 在所有“需要预测的周”（非决赛且 \(k>0\)）上，两种方法都给出了淘汰名单：**是**
  - 预测周数（总计）：**223**
  - 两法在这些周中预测淘汰集合不一致的周数：**91**

#### 9.2 Observed-week：全局一致性（非决赛周，二分类 Kappa）

来自 `outputs_q1_growth/global_stats_observed.txt`：
- **Kappa（rank vs pct）**：0.593530  
- **Kappa（rank vs actual）**：0.572764  
- **Kappa（pct vs actual）**：0.942348  
- **Kappa（applied vs actual）**：0.906870  

解释（就数据而言）：
- Percent-merge 与真实淘汰的一致性明显更高（Kappa 接近 0.94）。
- Rank-merge 与真实淘汰的一致性显著偏低（约 0.57），且与 Percent-merge 的分歧也不小（约 0.59）。
- 按题目给定的“分段采用规则”（applied）整体仍保持较高一致性（约 0.91）。

#### 9.3 Observed-week：全局 McNemar（配对差异检验）

来自 `outputs_q1_growth/global_stats_observed.txt`：
- rank vs pct：\(p=1\)（b=92, c=91）
- rank vs actual：\(p=1\)（b=96, c=97）
- pct vs actual：\(p=0.844519\)（b=12, c=14）
- applied vs actual：\(p=0.877371\)（b=20, c=22）

含义：在“是否淘汰”的二分类层面，本次数据下并未观察到显著的系统性偏差（b 与 c 很接近），差异更多体现为“具体淘汰对象不同”，而不是某方法整体更倾向判淘汰/不淘汰。

#### 9.4 Observed-week：赛季层面的冠军与排序关系

从 `outputs_q1_growth/season_summary_observed.csv` 聚合（本次运行）：
- 两法冠军不同的赛季数：**25 / 34**
- 平均 Spearman（两法累计名次）：**-0.1863**
- 平均 Kendall（两法累计名次）：**-0.1292**

> 注意：这里的“赛季累计名次”是基于选手在数据中**实际出现的周次**做累计，无法等价于严格反事实赛季。

#### 9.5 Observed-week：周级淘汰集合的一致性（平均 Jaccard，非决赛且 \(k>0\)）

（对 223 个预测周取平均）
- **mean Jaccard（rank vs pct）**：0.6151
- **mean Jaccard（rank vs actual）**：0.5972
- **mean Jaccard（pct vs actual）**：0.9477
- **mean Jaccard（applied vs actual）**：0.9133

结论性表述（可用于论文）：
- 在周级淘汰结果上，**Percent-merge 对真实淘汰的拟合显著更强**（平均 Jaccard 约 0.95）。
- Rank-merge 与真实淘汰的一致性较弱（平均 Jaccard 约 0.60），且与 Percent-merge 在约 40% 的预测周存在分歧（91/223）。

---

### 10. Simulation（方案A）：反事实整季模拟的结果解读

Simulation 的核心作用是：当两种规则导致“淘汰路径分叉”时，仍能为未在真实节目中继续出现的选手补齐后续周次表现，从而完成整季淘汰链的反事实推演。

#### 10.1 赛季最终名次的一致性（两方法之间）

从 `outputs_q1_growth/season_summary_simulation.csv` 聚合（本次运行）：
- **两法冠军不同的赛季数**：17 / 34  
- **平均 Spearman（两法 simulated final rank）**：约 0.728  
- **平均 \(|\Delta|\)（两法 simulated final rank 差）**：约 1.079  

这表明：在“补齐后续表现并跑完整淘汰链”的口径下，两种投票合并法对最终名次的整体一致性明显提高，但在冠军层面仍存在较多分歧赛季。

#### 10.2 与真实淘汰的一致性（需要谨慎解释）

`outputs_q1_growth/global_stats_simulation.txt` 中也提供了 “simulation vs actual” 的 Kappa/McNemar。

需要强调：**这不是严格意义上的预测准确率评估**，因为 simulation 一旦在早期周次做出与真实不同的淘汰选择，后续周次的“参赛者集合”就与真实节目不一致，导致“逐周对齐比较”天然会变得更难、指标会偏低。

因此在论文写作中，建议把 simulation 的主要价值放在：
- **展示两种规则导致的淘汰路径差异与冠军变化**
- **对争议选手（若继续参赛）可能产生的后续走势做定量推演（带不确定性区间）**


