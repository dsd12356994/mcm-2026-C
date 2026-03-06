## Question 2.2 — `q2_controversial_case_analysis.py` 使用的模型、公式与图表解释（Outline）

本文件解释 `Question2.2/q2_controversial_case_analysis.py` 中：
- **数学对象/符号定义**
- **三模块 (A)(B)(C) 的计算逻辑与公式**
- **用到的预测/模拟模型（增长曲线层级模型）**
- **输出图片（文件名）与图表含义**

数据来源：
- `fan_vote_estimates.csv`：提供每季每周参赛选手的 `judge_share`、`fan_share`、`fan_votes`、`eliminated_this_week`
- `processed_data.csv`：提供 `week*_total_score`（转成长表得到 `judge_total_score`），用于拟合评委表现的增长曲线

输出目录：
- 表格：`Question2.2/outputs_q2_2/`
- 图片：`Question2.2/outputs_q2_2/graphic/`

固定样本（四人四季）：
- S2 — Jerry Rice
- S4 — Billy Ray Cyrus
- S11 — Bristol Palin
- S27 — Bobby Bones

---

## 0. 记号与基础定义

对某赛季 \(s\)、周次 \(t\)、选手 \(i\)：
- 当周“仍在赛”的参赛集合：\(A_{s,t}\)
- 评委占比：\(J_{s,t,i}\)（脚本中：`judge_share` 或模拟中的 `judge_share_hat`）
- 观众占比：\(F_{s,t,i}\)（脚本中：`fan_share` 或模拟中的 `fan_share_hat`）

名次（1 表示最好）：
- 评委名次：\[
  r^{(J)}_{s,t,i}=\operatorname{rank\_desc}(J_{s,t,i})
  \]
- 观众名次：\[
  r^{(F)}_{s,t,i}=\operatorname{rank\_desc}(F_{s,t,i})
  \]

其中 \(\operatorname{rank\_desc}\) 表示在同一 \((s,t)\) 的集合 \(A_{s,t}\) 内按数值**降序**排名（越大越好，因此名次越小越好）。

---

## (A) 固定样本“争议性刻画”（删减版：只保留分歧强度）

### A1. 逐周分歧度
分歧度定义为：
\[
d_{s,t,i}=r^{(J)}_{s,t,i}-r^{(F)}_{s,t,i}
\]
解释：
- \(d>0\)：评委给的名次更差（数字更大），观众给的名次更好
- \(d<0\)：评委更好、观众更差

### A2. 汇总（只保留分歧强度）
令该选手在该赛季中有数据的周数为 \(T_i\)，则：
- 平均分歧强度：\[
  \overline{|d|}_i=\frac{1}{T_i}\sum_t |d_{s,t,i}|
  \]
- 最大分歧强度：\[
  \max|d|_i=\max_t |d_{s,t,i}|
  \]

对应输出：
- `A_weekly_disagreement_s*_*.csv`：逐周 \(r^{(J)}, r^{(F)}, d\)
- `A_disagreement_summary.csv`：\(T_i\)、\(\overline{|d|}\)、\(\max|d|\)

---

## (B) 两种投票结合方式下的命运重建（路径 + 关键轮次）

### B1. 两种投票结合方式（与 Q1 一致）

**Percent-merge（越高越好）**：
\[
S^{(pct)}_{s,t,i}=J_{s,t,i}+F_{s,t,i}
\]
当周淘汰规则：淘汰 \(S^{(pct)}\) **最小** 的 \(k_{s,t}\) 人。

**Rank-merge（越低越好）**：
\[
S^{(rank)}_{s,t,i}=r^{(J)}_{s,t,i}+r^{(F)}_{s,t,i}
\]
当周淘汰规则：淘汰 \(S^{(rank)}\) **最大** 的 \(k_{s,t}\) 人（因为分数越大表示名次越差）。

### B2. 每周淘汰人数 \(k_{s,t}\) 的来源
脚本用 `fan_vote_estimates.csv` 的 `eliminated_this_week` 在每个 \((s,t)\) 上统计真实淘汰人数，作为该周 \(k_{s,t}\)（决赛周通常 \(k=0\)）。

### B3. “路径”输出内容
对每位选手输出两条逐周路径（Percent-merge vs Rank-merge），每周至少包含：
- 当周（模拟归一化后的）\(J,F,r^{(J)},r^{(F)},S^{(pct)},S^{(rank)}\)
- 在该方法下：
  - 是否进入 bottom-2（`in_bottom2`）
  - 是否当周被淘汰（`eliminated_this_week`）

对应输出：
- `B_path_percent_merge_s*_*.csv`
- `B_path_rank_merge_s*_*.csv`

### B4. critical week（从哪一轮开始分叉）
脚本采用“对该选手的判定发生变化”作为分叉周（更贴近写作解释）：
- 若某周该选手在两方法下的 `in_bottom2` 不同，或 `eliminated_this_week` 不同，则记为 critical week。

对应输出：
- `B_critical_weeks.csv`

---

## (B 的关键前提) 为什么需要预测：整季推进的反事实模拟

现实数据里，选手被真实淘汰后通常缺少后续周的 \(J,F\)（或对应的原始强度，如票数/评委总分），但反事实下“淘汰顺序变了”，就必须为“仍在场”的人补全后续周表现，才能继续推进赛季。

因此脚本复用 Q1 的**增长曲线层级模型**来补全两类“强度”：
- 观众端强度：`fan_votes`
- 评委端强度：`judge_total_score`

再将强度归一化为当周占比（`judge_share_hat`, `fan_share_hat`），用于 (B)(C) 的每周排名和淘汰。

---

## 增长曲线层级模型（Scheme A，来自 Q1，脚本直接复用）

对某个指标 \(y_{i,t}\)（例如 \(\log(1+\text{fan\_votes})\) 或 \(\log(1+\text{judge\_total\_score})\)），以“周次”为自变量拟合二次曲线，并允许每个选手有自己的偏移/斜率：

\[
y_{i,t}=(\beta_0+b_{0,i})+(\beta_1+b_{1,i})\cdot \tilde{t}+\beta_2\cdot \tilde{t}^2+\varepsilon_{i,t}
\]
- \(\tilde{t}\)：中心化周次（减去均值），降低多项式共线性
- \(b_{0,i}, b_{1,i}\)：选手层的随机效应（用 ridge 正则化实现“向总体均值收缩”）
- 预测后用 \(\exp(y)-1\) 还原到原尺度

拟合与预测后，得到每个选手每周的：
- `fan_strength`（来自预测 fan_votes）
- `judge_strength`（来自预测 judge_total_score）

再归一化到当周占比：
\[
\hat{J}_{s,t,i}=\frac{\text{judge\_strength}_{s,t,i}}{\sum_{j\in A_{s,t}}\text{judge\_strength}_{s,t,j}},
\quad
\hat{F}_{s,t,i}=\frac{\text{fan\_strength}_{s,t,i}}{\sum_{j\in A_{s,t}}\text{fan\_strength}_{s,t,j}}
\]

在输出表中对应字段：
- `judge_share_hat`, `fan_share_hat`

---

## (C) 加入 “评委从末两位选择淘汰对象（judge-save）” 规则后的影响评估

### C1. 末两位（bottom two）
先按对应方法分数找 bottom-2：
- Percent-merge：\[
  B_{s,t}=\arg\min_{2} S^{(pct)}_{s,t,\cdot}
  \]
- Rank-merge：\[
  B_{s,t}=\arg\max_{2} S^{(rank)}_{s,t,\cdot}
  \]

### C2. 评委二选一淘汰（典型假设）
在末两位中淘汰评委更低者：
\[
\mathrm{elim}_{s,t}=\arg\min_{i\in B_{s,t}} J_{s,t,i}
\]

脚本实现的一个操作性假设（为避免“当周淘汰多人”的歧义）：
- **仅当该周 \(k_{s,t}=1\) 时启用 judge-save**；
- 若 \(k_{s,t}\neq 1\)，仍按 (B) 的“最差-k”规则淘汰。

对应输出：
- `C_path_percent_merge_judgesave_s*_*.csv`
- `C_path_rank_merge_judgesave_s*_*.csv`
- `B_C_outcome_summary.csv`：比较“无 judge-save” vs “有 judge-save”在最终名次上的变化

---

## 可视化图表（文件名 + 含义）

图片输出目录：`Question2.2/outputs_q2_2/graphic/`

### (A) 分歧随周次变化
- `A_disagreement_timeseries_s2_jerry_rice.png`
- `A_disagreement_timeseries_s4_billy_ray_cyrus.png`
- `A_disagreement_timeseries_s11_bristol_palin.png`
- `A_disagreement_timeseries_s27_bobby_bones.png`

图意：
- 横轴：week
- 纵轴：\(d=r^{(J)}-r^{(F)}\)
- 0 线：评委与观众名次一致（相对意义上）
- 绝对值越大：该周“分歧越强”

### (A) 分歧强度汇总柱状图
- `A_disagreement_summary_bar.png`

图意：
- 每位选手两根柱：`mean(|d|)` 与 `max(|d|)`
- 用于快速比较四个案例谁更“争议性强”（就“名次分歧强度”而言）

### (B/C) 命运时间轴（四情景对比）
- `BC_fate_timeline_s2_jerry_rice.png`
- `BC_fate_timeline_s4_billy_ray_cyrus.png`
- `BC_fate_timeline_s11_bristol_palin.png`
- `BC_fate_timeline_s27_bobby_bones.png`

图意（同一张图内 4 行子图）：
1) Percent-merge（无 judge-save）
2) Percent-merge（有 judge-save）
3) Rank-merge（无 judge-save）
4) Rank-merge（有 judge-save）

颜色编码（每周一个色块）：
- 绿：safe（不在 bottom-2 且未被淘汰）
- 橙：bottom-2（高风险）
- 红：该周被淘汰

用途：
- 直观看到“在两种结合方式下，这名选手从哪几周开始被推入 bottom-2 / 被淘汰”
- 直观看到 judge-save 是否改变其关键周的命运

### (B/C) 最终名次对比图
- `BC_final_rank_comparison.png`

图意：
- 对每位选手画出 4 个柱：`pct`、`rank`、`pct+judge-save`、`rank+judge-save`
- 纵轴为最终名次（**数值越小越好**）

用途：
- 一眼比较“方法差异”与“加 judge-save 机制差异”对最终结果的方向与幅度

