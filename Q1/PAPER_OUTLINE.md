Paper Outline：基于评委分数与淘汰结果的观众投票反推
==========================================

本文档给出一份可直接扩写成论文/课程大作业报告的写作大纲，面向本仓库的实现（`fan_vote_model.py`）与产物（`fan_vote_estimates.csv`、图表与报告）。

## 0. 标题备选

- **Inferring Audience Vote Shares from Judge Scores and Elimination Outcomes**
- **Constraint-driven Estimation of Latent Fan Votes in Weekly Elimination Shows**
- **From Scores to Votes: A Convex Optimization Framework for Audience Preference Estimation**

## 1. 摘要（Abstract）

建议包含 4 句话：
- **背景/问题**：投票类淘汰节目中，观众投票不可观测，但对研究偏好与公平性重要。
- **方法**：提出一个基于约束的隐变量反推框架，融合评委得分占比、跨周平滑、熵下界与淘汰一致性约束；并提供可行集采样作为不确定性对照。
- **结果**：在多赛季多周数据上得到稳定的 `fan_share` 估计，并报告一致性/确定性/平滑性等指标与可视化观察。
- **贡献**：可解释、可复现、可扩展（可加入更多行为假设/外部特征）。

## 2. 引言（Introduction）

### 2.1 研究动机

- **不可观测变量**：观众投票是决定淘汰的重要因素，但通常不公开。
- **可观测代理**：评委分数与淘汰结果提供了关于相对强弱的部分信息。
- **目标**：在尽量少的假设下，估计每周的观众投票分布（相对份额）。

### 2.2 研究问题（Research Questions）

- RQ1：在仅有评委分数与淘汰信息时，能否稳定反推出每周观众投票份额？
- RQ2：哪些约束/正则项对可行性与结果平滑性贡献最大？
- RQ3：如何度量“淘汰一致性”与“估计确定性”，并用于诊断模型？

### 2.3 贡献（Contributions）

- 提出一个**约束驱动**的反推框架（凸优化求解）。
- 引入一组可解释的正则项：接近期望分布、跨周平滑、排序/分离惩罚。
- 给出一致性与确定性指标，并提供可行集采样作为对照。

## 3. 相关工作（Related Work）

可按主题分段（每段 1–2 篇代表性引用）：
- **Rank aggregation / preference inference**：从部分排序与约束推断潜在偏好。
- **Inverse problems with constraints**：在可行集上寻找平滑/最大熵/最小偏差解。
- **Sports/competition analytics**：使用比赛得分与结果推断不可观测实力/偏好。
- **Convex optimization in ML**：带熵约束、软约束 slack 的凸优化建模。

（若写作需要，可补充：最大熵原理、Dirichlet 分布与不确定性估计。）

## 4. 数据（Data）

### 4.1 数据结构与字段

对照 `processed_data.csv` 与 `preprocess_data()` 描述：
- 单位：选手-赛季（宽表）或 选手-赛季-周次（长表）
- 必需字段：`season`, `week`（或 `week*_total_score`），`celebrity_name`, `elimination_week`
- 评委分数：`judge_score` 或 `week*_total_score`

### 4.2 预处理

- 宽表 \(\rightarrow\) 长表：melt `week*_total_score` 得到 `week` 与 `judge_score`
- 过滤：`judge_score <= 0` 视为无效记录
- 归一化：每周 `judge_share = judge_score / sum(judge_score)`
- 排名：每周 `judge_rank`（用于排序惩罚/诊断）

### 4.3 数据统计

用仓库产物（或重新统计）给出：
- 赛季数、周次数、选手数、样本行数
- 每周选手数量分布（可选）

## 5. 方法（Method）

### 5.1 问题定义

对每个赛季 \(s\)、周次 \(t\)，设有 \(n_{s,t}\) 名选手。
- 观测：评委占比向量 \( \mathbf{s} \in \Delta^{n-1} \)（`judge_share`）
- 目标：估计观众投票占比 \( \mathbf{v} \in \Delta^{n-1} \)（`fan_share`）

### 5.2 优化模型（Convex Optimization）

#### 5.2.1 约束

- 单纯形与下界：
  - \(\sum_i v_i = 1\)
  - \(v_i \ge \epsilon\)（`min_vote`）
- 熵下界（防止过度尖锐）：
  - \(-\sum_i v_i \log v_i \ge \eta \log(n)\)（`entropy_frac`）
- 淘汰一致性（软约束 + slack）：
  - 令混合得分 \(m_i = w s_i + (1-w) v_i\)（`weight`）
  - 对淘汰者 \(i \in E\) 与未淘汰者 \(j \notin E\)：\(m_i \le m_j + \text{margin} + \xi_{ij}\)，\(\xi_{ij} \ge 0\)

#### 5.2.2 目标函数

可写为加权和（对应 `OptimizationConfig`）：
- 接近期望分布（向评委份额与均匀分布的凸组合靠拢）
- 跨周平滑：惩罚与上一周同名选手的偏离
- 排序惩罚（可选）：若评委排名 \(i\) 优于 \(j\)，惩罚 \(v_j > v_i\)
- 分离惩罚（可选）：鼓励淘汰者与未淘汰者在 \(s+v\)（或 \(m\)）上留出最小间隔
- 淘汰 slack 的惩罚：\(\sum \xi_{ij}\)

强调：模型保持**凸性**（使用 `cp.sum_squares`, `cp.pos`, 熵 `cp.entr` 等）。

#### 5.2.3 求解

- 使用 `cvxpy` 建模，默认求解器 `SCS`（必要时 fallback）。
- 逐周独立求解，但通过“上一周同选手份额”实现跨周耦合的弱记忆。

### 5.3 可行集采样对照（Feasible-set Sampling）

描述 `--method bayesian` 的思想：
- 从 Dirichlet 先验采样 \(\mathbf{v}\)
- 仅保留满足硬约束与淘汰一致性检查的样本
- 用样本均值作为估计，用样本方差刻画不确定性

强调：这不是严格贝叶斯后验推断，而是“可行集下的启发式不确定性估计”。

## 6. 指标与评估（Metrics & Evaluation）

### 6.1 可行率（Feasibility Rate）

- 定义：成功得到解的周次数 / 总周次数（实现见 `compute_evaluation_metrics()`）。

### 6.2 淘汰一致性（Consistency）

- 定义：在所有“淘汰者 vs 未淘汰者”的比较对中，满足 \(m_i \le m_j - \gamma\) 的比例（\(\gamma\) 对应 `consistency_margin`）。

### 6.3 确定性（Certainty）

分方法说明：
- 优化法：基于淘汰边界间隔的归一化指标（实现见 `compute_margin_certainty()`）。
- 采样法：基于样本标准差的归一化指标（实现见 `solve_with_uncertainty()`）。

### 6.4 平滑性（Smoothness）

- 定义：同一选手跨周 `fan_share` 的平均绝对变化（越小越平滑）。

## 7. 实验设计（Experiments）

### 7.1 复现设置

- 环境：Python + `numpy/pandas/cvxpy`
- 输入：`processed_data.csv`
- 运行流程：先跑 `fan_vote_model.py`，再生成 `fan_vote_report.md` 与图表

### 7.2 主结果

展示与解读：
- 全局平均一致性、确定性、可行率、平滑性
- 图表：
  - 周次 `fan_share` 的均值与波动（`chart_week_mean_std.png`）
  - 一致性直方图（`chart_consistency_hist.png`）
  - 某个典型赛季 Top5 选手趋势（`chart_top5_trend.png`）
  - 每周淘汰人数（`chart_elim_counts.png`）

### 7.3 消融实验（Ablations）

建议至少做 3 组（每组固定其余项）：
- 去掉熵下界（降低 `entropy_frac`）对极端解与可行率影响
- 去掉跨周平滑（`beta=0`）对噪声与趋势的影响
- 去掉淘汰 slack 惩罚（`elimination_penalty_weight=0`）对一致性/可行率影响
- 去掉排序惩罚（`rank_penalty=0`）对名次一致性的影响

### 7.4 超参搜索

基于 `auto_search_config.py`：
- 描述搜索空间与打分函数 `score_metrics()`
- 报告 `best_config.json` 与对应指标

## 8. 讨论（Discussion）

### 8.1 可解释性

- 每个约束/项对应一种可解释假设（投票分布不应过于尖锐、淘汰者应更弱、周际偏好不应剧烈跳变等）。

### 8.2 局限性

- `fan_share` 是相对量，不是绝对票数。
- 淘汰规则可能包含多重因素（例如加权、加赛、观众投票机制变化）。
- 当前 `certainty` 更偏启发式，需要更严格的不确定性估计（如真正的后验推断/引入观测噪声模型）。

### 8.3 未来工作

- 引入更多观测（社媒热度、搜索趋势等）作为先验或约束
- 更精细的时间模型（状态空间/动态 Dirichlet）
- 对淘汰机制做结构化建模（例如 logistic / Plackett–Luce / Bradley–Terry）

## 9. 结论（Conclusion）

总结 3 点：
- 给出了一个可复现的、约束驱动的观众投票份额反推框架
- 在多赛季周度数据上得到稳定估计，并提供诊断指标与可视化
- 为后续公平性分析/偏好研究提供了可扩展的建模基线

## 10. 附录（Appendix，可选）

- 关键超参表（`OptimizationConfig` 各字段含义与默认值）
- 复杂度分析（每周求解的变量规模与约束数量）
- 额外图表与案例周次分析

