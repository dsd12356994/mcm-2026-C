Fan Vote Estimation（观众投票反推）
=============================

本项目基于节目每周**评委总分**与**淘汰结果**，在一组可解释的约束/正则下，反推出每周各选手的“观众投票份额”（`fan_share`），并给出一致性（`consistency`）与确定性（`certainty`）等评估指标，同时提供报告与可视化脚本。

## 目录

- 项目要做什么
- 快速开始
- 输入数据格式（关键字段）
- 输出结果说明
- 方法概述（优化 / 采样）
- 复现实验与产物
- 常见问题

## 项目要做什么

- **输入**：按赛季/周次的评委分数（或每周总分），以及每位选手在哪一周淘汰（`elimination_week`）。
- **输出**：每个赛季-周次-选手的
  - `fan_share`：估计的观众投票分布（每周所有选手 `fan_share` 之和为 1）
  - `fan_votes`：将 `fan_share` 乘以固定尺度 \(V0\)（默认 `1_000_000`）得到的“票数刻度”（便于直观展示，不代表真实票数）
  - `consistency`：淘汰约束满足比例（越高表示越符合“淘汰者应更弱”的假设）
  - `certainty`：基于间隔/方差的启发式确定性指标（用于相对比较）

核心实现见 `fan_vote_model.py`。

## 快速开始

### 1) 安装依赖

建议使用虚拟环境（Windows PowerShell 示例）：

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -U pip
pip install numpy pandas cvxpy matplotlib
```

说明：
- `fan_vote_model.py` 运行需要 `cvxpy`（默认求解器为 `SCS`）。
- 生成图表需要 `matplotlib`。

### 2) 运行反推（生成估计结果）

```bash
python fan_vote_model.py --input processed_data.csv --method optimization --output fan_vote_estimates.csv
```

也可切换到采样版（更偏“后验不确定性”直觉，但会更慢）：

```bash
python fan_vote_model.py --input processed_data.csv --method bayesian --output fan_vote_estimates.csv
```

运行结束会在控制台打印汇总指标（`avg_consistency/avg_certainty/feasibility_rate/avg_smoothness`）。

### 3) 生成报告与图表

```bash
python generate_report.py
python check_consistency_certainty.py
python generate_charts.py
```

## 输入数据格式（关键字段）

脚本接受两种输入形态，都会在 `preprocess_data()` 中统一成按周长表。

### A. 长表（已包含 `judge_score`）

至少需要以下列：
- `season`：赛季编号（整型/可转整型）
- `week`：周次编号（整型/可转整型）
- `celebrity_name`：选手名
- `elimination_week`：该选手被淘汰的周次（整型/可转整型）
- `judge_score`：该周评委分数（>0 才会保留）

### B. 宽表（包含 `week*_total_score`）

若不存在 `judge_score`，则需要至少一列形如 `week1_total_score`, `week2_total_score`, ... 的列（其他字段会作为 id 列保留），并且需要：
- `season`
- `celebrity_name`
- `elimination_week`

本仓库默认的输入 `processed_data.csv` 属于宽表，包含 `week1_total_score` 到 `week11_total_score` 等列。

## 输出结果说明（`fan_vote_estimates.csv`）

`fan_vote_model.py` 的输出（`estimate_fan_votes()`）包含：
- **season / week / celebrity_name**：键
- **judge_share**：`judge_score` 在当周所有选手中的归一化占比
- **fan_share**：反推得到的观众投票占比（当周归一化；和为 1）
- **fan_votes**：`fan_share * V0_DEFAULT`（默认 1,000,000 的展示刻度）
- **certainty**：
  - `optimization`：用淘汰者与非淘汰者在 `judge_share + fan_share` 上的“最小间隔”构造的启发式确定性（越大表示边界更清晰）
  - `bayesian`：对满足约束的 Dirichlet 样本的标准差构造的确定性（越大表示方差越小）
- **consistency**：基于淘汰约束的满足比例（实现见 `compute_consistency()`）
- **eliminated_this_week**：该行选手是否在该周淘汰

## 方法概述（优化 / 采样）

### 1) 优化法（`--method optimization`）

对每个赛季-周次，求一个 \(v\)（即 `fan_share`）：
- **约束**：
  - \(v_i \ge \text{min_vote}\)
  - \(\sum_i v_i = 1\)
  - 熵下界：\(\sum_i \mathrm{entr}(v_i) \ge \text{entropy\_frac} \cdot \log(n)\)
  - 淘汰软约束（带 slack）：淘汰者在“混合得分”上不应强于未淘汰者
- **目标函数**：
  - 接近期望分布（评委份额与均匀分布的凸组合）
  - 跨周平滑（惩罚与上一周同选手 `fan_share` 的偏离）
  - 可选：名次惩罚（让 `fan_share` 的相对顺序更接近评委排名）
  - 可选：分离惩罚（让淘汰者与非淘汰者之间留出 margin）

超参封装在 `OptimizationConfig`（见 `fan_vote_model.py` 顶部）。

### 2) 采样法（`--method bayesian`）

通过 Dirichlet 先验采样大量 \(v\)，仅保留满足约束的样本：
- `fan_share` 用可行样本的均值近似
- `certainty` 用样本标准差的平均值构造

该方法更像“可行集下的不确定性”估计，速度通常慢于优化法。

## 复现实验与产物

仓库中已包含一套运行产物（可删除后重新生成）：
- `fan_vote_estimates.csv`：估计结果
- `fan_vote_report.md`：文本报告（`generate_report.py` 生成）
- `consistency_certainty_report.txt`：一致性/可信度分布统计（`check_consistency_certainty.py` 生成）
- `chart_*.png`：图表（`generate_charts.py` 生成）
- `config_search_results.csv` / `best_config.json`：随机超参搜索结果（`auto_search_config.py` 生成）

## 常见问题

### 1) 为什么 `fan_votes` 不是真实票数？

项目只反推出“相对份额” \(v\)；真实投票总量未知，因此用固定尺度 \(V0\) 把份额映射成更直观的数值。

### 2) `certainty` 是概率意义上的置信度吗？

不是严格的统计置信区间/后验概率。当前实现更偏启发式指标：用于比较“这周的边界是否清晰/方差是否小”。

### 3) 数据里评委分数为 0 的周次会怎样？

在宽表模式下，`preprocess_data()` 会丢弃 `week*_total_score <= 0` 的记录；因此某些周次可能被过滤（例如该选手已淘汰后续周次为 0）。

