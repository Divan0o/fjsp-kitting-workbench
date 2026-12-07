# FJSP-Kitting：考虑多物料齐套约束的大语言模型与约束规划协同柔性作业车间调度工作台

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24918440.svg)](https://doi.org/10.5281/zenodo.24918440)

> 语言切换：[English](README.md) | **简体中文** | [英文预印本（Zenodo DOI）](https://doi.org/10.5281/zenodo.24918440)

面向多品种小批量离散装备制造车间的端到端神经符号协同调度框架、可复现基准测试集与交互式 12 栏栅格工作台。项目坚持“**自然语言形式化（LLM）与精确求解/冲突诊断（OR-Tools CP-SAT）解耦**”原则，阻断大模型直接排程的硬约束违约风险。

## 核心亮点

- **多物料 BOM 齐套与共享批次 CP-SAT 模型（VI-CP-SAT）**：
  - 显式耦合工序开工级多物料 BOM 需求守恒、共享批次库存竞争与分批到货开工硬约束，构建最小化最大完工时间（Cmax）与加权总拖期（WT）的双目标 FJSP 模型。
  - 引入两类紧致下界有效不等式（VI-1 工序剩余最小工时尾部下界、VI-2 车间总负载与物料分批到货下界），在 Brandimarte MK01–MK10（60 s 限时）上将平均最优性间隙由 **66.17% 压降至 38.88%（-27.28 个百分点）**，加权目标均值降至 **524.7**，相对 FIFO、SPT、模拟退火（SA）与 MILP 分别平均改善 **+79.18%、+73.33%、+15.36% 与 +86.17%**；相对“忽略齐套、事后平移”策略在 9/10 个算例上胜出（平均改善 **+48.03%**）。
  - 独立事后数学约束审计器（audit_schedule）保障全部交付排程严格 **0 硬约束违规**。

- **7 类受限 JSON 协议 + L1–L3 三层确定性护栏 + DRAGO 防退化门控**：
  - **L1 语法与值域校验**：校验 JSON 结构、7 类原子操作枚举与整数域，按 cid 精准追踪。
  - **L2 实体与全局物料守恒预检**：校验工件、工序、设备、批次存在性及全局供需守恒，在进入求解器前拦截缺料缺口。
  - **L3 两阶段 CP-SAT 冲突核心定位**：利用 AddAssumptions 与 SufficientAssumptionsForInfeasibility() 提取最小冲突约束核心，严格区分“可局部自纠错的翻译错误（带 DRAGO 证据门控防退化回滚）”与“须由计划员拍板松弛的物理业务冲突”。

- **三梯队真实大模型全量实测（540 例次 + 解空间 3 轮修复对照）**：
  - 构建 **150 条标准集 + 30 条高噪声困难口语集**（含物料别名、倒装长复合句与 12 个隐藏车间状态变体），在 deepseek-chat、qwen4-max 与轻量模型 qwen4-35b-a3b 上完成全量实测。
  - 纯大模型直出排程（Pure-LLM Direct）硬约束违规率均达 **100.00%（均 18.43–26.70 条/例）**；即便引入**3 轮基于独立审计器报错的解空间迭代修复**，三模型最终可行率仍仅达 **20.69%（deepseek-chat，可行子集劣化 +257.3%，30.2 s，约 107 万 Tokens）**、**26.67%（qwen4-max，劣化 +56.1%，74.1 s，约 105 万 Tokens）**与 **0.00%（qwen4-35b-a3b，43.4 s，约 113 万 Tokens）**。
  - 相比之下，本文**约束空间 L1–L3 + CP-SAT 闭环**在仅 **4.8–6.4 s**、节省 **9–10 倍 Token 消耗（约 10.7–11.5 万 Tokens）** 下实现三模型 **100.00% 可行（0.00% 违规）**，deepseek-chat 标准/困难集声明匹配率达 **98.00% / 93.33%**（字段 F1 达 **98.96% / 99.37%**），轻量模型 qwen4-35b-a3b 实证触发自纠错消零 1-Shot 违规并完成 **3 次 DRAGO 防退化拦截**。

## 核心实验结果一览

### 1. MK01–MK10 多类求解基线与 VI-CP-SAT 对比（60 s 限时）

![求解方法对比](experiments/paper_ready_v2/figures/fig1_solver_comparison_v2.png)

### 2. 三模型直出违规消融、标准/困难集分层对比与自纠错收敛

![多模型护栏消融](experiments/paper_ready_v2/figures/fig4_llm_multimodel_convergence_v2.png)

### 3. S3 场景共享抢料冲突核心定位与人在环松弛甘特图

![S3 案例甘特图](experiments/paper_ready_v2/figures/fig5_case_study_gantt_v2.png)

## 仓库目录结构

- backend/：核心 CP-SAT（VI-1/VI-2）求解器、FIFO/SPT/SA/MILP 对比基线、L1–L3 护栏引擎与 FastAPI 后端
- frontend/：React + Vite 12 栏瑞士精密工业栅格界面与 2D 车间齐套沙盘
- benchmarks/：Brandimarte MK01–MK10 原始 .fjs 文件与确定性多物料 BOM 齐套基准（seed=42）
- eval/：150 条标准集 + 30 条高噪声困难口语集及 12 个隐藏车间状态变体
- experiments/：可复现求解原始数据、论文定稿表与 300 DPI 学术插图（paper_ready 与 paper_ready_v2）
- scripts/：基准验证、批量求解、多模型评测与出图脚本
- start.sh：一键启动本地交互式工作台（默认 http://127.0.0.1:8766）

## 引用（Citation）

如果本项目的多物料齐套基准、VI-CP-SAT 模型或三层护栏框架对你的研究有帮助，欢迎引用英文预印本：

```bibtex
@misc{fjsp_kitting_2026,
  title        = {Collaborative Flexible Job Shop Scheduling with Multi-Material Kitting Constraints via Large Language Models and Constraint Programming},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24918440},
  url          = {https://doi.org/10.5281/zenodo.24918440}
}
```

## 开源许可

本项目基于 MIT License 开源（详见 LICENSE）。
