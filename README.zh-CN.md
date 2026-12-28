# KV Cache 数学基础

从第一性原理研究因果注意力、逐层 KV 缓存、跨层共享、分块递归、长上下文容量与读取稳定性。以 [LastKV](https://github.com/Zefan-Cai/LastKV) 为研究动机，以明确的数学接口而非单一训练 checkpoint 为核心。

[English](README.md)

## 研究总表

| 研究 | 论文与复现 | 核心问题与主要结果 | 状态 |
|---|---|---|---|
| **III. 内容耦合 KV 记忆与因果注意力复杂性** | [论文 PDF](studies/KVCacheContentAndComplexity/manuscript.pdf) · [LaTeX](studies/KVCacheContentAndComplexity/manuscript.tex) · [复现说明](studies/KVCacheContentAndComplexity/README.md) · [中文研究结论](studies/KVCacheContentAndComplexity/研究结论.md) · [原创性审计](studies/KVCacheContentAndComplexity/novelty_audit.md) · [证明审计](studies/KVCacheContentAndComplexity/proof_audit.md) | 内容耦合峰值与反馈容量；显式表格无 oracle 匹配三层反向分离；联合输出空间相变及分组复杂性；归一化统一逆条件、深度路径和缓冲稳定性。 | 研究稿，828,068 项精确支撑检查通过。 |
| **II. 自适应、对称性与共享 KV 缓存** | [论文 PDF](studies/KVCacheUniversal/manuscript.pdf) · [LaTeX](studies/KVCacheUniversal/manuscript.tex) · [复现说明](studies/KVCacheUniversal/README.md) · [中文研究结论](studies/KVCacheUniversal/研究结论.md) · [原创性审计](studies/KVCacheUniversal/novelty_audit.md) · [证明审计](studies/KVCacheUniversal/proof_audit.md) | 自适应 minimax / 高斯最优设计；群不变性、order 与有限状态；端到端有限精度分离及局部 oracle 反向分离；可达维数、多通道精确相变、分组强 NP-hard。 | 研究稿，1,144,251 项精确支撑检查通过。 |
| **I. KV 缓存因果注意力的数学极限** | [论文 PDF](studies/KVCacheFoundations/manuscript.pdf) · [LaTeX](studies/KVCacheFoundations/manuscript.tex) · [复现说明](studies/KVCacheFoundations/README.md) · [中文研究结论](studies/KVCacheFoundations/研究结论.md) · [原创性审计](studies/KVCacheFoundations/novelty_audit.md) · [证明审计](studies/KVCacheFoundations/proof_audit.md) | 精确可观察态维数、联合多视角宽度与有限比特容量、跨层 key 几何、预测与档案冲突、接缝及 RoPE、鲁棒读取与递归条件。 | 研究稿，332,078 项精确支撑检查通过。历史目录字节锁定。 |

## 三部曲总定理表

| 基础问题 | Study I：状态与极限 | Study II：自适应与分组 | Study III：内容耦合、计算及正向条件 |
|---|---|---|---|
| 可观察状态 | 主动/被动精确维数；有限比特截断 | 原始/行为可达维数；自适应全域与高斯读取 | 真实 pre-RMSNorm 统一逆条件，常数误差存储下界 |
| 读取条件数 | 中心化谱预算、紧框架、软最大稀释 | 确切 minimax、高斯设计、稀疏例外 | 中心/非中心化峰值、峰约束反馈、盒状噪声精确容量、多重集碰撞阶数 |
| 阶数与递归 | 计算图深度及 BPTT | 群不变性、阶数 vs 流式状态、受限 oracle 分离 | CPW 显式表格无 oracle 匹配三层分离；两层正序构造及块内退化 |
| 联合共享输出 | 原始 logit 几何及容量 | 保持归一化的分组秩、固定值观测 | 自由查询输出仿射 SVD、固定查询 atom 下界、强 NP 完全分组、latent 提升秩 |
| 为何共享能奏效 | 信息容量与几何边界 | 奇异尾部及精确连续分组 | 锐利深度路径常数、旧注意力质量包络、投影不匹配及接收器稳定性 |

三部曲按当前基础研究覆盖度排序，不是官方学术级别评定。第三篇无 oracle 分离是明确有限算术接口中的结果，不是任意 Transformer 的普适电路下界。前两篇目录始终字节级锁定。

## Author / 作者

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## 复现

    (cd studies/KVCacheFoundations && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheUniversal && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheContentAndComplexity && python verify.py && sha256sum -c SHA256SUMS)

三篇合计 **2,304,397 项精确支撑断言**。

均为独立研究稿，含 LaTeX、编译 PDF、精确证书、矢量图及原创性/证明审计。有限计算不替代解析证明。相关接口与证明前提严格区分，并不声称所有训练的 LastKV checkpoint 失败，亦未宣称达到《Perceptrons》的历史影响，仍需独立同行评审。
