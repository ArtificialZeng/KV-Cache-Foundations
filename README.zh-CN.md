# KV Cache 数学基础

从第一性原理研究因果注意力、逐层 KV 缓存、跨层共享、分块递归、以及长上下文容量与稳定性的精确数学边界。以 [LastKV](https://github.com/Zefan-Cai/LastKV) 为研究动机，不把特定 checkpoint 的经验性能等同于结构定理。

[English](README.md)

## 研究总表

| 研究 | 论文与复现 | 核心问题与主要结果 | 状态 |
|---|---|---|---|
| **I. KV 缓存因果注意力的数学极限** | [论文 PDF](studies/KVCacheFoundations/manuscript.pdf) · [LaTeX](studies/KVCacheFoundations/manuscript.tex) · [复现说明](studies/KVCacheFoundations/README.md) · [研究结论](studies/KVCacheFoundations/研究结论.md) · [原创性审计](studies/KVCacheFoundations/novelty_audit.md) · [证明审计](studies/KVCacheFoundations/proof_audit.md) | 精确可观察态维数、联合多视角宽度与有限比特容量、跨层 key 几何、预测与档案冲突、块边界及 RoPE、鲁棒读取与递归条件。 | **研究稿，解析证明与精确计算通过，待独立同行审查。** |

## 六章核心定理

| 章节 | 结论 | 适用界限 |
|---|---|---|
| I | 被动 attention 的卷积等价；两次锚定 append 恢复分组 KV 测度；主动及被动的锐连续维数界；direct reuse 图路径 J(L−1)+1。 | 自由连续参数、指定探针、图依赖不等于一般任务复杂度下界。 |
| II | 连续非线性 minimax 宽度等于 σ_(r+1)；有限比特随机访问、有限块畸变界、1 比特最优；共享 key 的中心化 logit 秩及 JS 隔离。 | 历史信息必须计入所有状态，条件注意力分布不等于最终任务输出。 |
| III | 全支持连续输入下，每个最优有限状态平方误差预测器都忘却独立档案；高斯块编码精确预测–档案 Pareto 曲线。 | 不适用于所有训练好的 Transformer；无约束实数不是有限比特。 |
| IV | 缓冲 B 块的平方接缝能量下界 Δ²/(B+1)；中点可使总 JS 翻倍；post-RoPE RMSNorm 的精确代数。 | KV 范数不自动控制输出 KL 或损失。 |
| V | softmax 针对目标的质量上界、两点鲁棒误差极限、矩形 BPTT Jacobian、存储与实际密集计算分类。 | 无普适二次时间下界；精确质量条件不是无条件任务失败。 |
| VI | 群体读取奇异值预算；固定 logit 比值下 Hadamard 构造达到逆条件数 √n 量级，全部 k 子集构造达到有限维精确预算。 | 固定 query/key 的线性 value read，非任意自适应读出。 |

## Author / 作者

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## 复现

```sh
cd studies/KVCacheFoundations
python verify.py
sha256sum -c SHA256SUMS
sh build.sh
```

332,078 项整数、有理数及严格区间证书通过。验证有限实例与恒等式，普适结论依赖论文内的解析证明。本项目不声称已经达到《Perceptrons》的历史影响、原创性已被同行确认，亦不声称 LastKV 经验优势为假。
