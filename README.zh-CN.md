# KV Cache 数学基础

从第一性原理研究因果注意力、逐层 KV 缓存、跨层共享、分块递归、长上下文容量与读取稳定性。以 [LastKV](https://github.com/Zefan-Cai/LastKV) 为研究动机，以明确的数学接口而非单一训练 checkpoint 为核心。

[English](README.md)

## 研究总表

| 研究 | 论文与复现 | 核心问题与主要结果 | 状态 |
|---|---|---|---|
| **II. 自适应、对称性与共享 KV 缓存** | [论文 PDF](studies/KVCacheUniversal/manuscript.pdf) · [LaTeX](studies/KVCacheUniversal/manuscript.tex) · [复现说明](studies/KVCacheUniversal/README.md) · [中文研究结论](studies/KVCacheUniversal/研究结论.md) · [原创性审计](studies/KVCacheUniversal/novelty_audit.md) · [证明审计](studies/KVCacheUniversal/proof_audit.md) | 自适应 minimax / 高斯最优设计；群不变性、order 与有限状态；端到端有限精度分离及局部 oracle 反向分离；可达维数、多通道精确相变、分组强 NP-hard。 | 研究稿，1,144,251 项精确支撑检查通过。 |
| **I. KV 缓存因果注意力的数学极限** | [论文 PDF](studies/KVCacheFoundations/manuscript.pdf) · [LaTeX](studies/KVCacheFoundations/manuscript.tex) · [复现说明](studies/KVCacheFoundations/README.md) · [中文研究结论](studies/KVCacheFoundations/研究结论.md) · [原创性审计](studies/KVCacheFoundations/novelty_audit.md) · [证明审计](studies/KVCacheFoundations/proof_audit.md) | 精确可观察态维数、联合多视角宽度与有限比特容量、跨层 key 几何、预测与档案冲突、接缝及 RoPE、鲁棒读取与递归条件。 | 研究稿，332,078 项精确支撑检查通过。历史目录字节锁定。 |

## 按问题组织的定理总览

| 研究问题 | Study I | Study II |
|---|---|---|
| 精确状态及鲁棒性 | 主动 n(dk+dv)，被动 (n−1)dk+n dv；局部图 | 原始/被动可达维数；实际有后续探针的多层状态 |
| 容量与跨层几何 | 有限比特、非线性宽度、共享 key 秩与 JS | 真实有限字长二元 logits 的分离；分组秩、联合特征可观察性 |
| 读取条件数 | 精确谱预算、Hadamard 与完整子集紧框架 | 自适应 minimax、高斯最优设计、常数档案导数、前缀局部稀疏逃逸 |
| 群与 order | 可观察态等价及位置相位 | 群平均秩/头数反例、轨道计数、阈值阶数与流式状态区分 |
| 递归与架构 | direct reuse 图路径、BPTT | 局部 oracle 严格反向分离、chunk 内等价及有限展开 |
| 最优共享 | 联合宽度与 raw 几何 | 同全局谱却 2 对 4 通道、数值 normalizer 修正、一般分组强 NP-hard vs 连续层贪心 |

## Author / 作者

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## 复现

    (cd studies/KVCacheFoundations && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheUniversal && python verify.py && sha256sum -c SHA256SUMS)

均为独立研究稿，含 LaTeX、编译 PDF、精确证书、矢量图及原创性/证明审计。有限计算不替代解析证明。相关接口与证明前提严格区分，并不声称所有训练的 LastKV checkpoint 失败，亦未宣称达到《Perceptrons》的历史影响，仍需独立同行评审。
