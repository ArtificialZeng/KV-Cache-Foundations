# KV Cache 数学基础

从第一性原理研究因果注意力、逐层 KV 缓存、跨层共享、分块递归、长上下文容量与读取稳定性。以 [LastKV](https://github.com/Zefan-Cai/LastKV) 为研究动机，以明确的数学接口而非单一训练 checkpoint 为核心。

[English](README.md)

## 研究总表

| 研究 | 论文与复现 | 核心问题与主要结果 | 状态 |
|---|---|---|---|
| **IV. KV 缓存闭环动力学、提交时序与 I/O 极限** | [论文 PDF](studies/KVCacheDynamicsAndIO/manuscript.pdf) · [LaTeX](studies/KVCacheDynamicsAndIO/manuscript.tex) · [复现说明](studies/KVCacheDynamicsAndIO/README.md) · [中文研究结论](studies/KVCacheDynamicsAndIO/研究结论.md) · [原创性审计](studies/KVCacheDynamicsAndIO/novelty_audit.md) · [证明审计](studies/KVCacheDynamicsAndIO/proof_audit.md) | 闭环污染与精确增益；两层显式表格无 oracle 双向分离（投影档案预算）；联合欧氏反馈 4 vs 3；固定查询共享键精确 minimax；常驻 I/O、权重吸收与资源–保真前沿。 | 研究稿，863,796 项精确支撑断言通过。 |
| **III. 内容耦合 KV 记忆与因果注意力复杂性** | [论文 PDF](studies/KVCacheContentAndComplexity/manuscript.pdf) · [LaTeX](studies/KVCacheContentAndComplexity/manuscript.tex) · [复现说明](studies/KVCacheContentAndComplexity/README.md) · [中文研究结论](studies/KVCacheContentAndComplexity/研究结论.md) · [原创性审计](studies/KVCacheContentAndComplexity/novelty_audit.md) · [证明审计](studies/KVCacheContentAndComplexity/proof_audit.md) | 内容耦合峰值与反馈容量；显式表格无 oracle 匹配三层反向分离；联合输出空间相变及分组复杂性；归一化统一逆条件、深度路径和缓冲稳定性。 | 研究稿，828,068 项精确支撑检查通过。 |
| **II. 自适应、对称性与共享 KV 缓存** | [论文 PDF](studies/KVCacheUniversal/manuscript.pdf) · [LaTeX](studies/KVCacheUniversal/manuscript.tex) · [复现说明](studies/KVCacheUniversal/README.md) · [中文研究结论](studies/KVCacheUniversal/研究结论.md) · [原创性审计](studies/KVCacheUniversal/novelty_audit.md) · [证明审计](studies/KVCacheUniversal/proof_audit.md) | 自适应 minimax / 高斯最优设计；群不变性、order 与有限状态；端到端有限精度分离及局部 oracle 反向分离；可达维数、多通道精确相变、分组强 NP-hard。 | 研究稿，1,144,251 项精确支撑检查通过。 |
| **I. KV 缓存因果注意力的数学极限** | [论文 PDF](studies/KVCacheFoundations/manuscript.pdf) · [LaTeX](studies/KVCacheFoundations/manuscript.tex) · [复现说明](studies/KVCacheFoundations/README.md) · [中文研究结论](studies/KVCacheFoundations/研究结论.md) · [原创性审计](studies/KVCacheFoundations/novelty_audit.md) · [证明审计](studies/KVCacheFoundations/proof_audit.md) | 精确可观察态维数、联合多视角宽度与有限比特容量、跨层 key 几何、预测与档案冲突、接缝及 RoPE、鲁棒读取与递归条件。 | 研究稿，332,078 项精确支撑检查通过。历史目录字节锁定。 |

## 四篇研究总定理表

| 基础问题 | Study I–II：状态、自适应与分组 | Study III：内容耦合、计算与正向条件 | Study IV：动力学与 I/O |
|---|---|---|---|
| 可观察态与内存 | 主动/被动维数、有限比特截断、自适应全域与高斯 minimax | 真实归一化可达态统一逆条件及常数误差比特下界 | 两层独立 K/V 阈值读取容量下界、存储与生命周期写入 |
| 读取与反馈 | 集合谱预算、紧框架、有限 logit、固定键自适应 | 全局内容峰值、盒噪声容量、NoPE 碰撞阶数 | 联合欧氏噪声两次读取精确 4 vs 3；信号球与渐近 |
| 阶数与递归 | 分块计算图、群不变性、受限 oracle 分离 | CPW 三层显式表格分离，前向两层及倍增反例 | 精确两层递归/无反馈分离；pre-L / post-L 的图深度并非类下界 |
| 联合输出容量 | raw key 几何、保持归一化的分组秩 | 自由查询仿射 SVD、固定查询交替障碍、多组分配 | 固定 query 联合可行性、独立值优化仍存在的共享键下界、两头精确 minimax |
| 共享何时可行 | 信息与几何界、奇异尾部 | 深度路径、旧质量、稳定接收器 | 闭环增益、单头不可逆污染、精确 margin 和路径界 |
| 硬件资源前沿 | 持久状态与交互次数 | 可达态与读取接口 | 部分常驻 I/O、评分/均值吸收 iff、roofline 与固定预算扩张保真 |

按目前基础研究覆盖度排序，不是官方学术等级。两层分离严格限定在明确有限算术及投影档案预算下，不是任意 Transformer 的无条件电路下界。前三篇目录始终字节级锁定。《Perceptrons》是研究目标与方法标准，并非已经获得同等历史影响的声明。

## Author / 作者

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## 复现

    (cd studies/KVCacheFoundations && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheUniversal && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheContentAndComplexity && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheDynamicsAndIO && python verify.py && sha256sum -c SHA256SUMS)

四篇合计 **3,168,193 项精确支撑断言**。

均为独立研究稿，含 LaTeX、编译 PDF、精确证书、矢量图及原创性/证明审计。有限计算不替代解析证明。相关接口与证明前提严格区分，并不声称所有训练的 LastKV checkpoint 失败，亦未宣称达到《Perceptrons》的历史影响，仍需独立同行评审。
