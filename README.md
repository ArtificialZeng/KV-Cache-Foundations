# KV-Cache Foundations

Mathematical foundations of causal attention, layered key–value memory, cross-layer sharing, recurrent feedback, and long-context limits. Motivated by [LastKV](https://github.com/Zefan-Cai/LastKV) but studying mathematical interfaces rather than any particular trained checkpoint.

[简体中文](README.zh-CN.md)

## Research manuscripts

| Study | Manuscript and related files | Main question and results | Status |
|---|---|---|---|
| **III. Content-Coupled KV Memory and the Complexity of Causal Attention** | [PDF](studies/KVCacheContentAndComplexity/manuscript.pdf) · [LaTeX](studies/KVCacheContentAndComplexity/manuscript.tex) · [Study](studies/KVCacheContentAndComplexity/README.md) · [中文研究结论](studies/KVCacheContentAndComplexity/研究结论.md) · [Novelty](studies/KVCacheContentAndComplexity/novelty_audit.md) · [Proof audit](studies/KVCacheContentAndComplexity/proof_audit.md) | Global content peak and feedback channel; explicit-table oracle-free matched three-layer separation; exact joint output-space affine and fixed-query obstructions; uniformly conditioned RMSNorm carrier and sharp depth/buffer stability. | Research draft; 828,068 exact supporting assertions. |
| **II. Adaptive, Invariant, and Shared KV Memory** | [PDF](studies/KVCacheUniversal/manuscript.pdf) · [LaTeX](studies/KVCacheUniversal/manuscript.tex) · [Study](studies/KVCacheUniversal/README.md) · [中文研究结论](studies/KVCacheUniversal/研究结论.md) · [Novelty](studies/KVCacheUniversal/novelty_audit.md) · [Proof audit](studies/KVCacheUniversal/proof_audit.md) | Exact adaptive minimax and Gaussian read design; invariant order vs streaming state; finite-word end-to-end cut and restricted reverse oracle separation; reachable-state dimensions, grouped normalizer-preserving compression and strong NP-hard allocation. | Research draft; 1,144,251 exact supporting assertions. |
| **I. The Mathematical Limits of KV-Cached Causal Attention** | [PDF](studies/KVCacheFoundations/manuscript.pdf) · [LaTeX](studies/KVCacheFoundations/manuscript.tex) · [Study](studies/KVCacheFoundations/README.md) · [中文研究结论](studies/KVCacheFoundations/研究结论.md) · [Novelty](studies/KVCacheFoundations/novelty_audit.md) · [Proof audit](studies/KVCacheFoundations/proof_audit.md) | Exact observable dimensions; nonlinear multi-view width and finite-bit cut; shared-key geometry; predictive/archive frontier; seam and RoPE algebra; robust retrieval and collective read conditioning; chunk dependency and credit transport. | Research draft; 332,078 exact supporting assertions. Historical directory byte-locked. |

## Executive theorem synthesis (Studies I–III)

| Foundation | Study I: states and limits | Study II: adaptation and grouping | Study III: content, complexity and positive conditions |
|---|---|---|---|
| Observable state | Active/passive exact dimension; finite-bit cut | Reachable behavior vs raw map; exact full-ball/Gaussian adaptive reads | Actual pre-RMSNorm uniform inverse; constant-error bit lower bound |
| Read conditioning | Centered row budget, tight frames, bounded softmax | Exact adaptive minimax, Gaussian Bayes, sparse exceptions | Centered peak vs uncentered peak, peak-Gaussian feedback, box-noise exact capacity, multiset collision order |
| Order and recurrence | Chunk graph depth and BPTT products | Symmetry, order vs streaming memory, restricted oracle reverse separation | Explicit-table three-layer matched reverse separation via CPW; two-layer forward reader and intra-chunk identity |
| Shared output capacity | Raw cross-layer logit geometry and cuts | Normalizer-preserving grouped rank and fixed-value observation | Free-probe joint output affine SVD, strict fixed-query atom barrier, strong NP-complete grouping, latent lift criterion |
| Positive sharing | Single-token and geometric capacity boundaries | Calibrated singular-tail and exact contiguous grouping | Sharp depth path constants, exact old-mass envelope, projection mismatch and stable receivers |

The trilogy is ranked by current foundational reach, not by certified academic prestige. The strongest model separation is typed finite arithmetic, not a lower bound for arbitrary Transformers. Studies I and II remain historical, byte-locked.

## Author

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## Reproduction

    (cd studies/KVCacheFoundations && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheUniversal && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheContentAndComplexity && python verify.py && sha256sum -c SHA256SUMS)

Combined: **2,304,397 exact supporting assertions** across the three studies.

Each study has its own complete source, compiled PDF, vector figures, exact verification output, hash manifest, and primary-source/proof audits; build with sh build.sh where supplied. Plot regeneration requires NumPy and Matplotlib. The theorems are analytic; finite checks are not formal verification. AI-assisted research manuscripts for independent review. No claims of universal empirical failure of LastKV checkpoints, priority for classical results, or Perceptrons-level historical impact.
