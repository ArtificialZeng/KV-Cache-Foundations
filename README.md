# KV-Cache Foundations

Mathematical foundations of causal attention, layered key–value memory, cross-layer sharing, recurrent feedback, and long-context limits. Motivated by [LastKV](https://github.com/Zefan-Cai/LastKV) but studying mathematical interfaces rather than any particular trained checkpoint.

[简体中文](README.zh-CN.md)

## Research manuscripts

| Study | Manuscript and related files | Main question and results | Status |
|---|---|---|---|
| **II. Adaptive, Invariant, and Shared KV Memory** | [PDF](studies/KVCacheUniversal/manuscript.pdf) · [LaTeX](studies/KVCacheUniversal/manuscript.tex) · [Study](studies/KVCacheUniversal/README.md) · [中文研究结论](studies/KVCacheUniversal/研究结论.md) · [Novelty](studies/KVCacheUniversal/novelty_audit.md) · [Proof audit](studies/KVCacheUniversal/proof_audit.md) | Exact adaptive minimax and Gaussian read design; invariant order vs streaming state; finite-word end-to-end cut and restricted reverse oracle separation; reachable-state dimensions, grouped normalizer-preserving compression and strong NP-hard allocation. | Research draft; 1,144,251 exact supporting assertions. |
| **I. The Mathematical Limits of KV-Cached Causal Attention** | [PDF](studies/KVCacheFoundations/manuscript.pdf) · [LaTeX](studies/KVCacheFoundations/manuscript.tex) · [Study](studies/KVCacheFoundations/README.md) · [中文研究结论](studies/KVCacheFoundations/研究结论.md) · [Novelty](studies/KVCacheFoundations/novelty_audit.md) · [Proof audit](studies/KVCacheFoundations/proof_audit.md) | Exact observable dimensions; nonlinear multi-view width and finite-bit cut; shared-key geometry; predictive/archive frontier; seam and RoPE algebra; robust retrieval and collective read conditioning; chunk dependency and credit transport. | Research draft; 332,078 exact supporting assertions. Historical directory byte-locked. |

## Theorem register by problem

| Problem | Study I | Study II |
|---|---|---|
| Exact state / robustness | Active n(dk+dv), passive (n−1)dk+n dv; local chart | Reachable raw vs passive dimension; actual causal continuation factorization |
| Capacity and joint layer geometry | Finite-bit cut and nonlinear width, shared key rank/JS | Full binary-logit finite-word realization at matched caps; exact grouped rank, joint latent/observation criterion |
| Read conditioning | Exact bounded-logit row spectral budget, Hadamard and all-subset tight frame | Adaptive deterministic error and Gaussian design exact equality, constant-archive derivative, prefix-local sparse adaptivity |
| Symmetry and order | Observable quotient and positional product-gain/phase caveats | Group average rank/head obstruction, orbit counts, exact partial-predicate and streaming-order distinctions |
| Recurrence & architecture | Direct reuse J(L−1)+1 graph depth, BPTT products | Typed local-oracle depth separation with same-chunk collapse and finite unrolling countermodel |
| Optimal sharing | Width and raw geometry bounds | Equal global spectrum but 2 vs 4 channel phase, exact quadratic grouping, normalizer correction, calibrated JS, strong NP-hard unrestricted vs greedy contiguous grouping |

## Author

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## Reproduction

    (cd studies/KVCacheFoundations && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheUniversal && python verify.py && sha256sum -c SHA256SUMS)

Each study has its own complete source, compiled PDF, vector figures, exact verification output, hash manifest, and primary-source/proof audits; build with sh build.sh where supplied. Plot regeneration requires NumPy and Matplotlib. The theorems are analytic; finite checks are not formal verification. AI-assisted research manuscripts for independent review. No claims of universal empirical failure of LastKV checkpoints, priority for classical results, or Perceptrons-level historical impact.
