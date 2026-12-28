# KV-Cache Foundations

Mathematical foundations of causal attention, layered key–value memory, cross-layer sharing, recurrent feedback, and long-context limits. Motivated by [LastKV](https://github.com/Zefan-Cai/LastKV) but studying mathematical interfaces rather than any particular trained checkpoint.

[简体中文](README.zh-CN.md)

## Research manuscripts

| Study | Manuscript and related files | Main question and results | Status | Level |
|---|---|---|---|---|
| **IV. Dynamics, Commit Timing, and IO Limits of KV-Cached Causal Attention** | [PDF](studies/KVCacheDynamicsAndIO/manuscript.pdf) · [LaTeX](studies/KVCacheDynamicsAndIO/manuscript.tex) · [Study](studies/KVCacheDynamicsAndIO/README.md) · [中文研究结论](studies/KVCacheDynamicsAndIO/研究结论.md) · [Novelty](studies/KVCacheDynamicsAndIO/novelty_audit.md) · [Proof audit](studies/KVCacheDynamicsAndIO/proof_audit.md) | Exact closed-loop and cache-contamination laws; matched oracle-free two-layer bidirectional separation at projected history width; Euclidean feedback 4 vs 3; fixed-query joint head-sharing minimax; partial-residency IO, absorption and resource–fidelity frontier. | Research draft; 863,796 exact supporting assertions. | **A** |
| **III. Content-Coupled KV Memory and the Complexity of Causal Attention** | [PDF](studies/KVCacheContentAndComplexity/manuscript.pdf) · [LaTeX](studies/KVCacheContentAndComplexity/manuscript.tex) · [Study](studies/KVCacheContentAndComplexity/README.md) · [中文研究结论](studies/KVCacheContentAndComplexity/研究结论.md) · [Novelty](studies/KVCacheContentAndComplexity/novelty_audit.md) · [Proof audit](studies/KVCacheContentAndComplexity/proof_audit.md) | Global content peak and feedback channel; explicit-table oracle-free matched three-layer separation; exact joint output-space affine and fixed-query obstructions; uniformly conditioned RMSNorm carrier and sharp depth/buffer stability. | Research draft; 828,068 exact supporting assertions. | **A** |
| **V. Query Revelation and Adaptive IO Limits of KV-Cached Attention** | [PDF](studies/KVCacheQueryRevelation/manuscript.pdf) · [LaTeX](studies/KVCacheQueryRevelation/manuscript.tex) · [Study](studies/KVCacheQueryRevelation/README.md) · [中文研究结论](studies/KVCacheQueryRevelation/研究结论.md) · [Novelty](studies/KVCacheQueryRevelation/novelty_audit.md) · [Proof audit](studies/KVCacheQueryRevelation/proof_audit.md) | Exact nonlinear-encoding adaptive access law; independent late queries vs vertical fusion; randomized precision–redundancy dimension bound; matching block tables; coarse accuracy and fixed-dimensional moment escapes. | Research draft; 3,120,850 exact supporting assertions. | **A** |
| **II. Adaptive, Invariant, and Shared KV Memory** | [PDF](studies/KVCacheUniversal/manuscript.pdf) · [LaTeX](studies/KVCacheUniversal/manuscript.tex) · [Study](studies/KVCacheUniversal/README.md) · [中文研究结论](studies/KVCacheUniversal/研究结论.md) · [Novelty](studies/KVCacheUniversal/novelty_audit.md) · [Proof audit](studies/KVCacheUniversal/proof_audit.md) | Exact adaptive minimax and Gaussian read design; invariant order vs streaming state; finite-word end-to-end cut and restricted reverse oracle separation; reachable-state dimensions, grouped normalizer-preserving compression and strong NP-hard allocation. | Research draft; 1,144,251 exact supporting assertions. | **A** |
| **I. The Mathematical Limits of KV-Cached Causal Attention** | [PDF](studies/KVCacheFoundations/manuscript.pdf) · [LaTeX](studies/KVCacheFoundations/manuscript.tex) · [Study](studies/KVCacheFoundations/README.md) · [中文研究结论](studies/KVCacheFoundations/研究结论.md) · [Novelty](studies/KVCacheFoundations/novelty_audit.md) · [Proof audit](studies/KVCacheFoundations/proof_audit.md) | Exact observable dimensions; nonlinear multi-view width and finite-bit cut; shared-key geometry; predictive/archive frontier; seam and RoPE algebra; robust retrieval and collective read conditioning; chunk dependency and credit transport. | Research draft; 332,078 exact supporting assertions. Historical directory byte-locked. | **B** |

## Executive theorem synthesis (Studies I–V)

| Foundation | Studies I–II: State, adaptation and grouping | Study III: Content, complexity and positive conditions | Study IV: Dynamics and IO | Study V: Adaptive IO |
|---|---|---|---|---|
| Observable state and memory | Active/passive dimension; finite-bit cut; adaptive full-ball and Gaussian minimax | Actual normalized reachable map, uniform inverse and operational bit lower bound | Two-layer independent key+value threshold recall cut; storage and lifetime-write ledger | Arbitrary nonlinear encoding; exact saturated-state fiber law |
| Read conditioning and feedback | Collective fixed-row budget, tight frames, bounded softmax, adaptive fixed-key laws | Sharp global content peak, box-noise capacity, NoPE moment collision | Joint Euclidean energy: exact two-use adaptive 4 vs nonadaptive 3; signal-ball and asymptotic bounds | Parity embedding and fine-precision truncation bound |
| Order and recurrence | Chunk graph depth; invariance; restricted oracle reverse separation | CPW three-layer explicit-table separation; forward two-layer upper and segment-doubling obstruction | Matched two-layer pre/post recurrent versus acyclic separation; pre/post timing is **not** itself class separation | Independent late-query vs simultaneous fusion; no new circuit separation |
| Joint output capacity | Raw key alignment, grouped normalizer-preserving rank | Free-probe affine SVD, fixed-line alternation, group allocation | Fixed query joint feasibility; independent-value shared-key obstruction; exact two-head minimax | Fixed-dimensional exact polynomial moment statistics |
| Positive sharing and fidelity | Geometric and information boundaries; spectral tails | Sharp depth and old-mass envelopes, stable receivers | Closed-loop amplification, irreversible one-head contamination, exact margin and coupled path laws | Mean-only random-query escape and uniform-error information packing |
| Hardware resource frontier | Persistent state and pair count | Distinguish true reachable state and read interface | Partial SRAM residence, score/mean absorption iff, explicit loop roofline and typed fixed-budget expansion | Exact expected traffic at saturation; redundant block lookup tradeoff |

**Level rubric (provisional internal assessment, not an external award):** SSS = historical architecture-defining benchmark (*Perceptrons*); S = field-defining breakthrough; A = substantial focused mathematical contribution; B = useful rigorous extension or synthesis; C = preliminary. No volume currently receives S or SSS, and the number of supporting checks is not a criterion. Ranked by foundational reach, then scope; Study V is focused on IO rather than a full architecture sweep. The exact two-layer result uses a declared finite arithmetic and projected history budget, not an unrestricted lower bound for arbitrary Transformers. Studies I–IV remain byte-locked. The five-volume series provides typed mathematical boundaries, not a claim of Perceptrons-level historical impact.

## Author

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## Reproduction

    (cd studies/KVCacheFoundations && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheUniversal && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheContentAndComplexity && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheDynamicsAndIO && python verify.py && sha256sum -c SHA256SUMS)
    (cd studies/KVCacheQueryRevelation && python verify.py && sha256sum -c SHA256SUMS)

Combined: **6,289,043 exact supporting assertions** across five studies; **155 SHA256 entries**.

Each study has its own complete source, compiled PDF, vector figures, exact verification output, hash manifest, and primary-source/proof audits; build with sh build.sh where supplied. Plot regeneration requires NumPy and Matplotlib. The theorems are analytic; finite checks are not formal verification. AI-assisted research manuscripts for independent review. No claims of universal empirical failure of LastKV checkpoints, priority for classical results, or Perceptrons-level historical impact.
