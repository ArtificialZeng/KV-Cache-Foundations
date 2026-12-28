# KV-Cache Foundations

Mathematical foundations of causal attention, layered key–value memory, cross-layer sharing, recurrent feedback, and long-context limits. The motivating architecture is [LastKV](https://github.com/Zefan-Cai/LastKV), but the scope is the mathematical interface rather than a particular trained checkpoint.

[简体中文](README.zh-CN.md)

## Research manuscripts

| Study | Manuscript and related files | Main question and results | Status |
|---|---|---|---|
| **I. The Mathematical Limits of KV-Cached Causal Attention** | [PDF](studies/KVCacheFoundations/manuscript.pdf) · [LaTeX](studies/KVCacheFoundations/manuscript.tex) · [Study](studies/KVCacheFoundations/README.md) · [中文研究结论](studies/KVCacheFoundations/研究结论.md) · [Novelty audit](studies/KVCacheFoundations/novelty_audit.md) · [Proof audit](studies/KVCacheFoundations/proof_audit.md) | Exact observable state dimensions; nonlinear multi-view width; finite-bit cut; shared-key geometry; predictive/archive frontier; seam and RoPE algebra; robust retrieval and collective read conditioning; chunk dependency and credit transport. | **Research draft, analytical proofs and reproducible checks; independent review pending.** |

## Main theorem register

| Chapter | Core exact result | Boundary |
|---|---|---|
| I | Passive attention equivalence via convolution; two active append probes recover grouped KV measures. Sharp free-chart continuous dimensions: active n(dk+dv), passive (n−1)dk+n dv. Direct-reuse graph depth J(L−1)+1. | Reachability is not task lower complexity; active probes require independent control. |
| II | Nonlinear minimax width σ_(r+1); finite-bit Fano/covering law and one-bit optimum; common-key exact centered-logit rank plus quantitative JS bounds. | Explicit joint views, no historical side channel, fixed conditional raw head interface. |
| III | All optimal finite-state mean-square encoders forget an independent archive under full-support predictor distribution. Exact Gaussian-block rate–distortion tradeoff. | Not all next-token-optimal transformers forget; block asymptotic frontier differs from scalar quantization. |
| IV | Seam energy ≥ Δ²/(B+1), conditional JS bounds; three-token JS counterexample. Exact post-RoPE product-gain and weighted RMS contraction identities. | Parameter mismatch need not imply output KL or a boundary loss spike. |
| V | Exact bounded-logit dilution threshold, two-point robust decoding, rectangular BPTT products, dense-work and storage taxonomy. | No universal quadratic lower bound for sparse/structured computation or universal gradient/precision collapse. |
| VI | Bounded row ratios imply collective read spectral budget; Hadamard probes attain the fixed-ratio scaling; all k-subsets attain the exact finite-size budget. | Fixed linear readouts of a scalar value archive, not arbitrary adaptive nonlinear attention. |

## Author

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## Reproduction

```sh
cd studies/KVCacheFoundations
python verify.py
sha256sum -c SHA256SUMS
# With standard TeX Live:
sh build.sh
# Optional figure regeneration (NumPy, Matplotlib):
python make_figures.py
```

All 332,078 finite supporting assertions passed with Python standard-library exact arithmetic, including rational log enclosures. The mathematical statements are proved analytically, not inferred from numerical experiments. Figures are analytic illustrations, not checkpoint benchmarks. See [source scope and primary literature](studies/KVCacheFoundations/novelty_audit.md) before interpreting the results.

Research status: AI-assisted research manuscript for independent mathematical review. No claim of historical priority, universal empirical checkpoint failure, or equivalence in impact to Minsky–Papert's *Perceptrons*.
