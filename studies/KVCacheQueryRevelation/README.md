# Study V — Query Revelation and Adaptive IO Limits of KV-Cached Attention

**Level: A (provisional, internal academic assessment; external review pending).**

[Manuscript PDF](manuscript.pdf) · [LaTeX](manuscript.tex) · [中文研究结论](研究结论.md) · [Novelty audit](novelty_audit.md) · [Proof audit](proof_audit.md)

| Result | Main exact statement | Boundary |
|---|---|---|
| Bounded-logit parity embedding | 2n tokens, readout 3 subset-sum/(4n+mask size) | Accuracy <3/(10n); key dimension grows |
| Exact nonlinear-encoding access | For r+bs=n, optimal p-query mean s(1−2^(−bp)); exact worst s | Every possible mask supported, zero error; arbitrary adaptive memory access |
| Revelation penalty | Sequential cost s Σ(1−2^(−bp_a)); same persistent bits | Independent uniform blocks; full lookahead granted block scratch |
| Fixed-encoding separation | Affine-fiber condition; real one-bit fiber collision fraction binom(h,a)/2^h | Necessary equality condition, not universal attainability |
| Robust redundancy | P(T≤t) ≤ 2δ + sqrt(min(1,D/2^n)), D=2^r Σ binom(s,j)(2^b−1)^j | Uniform independent masks/archive; arbitrary nonlinear encoding |
| Lookup upper / matching lower | m blocks, g bits, m(2^g−1) cells, worst m reads; >m/4 lower | b between ceil(log₂(g+1)) and g, g≥6 |
| Positive precision regimes | One-sum sketch O(1/n) mean-square error; fixed-dimensional exact moments | No constant-error universal IO bound; counterexample to naive extrapolation |
| Uniform accuracy packing | Linear state at fixed ε<3/40 | Storage, not traffic; all masks |

## Author

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## Reproduce

    python3 verify.py
    sha256sum -c SHA256SUMS
    sh build.sh
    python3 make_figures.py

Verification: **3,120,850 exact supporting assertions** (standard library). Plot generation requires NumPy and Matplotlib; the proof and verification do not. Figures illustrate analytical bounds, not model benchmarks. Build using a working pdfLaTeX installation. Studies I–IV preserved byte-for-byte.

The central result strengthens Study IV beyond a mandatory raw-scan model for this explicit attention family; it neither proves lower bounds for every trained model nor claims Perceptrons-level historical influence.
