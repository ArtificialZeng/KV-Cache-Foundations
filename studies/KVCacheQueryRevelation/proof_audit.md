# Counterexample-first proof audit — Study V

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

Two deliberate internal review passes were performed on the formal model, arguments, hypotheses, and the independently implemented finite certificates. These are self-audit passes, not independent human referee reports.

## Pass A — adversarial mathematical review

| Point tested | Correction / disposition |
|---|---|
| Does the raw-scan formula from IV prove an unrestricted IO wall? | No. Repeated query, stored subset table, and restricted moments disprove it. The new interface allows arbitrary encodings and free local computation, charging only actual slow reads. |
| Does bounded logit magnitude by itself force access? | No; constant-error average query has cheap sketch. The hard witness requires strict half-gap absolute precision and growing dimension. |
| Does the paired-token formula leak the archive through keys or masks? | Keys are public, query is independent; every bit enters only through paired signed values. Denominator depends only on mask. At the all-selected mask the half-gap endpoint is ambiguous; strict inequality retained. |
| Do irrational log scores make the witness oracle dependent? | Rational exponential weights are exact; a uniform score perturbation bound preserves a finite-precision margin. No unproved exact floating-point exponential is invoked. |
| Can a skipped cell be altered to another valid encoding? | Only at exact saturation and injectivity. Surjectivity is proved by counting, not assumed for redundant archives. The redundant result uses an entirely different dimension argument. |
| Does skipping a cell imply unchanged transcript with adaptive writes? | Yes for *initial* contents not observed. Rewriting before reading gives no access to the prior data. Proof is operation induction. We do not charge writes; read bound survives this relaxation. |
| Can arbitrary nonlinear fibers be rank less than word width? | No: 2^b distinct valid archives imply 2^b distinct differences. A binary subspace of rank d contains exactly 2^d elements. |
| Does affine-fiber equality suffice? | Not for exact sums. Binary-linear transform example has affine one-bit fibers but incurs local expected lower bound 5/4 instead of 1. Added real annihilator bound and exact binomial criterion. Also no claim that local conditions automatically yield an implementable globally optimal policy. |
| Is the exact worst-case bound simply a consequence of the mean? | No; worst-case uses full character dimension. The mean is below s, and one cannot assume the same worst query for every archive. |
| Is previous output a free side channel? | It must be counted if retained. Conditioning on past *outputs* would bias the archive distribution and invalidate the general randomized bound. Only past public masks and independent coins are fixed. |
| Does conditioning on earlier queries require all prefixes exact? | The saturation theorem is exact on every history, allowing a new injection proof before each block. The approximate bound does not require injectivity. |
| Are "random" encodings independent of archive? | Random coins independent; their use can depend on archive through encoding. Fix coins before using a common subspace; average afterward. Zero-error fixing uses a finite union of null sets. |
| Is a joint block always feasible with bounded hardware scratch? | No. We explicitly grant free block scratch; the optimal fused upper bound is for that model. No real GPU runtime statement. |

## Pass B — formal proof and arithmetic review

- Leaf expansion: arbitrary finite categorical basis uses one constant and 2^b−1 indicators; repeated and written-cell reads do not increase dependence on initial cells. Fast-state indicators multiply this basis. The dimension is an upper bound after restriction to the code image, not a count of valid transcripts.
- Projection: for each mask, bounded truncated sign has L2 norm at most one; trace of the projection in the complete parity-character basis is its dimension. Cauchy–Schwarz gives the square root, not the dimension ratio itself. Truncated paths return zero; failures among completed paths may contribute −1, so the loss is at most 2δ. The lower bound uses t+1 reads on T>t.
- Amortization: the same dimension applies for every fixed previous public query history and random seed; average over these and use positive-part convexity. Not conditioned on concealed past outputs.
- Block table: nonempty mask addresses only, integer counts ≤g, b≥ceil(log2(g+1)); occupancy formula counts distinct addresses and not multiplicity. For the factor-four result set z=2^(-g-b), use e^{m}, 1/ln2<3/2≤g/4, t≤m/4; D/2^n≤2^(-mg/4).
- Mean sketch: hypergeometric variance includes finite-population factor n−1. n=1 treated separately. Probability bound is over a uniform independently sampled mask, even for deterministic x. The 9/256 constant uses the denominator lower bound 4n and two factors 1/4; not claimed optimal for every mask size.
- Hamming packing: choose one direction of differing archive bits, at least half the total; uniform approximation requires separation strictly larger than 2ε. Greedy disjoint centers produce the bound using a covering argument; not a claim that balls of radius d−1 around them are disjoint.
- Taylor sketch: store both ordinary and mixed moments. Since denominator estimate is strictly positive by ζ<e^-A, quotient subtraction is valid. Fixed-point values and keys are stored via signed integers with public denominators; no unbounded-real compression trick. Precision, dimension and error tolerance are separate.
- Mathematical caveats: exact general redundancy optimum, adversarial constant-error per-query IO, fixed-low-width sharp IO, endogenous correlated query schedules, and pre-/post-final commit computational separation remain open here.

## Exact supporting checks

`verify.py` uses Python standard library only. It enumerates all 8! bijections for three-bit fiber identities, checks exact subset sums, computes optimal finite adaptive decision trees on a sampled family of encodings, checks Fourier orthogonality and dimension, exact finite binomial bounds, packing, multinomial and rational quotient identities. These are finite reproducibility certificates, not replacements for the proofs or claims of machine-certified general theorems. See `verification.txt` for the actual test transcript. LaTeX compiled three passes, with no error/undefined reference/overfull-box warning.
