# Study II — proof and counterexample audit

**Boundary:** Analytical theorems within explicit mathematical models, finite exact supporting computations, two independent internal mathematical referee passes. No external peer review or proof-assistant formalization.

## Theorem inventory and scope

| Result | Mechanism | Critical assumption / countermodel |
|---|---|---|
| Deterministic adaptive full-ball minimax | Freeze zero transcript; antipodal archives; same fixed matrix optimal via pseudoinverse and ball projection | Joint Euclidean read-noise budget, row choices depend only on previous responses, complete state/noise interface. Private randomness with an input selected before the random seed is not covered by pathwise witness; separate noiseless sphere lower. |
| Sharp finite-size spectral and Lipschitz budget | Probability ratio constrained row norm; all-subset tight frames; Hadamard economical designs | Not every fixed key dictionary or every head count admits the optimizing matrix; fixed feasible row sets required. |
| Gaussian adaptive risk/information | Conditional likelihood of adaptive rows fixed by complete transcript; full posterior inverse precision; pointwise fixed design extrema | Independent Gaussian prior and independent additive Gaussian read noise, no direct content leakage, constant designs feasible. Non-Gaussian sparse priors and expected-cost stopping not covered. |
| Constant-archive derivative | All scores stochastic; sum of probability derivatives cancels against constant value | Continuity at base archive, raw values, no side channel; local not global. Tied no-position keys erase label information by permutation. |
| Sparse escapes | Known spike, finite gap, prefix comparisons; binary labels unrestricted | Adaptive logarithmic versus linear nonadaptive only in the fixed ordered prefix-probe interface. General sparse nonadaptive binary code also logarithmic; noiseless one-read real encodings require growing precision. |
| Group averaging | Haar invariance and Jensen | Requires convex loss for deterministic average. Averaged logits may have high rank even modulo row constants; averaged sigmoid output need not be one affine sigmoid. Joint invariance is not separately invariant context. Infinite chunk translation not a compact group. |
| Histogram/necklace/Gram | Orbit counting, falling factorial, Burnside, Gram isometry with signed orientation | At boundary all invariant future targets; necklace quotient not necessarily append-merge state. SO(d) full-span orientation; unmarked permutations additional. |
| Threshold order and margins | Symmetric polynomial root counts; two-position collision pattern; exact linear-ratio max | Partial-predicate sums followed by a single threshold, not count of unrestricted nonlinear attention heads. Bounded final score is additional restriction. |
| Graph order and space | Path polynomial, parity switch gadget; partition distinguishability, padded INDEX | Fixed terminal k-hop, specified graph size and edge-input model; global connectivity only linear threshold-degree bounds, Bell streaming state. Public clock padded; no free history replay. |
| Actual full-KV finite-word recall | Independent input bits; quadratic address scores, causal fixed-point softmax, residual accumulator and ReLU selector to binary logits | Wide multi-field input, optional norm compensation, finite arithmetic and guards. Explicit submodel, not released trained weights. Total retained bits counted; strict positive logit floor if capacity below entropy. Not a theorem from raw r_old<Lr_kv by itself. |
| Typed reverse advantage and intra-chunk collapse | Nonadaptive batched local oracle-round adversary; recurrence commit with L≥2; block induction | Opaque local oracle tables, teacher forcing, no generated feedback, same-layer projection before same-layer oracle, one query in matched example. L≥T+1 permits ordinary sequential propagation including terminal; unrestricted finite unrolling invalidates resource-free incomparability. |
| Raw and passive reachable dimension | Locally Lipschitz image, derivative rank, invariance of domain, explicit projections | Raw versus translation-quotiented dimensions differ. Reachability not ambient tensor dimension; arbitrary reals/discontinuous codes do not give bit bounds. |
| Actual observable multilayer prefix | Independent continuation probes with invertible Vandermonde; stable local bound | Normalization-free causal submodel, fixed controls. Vandermonde inverse can be ill-conditioned; no uniform approximation rate in T. |
| Normalizer-preserving partition | Stacked rank; centered row-offset gauge or anchored exact logits; truncation and positivity-calibrated JS | Fixed token IDs and finite probes, arbitrary queries; row-specific reference and numerical normalizer distinction. JS is bounded above/below, not solved exactly for every target. Same global spectrum does not determine partition phase. |
| Joint values and incomplete readout | Column-space criterion, zero-sum read singular gains, image-space solution | Fixed value-output geometry or explicitly typed shared latent; raw rank can overstate output-observable width. Saturation example refutes unqualified tail lower without probability floor. |
| Group optimization complexity | Orthogonal centered rows reduce exact grouping to 3-PARTITION; hereditary rank and interval DP | Rational prescribed logits, one channel per layer, arbitrary general grouping vs contiguous. Strong NP-hardness in defined finite decision problem, not all compression algorithms. |

## Referee pass A (independent internal)

Reviewed Chapters I–III, including deterministic/Gaussian adaptive exact optimality, prefix sparse advantage, group and graph counting, finite-word realization. Main arguments survived. Required a nonadaptive batch of at most q local oracle queries in each layer; the matched example q=1 was unaffected. Also required positive Gaussian noise parameter and consistent row-budget notation. Corrected.

## Referee pass B (independent internal)

Reviewed reachable dimension, normalization caveats, actual causal continuation witness, grouped rank/JS and anchored normalizer, same spectrum counterexample, allocation complexity, and matched typed bridge. Main arguments survived. Added explicit centered unanchored JS lower comparison, clarified that arbitrary group inputs are layers, batched oracle queries, and final terminal read requires an additional layer when needed. Zero-error randomization reduction uses a finite set of oracle tables. Both passes checked math, not external publication novelty.

## Design corrections to the initial mandate

1. Arbitrary row feedback cannot beat optimal fixed deterministic full-ball readout under joint noise, but adaptive sparse prefix-local search really can outperform fixed prefix probes. With all rows unrestricted nonadaptive label coding can also be logarithmic; precision and query admissibility matter.
2. Fixed-logit range, rank and head count are not guaranteed invariant under group symmetrization. Compact Haar averaging can be carried out as a larger ensemble, not on the same cache for free. Centered softmax rank does not repair the average-rank countermodel for n≥3.
3. Parity threshold-degree n and one-bit sequential update coexist. One uniform head plus nonlinear lookup also suffices on finite binary inputs given precision. Pairwise collision order two can need much larger deterministic state. No universal order=heads correspondence.
4. Input entropy matters. Full cache's deterministic address words carry no extra entropy. The explicit forward mismatch is realized numbers, not the full ambient L×KV capacity bound.
5. Forward and reverse noninclusions in a common typed oracle-augmented finite resource family are not ordinary unrestricted Transformer class incomparability. Shared recurrence can be unrolled and a full-memory machine with appropriate edges simulates it.
6. Forced redundant dimension is an upper bound on a reachable image, not a constructive cheap online compression through a particular final layer. Passive translation gauge reduces only the passive chart.
7. Group-rank feasibility is exact at the finite-probe read, but a centered rank bound is insufficient for anchored numerical normalizers; preserve the scalar normalization or reserve a feature. Saturation can erase very large score defects. Optimal task outputs may ignore raw K or V features.
8. Total width and global singular spectrum do not determine group feasibility. Exact arbitrary partitioning is strongly NP-hard; contiguous groups have a different easy feasibility law.

## Reproducibility
Run python verify.py. Standard library integer, rational and rigorous interval checks; finite arithmetic softmax weights certified by Taylor enclosures, no neural checkpoint runs. Figure regeneration uses NumPy and Matplotlib for analytic illustrations only. The fresh public clone of Study I was verified before work and its exact blob preservation will be checked at upload. The new audit documents limitations of the primary-source and novelty claims.
