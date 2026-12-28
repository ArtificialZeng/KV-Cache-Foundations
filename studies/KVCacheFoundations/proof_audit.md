# Proof audit — Study I

**Status:** analytical arguments and exact finite calibrations, not formal Lean proofs, independent external review, or verified mathematical priority. Every claimed general theorem has a proof in the manuscript. Verifiers exercise finite instances and algebraic identities, not the universal quantifiers.

| Result | Proof mechanism | Critical hypotheses / falsifier |
|---|---|---|
| Continuation quotient | Right-invariance under common append | Need entire continuation family and public clock/admissible continuation scope; marginal equality is insufficient. |
| Passive vs active head observability | Convolution identity; two controlled sentinel outputs; exponential-polynomial uniqueness | Passive translation, duplication, common convolution collisions; repeated keys only give summed value. Independently controllable query/append is an interface. |
| Sharp active/passive real dimensions | Invariance of domain; gauge-fixed Jacobian derivative rank; finite eval inverse function theorem | Free continuous distinct-key charts. Does not transfer automatically to discrete or fixed network reachable state. Infinite-precision discontinuous interleaving is a countermodel. |
| Robust chart | Local derivative lower bound; Borsuk–Ulam, covering volumes | Chart-specific constants, not dimension-uniform robust retrieval. |
| Contracted dependency depth | Count block nodes; reference source KV at input to L-th block | Direct reuse J(L−1)+1, final-output variant JL; no general circuit lower bound. L=1 has no deep feedback path. |
| Oracle ceiling | Deterministic bounded-total-query adversary and exact sequential path | Huge universe, oracle tables inaccessible except through queries, at most one round per block in the restricted comparison. Not all neural architectures. |
| Multi-view width | Top r+1 singular vectors, Borsuk–Ulam and truncated SVD | Continuous encoder, uniform Euclidean unit ball error. Not average nonlinear optimality. |
| Bit cut & distortion | Entropy, conditional Fano, Hamming cover and random codebook; one-bit antipodal formula | All history-dependent state counted. Fixed public data and independent coins. No universal linear floor for compressible tasks. |
| Shared-key exact rank & JS | Centered log probabilities, rank factorization, singular tail, JS visibility | Finite common-support query list, common keys, raw conditional distribution before residual. Arbitrary query embedding allowed. JS upper/lower depend on target probability floor; no semantic KL bound without decoder observability. |
| Dual use | Conditional entropy / point-mass KL; strict finite-point quantizer distortion | Independent predictor/archive, full density, finite alphabet, unrestricted quantizer class; no claim all prediction-optimal transformers forget. Spare bits can store archive in discrete model. |
| Gaussian frontier | Chain-rule converse, Gaussian test channel, random coding with typicality | Asymptotic block coding with independent samples; strict finite scalar optima are a distinct result. |
| Seam energy | Hilbert-space equality and optimal evenly spaced increments | Fixed endpoints and metric (B+1 transitions, floor Δ²/(B+1)); no universal probability or loss floor. |
| Visible JS, upper & lower | Convexity, probability floor, Hessian/centered logits | Fixed identical query/support; orthogonal changes and value-only perturbations invisible. Midpoint can double total JS; different checkpoint losses not the theorem. |
| RoPE–RMS | Matrix commutator and radial/tangential Jacobian, weighted parallelogram identity | Orthogonal rotary maps, gain products, epsilon and actual pairing. Unit equal-norm contraction only when appropriate weighted endpoints share radius. Logits can increase for some queries. |
| Dilution and robust read | Tight extreme logits; two-point Lipschitz and noise minimax | Error 1−p≤ε requires T−1≤ εe^(2A)/(1−ε), not reciprocal. Noiseless sign/known scaling can recover without concentrated mass. |
| BPTT | Exact product of possibly rectangular Jacobians; singular bounds, nonnormal countermodels | Append-only archive carries identity. Gradient route not same as informative gradient; spectral radius alone insufficient. |
| Work/memory | Exact evaluated causal pairs and logical storage counts; scheduling | Dense direct work Θ(T²), not universal algorithmic lower bound. Linear projection folding and structured constant-key prefix sums are counterexamples. |
| Collective read budget | Ratio-constrained probability row variance, singular values; Hadamard row orthogonality; exact probability cube endpoint maximization and subset tight frame | Fixed logits independent of scalar values, fixed probes, noise/readout model. At fixed κ and m=n−1 sharp √n order; exact finite-size optimum with all k-subsets; not a high-dimensional transformer theorem. |

## Audit corrections to the initial mandate

1. Full raw empirical KV state is not always minimal: repeated keys, translation gauge, common-convolution factors; multi-layer independent-chart dimension only if those charts are actually reachable and independently observed.
2. Direct reuse projects from the input to the last block, so the exact contracted path is J(L−1)+1 (not JL). Arbitrary intra-chunk lower bound is not justified; only the typed oracle restriction is proved.
3. All persistent bits matter, not just cache tensors. Fixed-head width alone does not enforce a finite capacity and the no-external-recomputation hypothesis matters.
4. Sharing does not necessarily erase channel information if hidden width suffices; common raw distribution and semantic output differ.
5. Prediction-optimal can preserve archives if available information budget and objective permit; conditional loss is precisely characterized rather than assumed.
6. Euclidean seam conservation is not loss conservation. Three-token JS counterexample is a direct disproof of an unqualified claim.
7. RMS weights separate Q/K; epsilon and cross-layer radii matter. Post-RoPE anisotropy depends on sum angle and product gains.
8. The mass threshold ratio was inverted. Robustness, margin or noise are needed to turn mass into failure. More numerical precision alone does not change exact softmax probabilities.
9. Dense explicit work and logical cache are resource accounting quantities; J-dependent training latency is not guaranteed wall time. A growing state has an identity block, nonnormal switching can explode despite nilpotent steps.
10. Benchmark performance and implementation overhead are descriptive evidence, not causal mathematical conclusions.

## Verification and limitations
Run `python verify.py` in this folder. The six chapter modules plus integrated checks use integers and fractions, including certified rational intervals for logarithms; no optimizer, neural checkpoint or arbitrary tolerance. Floating-point plotting is illustrative only. The exact numerical examples check finite cases, not theorem formalization. Source audit and prior-art comparators are in `novelty_audit.md`.

## Internal independent review
Two separate mathematical referee passes reviewed Chapters I–III and IV–VI, respectively. No fatal errors were found in the principal proof arguments; query indexing, moment assumption, log convention, degenerate κ=1, scheduled versus graph depth, and discrete rotation-angle scope were corrected. The review also supplied the exact finite-size collective budget tightening, now proved and checked. These are internal independent checks, not external peer review.
