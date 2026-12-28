# Proof audit and reproducibility — Study III

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

Two independent internal mathematical referee passes were conducted. They are independent reviews within this research workflow, not external academic refereeing. The manuscript contains the formal analytic proofs. Each exact check is a finite supporting assertion, not a substitute for the general proof.

## Referee A: CPW, normalized carrier and finite-channel bridge

- Matched CPW proof against primary v1 Definition 2.1, Equations 4–6, Section 3, Lemma 3.1 and Theorem 4.1. Verified reversed block order, late query components, four suffix tokens assigned to final player and all block partial sums; conservative reply budget is smaller even than the source's allowance.
- **Required correction:** quantifier is for each competing model there is a defeating input, not one common input for every model. Corrected. The exact recurrent construction succeeds on every admissible prompt. Address roles must be locally available; no data-dependent hidden masks or uncharged side channels.
- Checked pre-attention projection timing: layer three commits the already calculated state. No export of layer-three post-attention hidden result. The forward two-layer schedule marks the correct row in layer one and commits the mark and raw output before layer-two attention, but does not inherit the reversed CPW lower bound. Explicit deepest previous record remains available despite counted local buffer.
- Verified RMSNorm prefix cancellation and normalizer dependence, inverse infinity-norm bound, antipodal continuous-state obstruction, discrete packing, Fano, dyadic square-root/score enclosures and growing numerical range. The continuous proof is not treated as a fixed-precision map; binary finite arithmetic has a separate proof.
- Verified peak-limited box-noise transcript quantization, strict integer endpoint spacing, joint Euclidean sandwich, Gaussian cut and noise positivity. Clarified two-sided amplitude interpolation about a sign-symmetric centered extremizer.
- Independently checked extra moment-recovery proof: Cauchy bound for interpolating monic polynomials, root-neighborhood component counts with multiplicity, Newton identities, real constant-term perturbation, and sharp first nonzero power coefficient in bounded-query read. No claim of inverse estimate from arbitrary noisy finite queries.

## Referee B: global content, output, smoothness and communication

- Checked centered cube and Euclidean peaks, mean correction, sharp odd dimension, peak Gaussian entropy argument and compactness/strictness, bounded independent-coordinate variance and dependent isotropic counterexample. Clarified nondegenerate fixed-ratio conditions and almost-sure centered finite-moment condition.
- Verified finite local-key coding by explicit scale identification, Wasserstein coupling, position-mark TV and transcript KL. No equivalence to an arbitrary learned or position-aware query encoder.
- Confirmed free-probe simplex construction and exact squared affine tail, grouped strong NP-completeness via disjoint affine ranks, fixed-line numerator zero bound by Rolle, squared mismatch bound, stochastic/NMF closure vs exact strict positivity, bounded geometry and latent lifts. No direct implication from JS to optimized outputs; constrained stochastic approximation is not general signed exact feasibility.
- CPW reduction checked again, including primary allowance and parameter exponents. Same quantifier correction and deepest-record caveat flagged independently and incorporated.
- Checked path Laplacian eigenmodes, sharp l1 variation constants, greedily cut groups, balanced progression optimum, JS binary optimization and its quadratic coefficient, old-mass log-partition and exact secant envelope, TV scalar extrema, lower trajectories and Grönwall-type receiver stability. Empty old set is handled separately. Depth smoothness along the reference trajectory does not control receiver Jacobians.
- Referee B authored the normalized carrier originally; its independent review is attributed to Referee A, not to B's self-review.

## Adversarial control register

| Naive statement | Counterexample / correction |
|---|---|
| All bounded content reads have the centered peak | Constant archives reach the full value bound, even uniform weights. |
| Sign keys give order-one variance on independent tokens | Bounded differences retain the O(1/n) law for fixed local score maps on independent coordinates. Correlated balanced signs with a global magnitude have order-one variance, but a single read sees only that magnitude. |
| Gaussian-power expression is exact peak capacity | Its equality would require a nondegenerate Gaussian input, impossible at bounded peak. |
| An exact multiset observable is necessarily stably invertible | Constant key map sees only the mean; for identity keys, collision-scale pairs differ at moment order n. |
| Feedback breaks bounded scalar zero-error capacity | A causal interval-midpoint adversary quantizes all transcripts to K^M possibilities; fixed separated alphabet reaches it. |
| D tables always require D layers; two-layer recurrence proves generic hardness | Exact parallel segment doubling on reversed equal-domain maps. CPW uses distinct explicit product-domain inputs and late components. |
| LastKV exports a layer's post-attention result in that layer's cache | Cache projections precede attention; the proven compact recurrence uses a third layer to commit. |
| Every matched model fails at the same input | False; CPW forces a model-dependent counterexample. |
| High logit rank forces optimized value-output error | Constant values or free replacement values; exact affine SVD phase separates objectives. |
| Arbitrary exact signed free-probe single-group fitting is NP-hard | At wide free queries it is an affine-dimension test. Grouping is hard; stochastic zero-infimum is separately NP-hard. |
| Same hidden states imply identical K/V | Opposite projections at constant hidden state. Receiver-specific adapters remove this particular mismatch, at their actual latent budget. |
| A longer buffer guarantees small error | One old token can dominate unbounded scores; even bounded scores with many old tokens make old mass close to one. |
| Tiny layerwise errors entail tiny model errors | An unstable receiving map amplifies them; require explicitly bounded gains. |

## Machine verification

Use Python 3 standard library:

    python3 verify.py
    sha256sum -c SHA256SUMS

The main entry point runs integer/Fraction certificates, exact finite graph/table/address examples, rigorous rational enclosures and symbolic/coefficient recursions. The optional floating diagnostic in IV-A is not included in the exact assertion count; the logarithmic figures are analytic visualizations rather than proof certificates. The CPW theorem itself, entropy inequalities, compactness, Borsuk–Ulam, root continuity, Rolle and asymptotic path arguments are analytic results: finite checks only calibrate their parameters and explicit cases. See verification.txt for the exact counts. PDF build uses pdflatex.
