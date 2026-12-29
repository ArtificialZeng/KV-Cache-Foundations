# Addressing Order, Phase 21 — antithetic two-denominator closure and exact sparse-test polynomial leverage

**Regime and verdict: CONSTANT-OR-SUBLOG-H CLOSURE (not full polylog-H closure).** Let $T=2^m$, $m\ge16$, $M=m^2,m^3$ or fixed M, independent permutations, shared or axis-specific binary payloads, total common archive key dimension $d_k=2m$, $A=100m$, $p=10m+32$, grid $\Delta=T^{-4}$, strict surplus $d_v=O(\mathrm{polylog}\,T)$, $d_vp/(Mm)\to\infty$, randomized per-input $\varepsilon<1/10$, **fully payload-dependent** p-bit archive keys and arbitrary corresponding values, $H=H_{\mathrm{dec}}\ge2$ parallel exact-unrounded heads, affine or fixed-depth signed/residual ReLU final head, no bound on receiving rank ($r_d=T$ allowed). First $L_{\mathrm{prefill}}=0,L_{\mathrm{dec}}=1$, then $L_{\mathrm{prefill}}=L_{\mathrm{dec}}=1,C=T$ uniform/finite-lattice-state and Phase 20 colored hybrid sparse/state-probe prefill with arbitrary joint raw maps and writers. Theorem A (§3–4) gives the two-denominator wall at polylog resource budgets for $H=2$ (even two proportional denominator families with polylog total heads); Theorem B (§5–7) covers arbitrary distinct positive denominators for constant H and, at fixed depth with polylog other resources and the key-charge condition below, $D H^2 2^H\log m=o(m)$, e.g. $H\le(1-\eta)\log_2 m$ for fixed $\eta>0$ (log-log context growth). It uses exact limited-independence test families, an elementary polynomial-threshold stability lemma, fourth moments, and a lifted tensor-allocation law. Both results permit full label/payload dependence of keys across ALL heads. Key charge is $w/(Mb)=O(1)$ or in Theorem B small compared to the retained sample exponent; for record-local/base and uniform blocks $w=2b d_kp$, for hybrid affected-row arbitrary keys $w=2R_*d_kp$ as in Phase 20. Growing M covers base/uniform and Phase 20's small-incidence regimes; position-only keys also excluded at fixed M. Conservative sufficient nonvacuity for $H=2$ at Phase 20 ceilings: $m\ge16384$ for base, uniform, position or own-record keys and $m\ge65536$ for general hybrid content keys with $F_{\rm inc}\le4m,M=m^3$. For $3\le H\le4$ the general construction has a much larger sufficient $m\ge2^{28}$ ($T_0=2^{2^{28}}$), transparent inequalities in §7, NOT realistic length. General H polynomial in m, arbitrary rounded final decode, nonlattice analog states and arbitrary dense nonuniform prefill remain open. Full-context vs indexed-prefix restrictions and Phase 20's exact rounded-copy/smooth interface are preserved.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first: positive denominators are not harmless

All heads query one common key bank. We do not replicate $H d_k$ stored coordinates. As in Phases 19–20 the late query and decoder parameters are fixed by q and public seed. In the block version condition deterministically on label bank, checkpoint-preserving alternative payloads, and frozen outside records. Each archived row depends on at most one selected independent orientation $\omega_g$. Use all-input finite-word keys, exact exponential weights, arbitrary real readout gains and exact output signs.

### 1.1 Physical two-head witnesses

The following actual shared-bank calibration defeats denominator freezing, even with all relative per-row mass tiny. Let a control row have key zero, value 1 in one channel; all other values zero. Head 1 has zero query; its output is $1/T$. Head 2 reads scalar keys whose first coordinate is each nuisance row's independent sign. Choose a scalar score scale with $b=\exp(\text{scale})>1$ (e.g. $b=2$ for rational arithmetic; unit finite-word query gives $b=\exp(1/\sqrt{d_k})$, and the same proof). With $T$ even,
$$
 Z_2=B+\delta\sum_{i\ne0}\omega_i,\quad
 B=1+(T-1)(b+b^{-1})/2,\quad\delta=(b-b^{-1})/2.
$$
The affine readout $B O_2-T O_1=B/Z_2-1$ has sign opposite to the sum of the $T-1$ nuisance signs. That sum is never zero and each sign occurs with probability exactly 1/2. Freezing $Z_2$ to B gives the constant zero, wrong on exactly half the signs whichever tie is chosen. The relative rms perturbation of $Z_2$ is $\delta\sqrt{T-1}/B=O(T^{-1/2})$; each individual relative contrast mass is O(1/T). Raw keys and values are ordinary small grid words and scores bounded by 1 for the base-2 calibration; output coefficients are allowed exact reals. No huge stored exponent is needed. Hence missing all heavy denominator blocks does not justify sign-preserving approximation; arbitrary exact cancellation makes an arbitrarily small perturbation decisive.

Second, put value $\omega_i$ on the control row, zero elsewhere. Give a different row j the sign key $\omega_j$ and all others zero. Then $Z_2=B+\delta\omega_j$ with $B=T-1+(b+b^{-1})/2$, and
$$
 T O_1-B O_2=\delta\omega_i\omega_j/(B+\delta\omega_j).
$$
The cleared comparison has **zero singleton target coefficient**, but its mixed term carries the dependence on i. This is an exact XOR calibration, not all-axis retrieval: the nuisance sign also changes the answer. Fixing or decoupling nuisance can expose a target direction; merely erasing mixed coefficients cannot. With H=3 give three separate nuisance rows three coordinate sign-keys and use three corresponding head queries, plus one fixed control value 1. Then $Z_h=B+\delta\omega_h$; the comparison $-1+(B/3)\sum_h 1/Z_h$ clears to
$$
 -Z_1 Z_2 Z_3 + (B/3)(Z_1Z_2+Z_1Z_3+Z_2Z_3).
$$
Its cubic coefficient is $-\delta^3\ne0$. Antithetic negation leaves this odd cubic in the difference; the H=2 exact cancellation below cannot be extended by simply discarding cubic terms. All of these use one common key bank of dimension at most 3 and grid-valued keys/values; padding to the chosen surplus width and $d_k$ changes nothing. For finite-word queries use each unit coordinate as query, score scale $1/\sqrt{d_k}$; the same identities are symbolic in $b>1$. No rounded final read is asserted.

### 1.2 Escape screen

* For fixed M the old Phase 8 polynomial annihilator already escapes with enough exact-real parallel heads, using payload-independent keys included in the larger class. This is not a growing-axis construction; the head constants may be enormous and no rounded final claim follows.
* Redistributing small denominator weights or extreme signed output coefficients does yield exact cancellations, as above. This invalidates approximate freezing without a margin but gives no all-axis retrieval algorithm.
* Clearing all denominators is **exact**, not a small-variation approximation. Its degree is H even for general heads; cross terms may carry all pivotal signal. We found no growing-axis escape with constant heads or logarithmic-in-m heads. The arguments below prove such escapes impossible within explicitly quantified regimes, and do not assert full polylog-H coverage.
* At larger H the exact-cleared degree and stability budgets grow; a qualitative "degree H anticoncentration" invocation without handling errors, singleton coefficients and ReLU masks is insufficient. The following proof uses fully discrete inequalities and an exact algebraic lifting.

## 2. Preliminary: polynomial comparisons in a fixed affine carrier

Conditional on the augmented data from the appropriate Phase 18/20 complementary block coupling, orientations are independent fair and all block influence clusters are disjoint. In the base model a block is one record ($b=1,G=T$) and no pairing complication is necessary. For each head store unnormalized numerators for every coordinate of the first affine readout map (width $k_1$), and its denominator. For affine readout take $k_1=1$. The total statistic vector of dimension
$$
 h=H(k_1+1)+1
$$
(including an optional constant) is $x_q(\omega)=x_{q,0}+\sum_g\omega_g u_g(q)$. In a fixed hidden-mask history a subsequent threshold is an affine combination of first head outputs plus a constant; clearing the H positive denominators gives a polynomial $F_q(x)$ of degree at most H in these statistics. Earlier masks remain fixed in this surrogate, but the denominators themselves vary EXACTLY with orientations. This is valid for all legal sign inputs, irrespective of whether a fixed history is the actual history there. A constant tie convention is preserved by multiplication by a positive denominator.

Each group's vector across all q and h coordinates belongs, given its two counterfactual key banks, to a fixed linear space of dimension
$$
 s_0=2R_* d_v+1,\qquad w=2R_*d_kp
$$
bits of mark (here $R_*$ is the number of affected archive rows; base $R_*=1$, full uniform/lattice $R_*=b$, Phase 20 hybrid $R_*\le8bF_{\rm inc}$). The numerator contrasts are linear in two value banks, denominator contrasts fixed by the marks; adding one coordinate spans the affine offset. If archive keys are position-only use w=0, and for own-record keys in hybrid use $w=2b d_kp$ because all other own records are fixed. All terms defining the spaces are public q/head coefficients and marked keys, not checkpoint magnitudes. This count is NOT multiplied by H, since heads read the common bank. Actual coefficients are allowed to depend on all labels and augmentation. The proof below will allow arbitrary query-specific directions and not assume independent labels after choosing marks.

### 2.1 Discrete degree-d threshold stability, proved from scratch

Let $A_d(n)$ be the maximum total influence of the sign (with fixed ties) of a multilinear real polynomial of degree at most d on n independent fair signs. $A_0(n)=0$. For coordinate i let $g_i$ be the sign of the formal multilinear derivative $\partial_i P$ (choose fixed orientation when zero), a degree at most $d-1$ PTF on the other signs. Put $h_i(\xi)=\xi_i g_i(\xi_{-i})$. Conditional on the other signs, the comparison is monotone in the oriented sign, so its influence is exactly $\mathbb E[f h_i]$. For distinct i,j, condition on all other coordinates: the product $\mathbb E[h_i h_j\mid\xi_{-\{i,j\}}]$ factors into the two conditional first differences of $g_i,g_j$ (each 0 or ±1). Cauchy–Schwarz bounds its absolute expectation by $\sqrt{\operatorname{Inf}_j(g_i)\operatorname{Inf}_i(g_j)}$. Summing and applying $2\sqrt{xy}\le x+y$ gives
$$
 A_d(n)\le\sqrt{n+n A_{d-1}(n-1)}\le 2 n^{1-2^{-d}}\quad(d\ge1).
$$
The last inequality follows by induction (base d=1 gives $\sqrt n$; $1+2n^{1-2^{-(d-1)}}\le3n^{1-2^{-(d-1)}}$). The first Cauchy–Schwarz uses $\sum I_i=\mathbb E[f\sum h_i]$. Ties included; zero derivative implies zero influence.

Assign each variable independently to one of J bins. Resampling a particular bin has threshold disagreement probability at most
$$
 2J^{-2^{-d}}.                                                   \tag{1}
$$
To prove this, simulate each variable by two independent fair alternatives and its bin's orientation sign. Conditional on the alternatives and assignments the resulting polynomial in J orientations has degree at most d (reduce squared signs to 1). Flipping one bin is exactly the paired resampling law; exchangeability and the preceding influence bound give (1). This is elementary, no Gaussian approximation or imported PTF theorem. It holds also when a polynomial is restricted by previously fixed coordinates.

## 3. H=2: exact antithetic linearization, including deep ReLUs

For two varying denominators a fixed-history cleared comparison $F(x)$ is of degree at most 2. Write $x=x_0+v$ and the antithetic pair $x'=x_0-v$. Their difference satisfies
$$
 F(x_0+v)-F(x_0-v)=2\,\nabla F(x_0)^\top v.                       \tag{2}
$$
This is an exact polynomial identity (constant and all quadratic terms in v cancel, even in an ill-conditioned cancellation regime). For affine output on two opposite-sign target worlds, the signs of the cleared scores differ if both are correct, so the difference has the correct orientation sign. For deeper ReLU, the two worlds might have different masks; using the final difference with two unrelated masks would be invalid. The next reference construction solves this.

### 3.1 Shared nested reference procedure

Treat the final sign test as a last layer with one comparison; use D layers of tests, widths $k_1,\ldots,k_{D-1},k_D=1$ (for D=1 only the final comparator). Independently retain bin 1 from each of D nested random partitions of the nuisance blocks with bin counts $J_\nu$. Exclude the target block from every nuisance set. Let $S_0$ denote the final retained nuisance set; for tensor allocation we instead draw corresponding independent flags on ALL groups and condition the target on being retained. Other flags remain independent and the marginal of labels/seed/augmentation is unchanged by this condition.

Draw a reference history separately for the positive and negative target orientations. At stage $\nu$ fix all previous reference masks for that branch, and evaluate the new tests at the base nuisance signs outside the current retained bin, fresh independent fair signs inside it, and that fixed target sign. These are degree-at-most-H PTFs. Earlier references see actual signs only outside the earlier retained sets; after revealing them, actual signs in the still-retained set are independent fair. This reuses Phase 10's exact nested independence but now applies (1), not the affine influence lemma.

This procedure has a useful uniform property over a finite collection of tests. Each test world is a deterministic multiplication of the base signs in the FINAL retained nuisance set by signs depending on all bin assignments and q, not on actual orientations. Fix an enumeration up to a deterministic bound W on the number of such worlds, pad invalid indices with the identity transformation. For each branch and each world, the transformed nuisance signs within a prior retained set are joint fair even conditional on bin choices: multiplication is a bijection. Its outside signs are unchanged from the base, and its law conditional on prior reference data has the requisite independent signs. Hence comparison to the fresh stage reference distribution for each test index is exactly the resampling experiment of (1), even when its multipliers depend on the future bins. Union bound over both branches, W worlds (including the base), and tests yields mismatch probability at most
$$
 4 W\sum_{\nu=1}^D k_\nu J_\nu^{-2^{-H}}.                         \tag{3}
$$
If some test index is not used, identity padding leaves this bound valid. Do NOT condition on mask agreement. The probability bound concerns the selected reference surrogates; induction on layers shows that on their simultaneous agreement event actual masks equal the reference masks on all test worlds.

Suppose the two base worlds have different desired bits and both are correct (in Phase 19 base/uniform coupling probability $>0.79$, or Phase 20 eligible-class experiment $>0.67$). If all reference comparisons agree with the worlds, the branch histories differ no later than the final decision. Choose the FIRST reference divergence and one differing comparison at that layer. The preceding histories are identical in the two branches, hence the comparison is a common polynomial $F_q$ of degree≤H, with opposite reference signs for the two target orientations. It has those signs on every tested world with its corresponding target orientation. A fixed overall sign orients this comparison to the target orientation. The polynomial choice depends on outside signs, bins and reference data; these do not inspect any actual final retained signs for each branch. This solves the otherwise invalid same-mask assumption across branches. Ties cause no problem: two opposite threshold outcomes imply at least one is strict.

### 3.2 Sharper two-denominator dominance

For H=2 take just the identity and total antithetic multipliers on the FINAL retained signs including the target, and apply the above for both target branches. Use $J_\nu=(400D k_\nu)^4$, $P_*=\prod J_\nu$. Then (3) is at most $8/400=0.02$. Equation (2) for the selected comparison is an affine form in those independent signs, with a common direction in the exact h statistics, possibly depending on outside and reference data. Since the corresponding two tested outcomes are opposite, its oriented sign is that of the target. An arbitrary fixed tie rule is fine because the difference is strict on this event. The resulting success event has probability $>0.65$ even in the hybrid eligible-class experiment ($0.67-0.02$).

For clarity, conditional on all reference data and outside signs the original target and final nuisance signs are still independent fair; comparison choice is already fixed. If a linear form has no target coefficient, it predicts its sign with probability at most 1/2. Otherwise the discrete clipped small-ball lemma of Phase 9 §2.1 gives probability of correct target sign at most $1/2+2/\sqrt{L}$ when $\sum_{\rm nuis}\min(1,|c_g/c_i|^2)>L$. Recall the proof: for coefficients larger than the target magnitude, the conditional interval of width twice that magnitude gives an antichain and central-binomial bound $2/\sqrt n$; for the remaining coefficients use the triangular Fourier test and product of cosines to get $3a/\sigma$ on the closed interval; the better bound is $4/\sqrt L$ for a target-induced flip. For a sign predictor of a fair target, its advantage above 1/2 is half its signed pivotal probability, bounded by half the flip probability. If no possible h-direction has target dominance with $L=200^2$, all selected affine tests therefore have correctness at most 0.51. The good-profile probability exceeds $(0.65-0.51)/(1-0.51)>1/4$. This is an existence conclusion about a direction given labels, augmented data and retained groups, not about a particular reference-mask probability law.

Let $S$ be the independent retained group set including target flags, $n_0=G_c/P_*$, with $G_c$ the active class size (all G in the base/uniform model). Set $Y$ to the count of good queries targeting S divided by Mb. Average under the true query experiment, weighted by class and outside data as Phase 20, gives $\mathbb E[Y/n_0]>1/4$; conditional on each selected class, $n=|S|$ is binomial and the expected normalized contribution from $n\notin[n_0/2,2n_0]$ is at most $4/n_0$ by the same Chebyshev/Cauchy–Schwarz bound in Phase 19. For $n_{\min}\le n_0$ uniformly, $n_{\min}\ge128$, the probability of middle band and $Y\ge n/16$ exceeds $(1/4-1/16-4/128)/2=5/64>1/16$.

Now apply Phase 19 Theorem A conditional ONLY on original public seed, deterministic graph/class, outside raw records, and S. Independent residual permutations remain uniform on missing labels. The actual paired banks and checkpoints may depend arbitrarily on them; their values and local key marks are among the adversarial choices Theorem A already counts. This is precisely its clipped dominance problem with $\gamma=1/16,\ a=\lceil Mb/32\rceil,\ D_*=2MbL+1,\ k=\lfloor n/(32D_*)\rfloor$. If $n_{\min}\ge128D_*$ then $k\ge n/(64D_*)\ge n_{\min}/(128D_*)$ and $n/k\le64D_*$. Equation (5) of Phase 19 bounds the probability by the Nth power, $N=ka$, of
$$
 \mathcal B_2=
 \frac{32 e (1+L)s_0h}{k}(en/k)^{1/a}\,2^{(Mb+w)/a}.             \tag{4}
$$
If the upper base were $<1/16$ for all in-band S it contradicts the event just proved. Equivalently the necessary resource wall is
$$
 \boxed{s_0\ge
 \frac{n_{\min}}{65536\,eD_*h(1+L)}
 (64eD_*)^{-1/a}2^{-(Mb+w)/a}.}                                   \tag{5}
$$
Here $65536=128\cdot32\cdot16$, and $n_{\min}=G_{c,\min}/P_*$. For fixed-depth polylog resources and $w/(Mb)=O(1)$, RHS is $T/\operatorname{polylog}T$, contradicting $s_0\le2R_*d_v+1$ polylog. In particular H=2 is completely closed in the stated base and hybrid regimes with genuinely payload-dependent archive keys. This also works for arbitrarily many heads querying at most two proportionality families of orientation-dependent denominators (their positive proportionality constants may depend on q and fixed input data, not on orientations); combine numerators per family and clear only two denominators. Directions still allowed to use all head statistics. In general H≥3 distinct denominator functions there is no such algebraic reduction.

## 4. Exact scope of lifting to causal prefill

For the base set T groups of one raw record, no checkpoints, no coloring, target desired bit differs always, $R_*=1,w=2d_kp$. At every growing-axis M=m²,m³ the mark exponent in (4) is bounded independently of m. For position-only archive keys w=0 even M=1. General fixed M content keys are not excluded by the key-count law and the earlier parallel fixed-axis escape remains legal.

For uniform / lattice-state acyclic prefill use Phase 19 exact block increments and complementary pair coupling conditional on all labels (as in Phase 18 Theorem B). A polylog analysis block size $b\ge2^{16}B_0$ makes desired-bit agreement <1/100; each row varies in only its own block, $R_*=b$. For colored hybrid sparse/state-probe acyclic prefill from Phase 20 use its fixed-public influence graph on contiguous blocks and seed-weighted target eligibility law. At least 5/8 of positions eligible, per-branch error $\le(8/5)\varepsilon$, giving the $>0.67$ base-flip probability used above. Every affected archive row depends on at most one active orientation with $R_*\le8bF_{\rm inc}$, and the independent residual permutation distribution conditional on outside raw records is exactly the Phase 20 one. Then introduce the new bins independently. Exact prefill or actual rounded-copy/snapshot semantics are unchanged. There is no use of dependence on keys being payload-independent. For own-record content keys only b local keys can vary across active labels and payloads, hence $w=2b d_kp$; general influenced-row marks cost $2R_*d_kp$. So $F_{\rm inc}d_kp/M=O(1)$ suffices (e.g. logarithmic incidence, M=m³); at large incidence only the appropriate position/own-key regimes already match Phase 15. No arbitrary dense nonuniform prefill claim. If comparing chunk models, choose matched rounded-copy prefill on both sides and exact final readout; the positive Phase 15 multi-head key variant already lies within the allowed larger class.

## 5. General H — finite exact test family and a polynomial moment invariant

Antithetic (2) no longer linearizes $H\ge3$, so we use a new proof that works for every fixed H (and controlled growing H). It does not use Gaussian approximations or a black-box polynomial anticoncentration theorem.

### 5.1 Sparse final retained set and exact limited-independence evaluation

Let $G_c$ be the active group count (G or selected color class). Let
$$
 \alpha=\frac1{16 D H\,2^H},\qquad
 J=2^{\lceil(1-\alpha)\log_2G_c/D\rceil}.
$$
Use D nested stages with this same bin count J, one stage per hidden/final test layer as above. Then $P_*=J^D$ and $n_0=G_c/J^D$ satisfy
$$
 2^{-D}G_c^\alpha\le n_0\le G_c^\alpha.                          \tag{6}
$$
Conditional on target retention, the final retained set S including the target has size $n=1+\operatorname{Bin}(G_c-1,1/P_*)$. For $n_0\ge128$, $\Pr(n>2n_0)\le4/n_0\le1/32$ by variance and Chebyshev (mean $\le n_0+1$). Ignore such oversized sets in the useful witness event, not in the definition of the original input.

On n retained coordinates choose a finite 4H-wise independent family of sign multipliers. Elementary construction: greedily select n vectors $v_i$ in $\mathbb F_2^r$ such that no nonempty sum of at most $K=4H$ of them vanishes; exclude the sums of at most K−1 previously chosen vectors at the next step. There are at most $(2n)^K$ forbidden choices, so $r=\lceil K\log_2(2n)\rceil+1$ suffices (if n<K this overcounts harmlessly). Uniform $a\in\mathbb F_2^r$ gives multipliers $(-1)^{a\cdot v_i}$; every set of at most K signs is uniform because the corresponding rows are linearly independent. Include all $2^r\le4(2n)^K$ seeds, including the all-positive identity. This is a proof-only test family, not a modified decoder or extra inference access. It integrates exactly every multilinear moment through degree 4H on the sign cube. No finite field construction beyond binary vectors is needed.

For each test world multiply the base retained signs by one such pattern, with unretained signs unchanged. Use the reference procedure in §3.1 for both target branches, assessing all worlds and the bases. On $n\le2n_0$ the number of test worlds is at most
$$
 W= 2^{8H+2}G_c^{4H\alpha}.
$$
Round this bound upward if needed; equivalently the number of actual integer indices is at most its floor and identity padding may extend the finite list. The test-index transformation is independent of nuisance signs for each fixed bin realization. Thus (3), with an extra safe factor two for base tests, bounds the total mismatch probability by
$$
 8 W(k_{\rm tot}+1)J^{-2^{-H}}
 \le 2^{8H+5}(k_{\rm tot}+1)G_c^{-1/(2D\,2^H)}.                  \tag{7}
$$
Indeed $4H\alpha=1/(4D2^H)$ and $(1-\alpha)/(D2^H)-4H\alpha\ge1/(2D2^H)$. For oversized sets define all multipliers as identity in this union estimate; such profiles are excluded separately by (6). To justify (7) in the presence of future-bin dependence: for each fixed enumeration index and branch, conditional on all bins its multiplier transformation on actual retained signs is a bijection. The joint law of transformed inside signs and current bin assignment is therefore exactly fair signs independent of bins, conditional on earlier reference data (which only use outside signs and independent references). Comparing with the fresh stage reference has the law in (1). One can sum over the deterministic upper count of indices, padding invalid indices with the identity. No condition on actual mask matches or base correctness has been used in the stability bound.

Require the RHS of (7) at most $1/32$ uniformly over classes; this is the first explicit scaling condition. On the event that base target predictions are correct and different, all tests match their branch's reference history, and the sample is not oversized, the first-divergence comparison from §3.1 yields a SINGLE polynomial $P(\omega_S)$ of degree≤H (with the outside signs fixed), and a sign $\sigma=\pm1$ for which
$$
 \sigma\,\omega_i P(\omega_S)=|P(\omega_S)|
 \quad\text{on EVERY world in the test family}.                 \tag{8}
$$
The polynomial is nonzero on at least one tested world: opposite threshold outcomes require one strict nonzero (ties fixed), and the target's test signs include both orientations. This step is why simply subtracting different active-mask polynomials would not work. The chosen comparison can depend on references, base data and q, but the following moment identity holds for *any* polynomial of that degree, even chosen after seeing the test set. The success event in (8), conditional on target retention and averaged as before, has probability $>0.67-1/32-1/32>0.60$. No union over global checkpoints. We used stability to propagate correct base signs to the entire small test family, not a union bound of W independent prediction errors.

### 5.2 Exact fourth-moment calculation and singleton contrast dominance

Write the multilinear Fourier expansion of P on the retained sign cube as $P(\omega)=\sum_{|A|\le H}c_A\prod_{g\in A}\omega_g$ (reduce squared signs to 1). We supply an elementary real inequality; no distributional approximation.

For any degree-H polynomial on independent signs, $\|P\|_4\le3^{H/2}\|P\|_2$. Proof of the 2-to-4 noise inequality: decompose any function on n signs as $f=g+\xi_n h$. The Fourier multiplier $T_\rho$ acts by $\rho^{|A|}$, take $\rho=1/\sqrt3$. By induction on n, writing $G=T_\rho g, U=T_\rho h$ on n−1 signs,
$$
 \|T_\rho f\|_4^4
 =\mathbb E G^4+6\rho^2\mathbb E G^2 U^2+\rho^4\mathbb E U^4
 \le(\|g\|_2^2+\|h\|_2^2)^2.
$$
Use Cauchy–Schwarz for the middle term and $6\rho^2=2,\rho^4=1/9$. The base n=0 is equality. Apply this bound to $T_\rho^{-1}P$, whose L2 norm is at most $\rho^{-H}\|P\|_2$ by orthogonality of the sign characters. This proves the inequality from scratch.

The test-world distribution, for any fixed base sign vector, integrates exactly all moments through degree 4H. In particular $P^2$, $P^4$, and $\omega_g P$ have their true uniform expectations; this assertion holds for the selected polynomial without an independence requirement from the family. On the test distribution, interpolation by Hölder gives $\|P\|_2\le \|P\|_1^{1/3}\|P\|_4^{2/3}$. The L2 and L4 moments just noted coincide with the uniform ones, so $\|P\|_2\le3^H\mathbb E_{\rm test}|P|$. By (8), target singleton coefficient $c_{\{i\}}=\mathbb E[\omega_i P]$ has absolute value exactly $\mathbb E_{\rm test}|P|>0$. Parseval now gives the essential **unclipped** dominance:
$$
 \boxed{\sum_{g\in S}|c_{\{g\}}|^2\le\|P\|_2^2
       \le9^H|c_{\{i\}}|^2.}                                    \tag{9}
$$
This avoids a false unconditional L1-to-singleton claim: without (8), high sign accuracy on only most worlds need not control singleton coefficients (rare huge scores can dominate signed expectations). Our sparse family sign-stability step supplies exactly the all-world hypothesis for the *finite* moment test distribution, not a margin on the whole input cube.

### 5.3 Formal generating function: singleton coefficients stay local after tensor lifting

Although $P$ is not affine in orientations, its singleton coefficients have a remarkably useful representation. Write $P(\omega_S)=F(x_0+\sum_{g\in S}u_g(q)\omega_g)$, now $x_0$ includes the fixed outside signs; F is the selected cleared polynomial in h statistics of degree≤H. With a formal h-vector t, truncate all power series at total degree H. Then
$$
 \mathbb E_{\omega_S}\omega_g
 \exp\langle t,x_0+\sum_{j\in S}u_j(q)\omega_j\rangle
 =\underbrace{\exp\langle t,x_0\rangle
              \prod_{j\in S}\cosh\langle t,u_j(q)\rangle}_{C_q(t)}
    \tanh\langle t,u_g(q)\rangle .                               \tag{10}
$$
Direct proof: $\mathbb E e^{a\omega}=\cosh a$, $\mathbb E \omega e^{a\omega}=\sinh a$; divide the single factor by its formal series with constant term one. Exp, cosh and tanh here are only finite formal rational-coefficient series; no numerical approximation to scores. The coefficient of $t^\nu$ in the exponential gives $x^\nu/\nu!$, so there is a fixed linear functional $L_F$ on truncated series with $L_F(\exp\langle t,x\rangle)=F(x)$. Applying it to (10), absorbing $C_q$ into the direction, proves
$$
 c_{\{g\}}(q)=\sum_{\substack{r\le H\\r\ {\rm odd}}}
           d_{q,r}^{\top} u_g(q)^{\otimes r}.                   \tag{11}
$$
All $d_{q,r}$ may depend on the labels, all groups, polynomial, and outside signs, but are COMMON across g for the selected q. They are not local denominator estimates. In a fixed subspace of $s_0$ dimensions across all q, the pointwise r-fold tensor of one local vector is a linear image of its full r-fold tensor in that subspace, hence lies in a fixed space of dimension at most $s_0^r$. Concatenate odd powers; get a per-group feature space of dimension $s_{\rm lift}\le H s_0^H$ and per-query direction dimension $h_{\rm lift}\le H h^H$. Same key mark w; no new block information or global mark charged. The exact identity is not just a bound on the top-degree homogeneous part; repeated powers reduced on the sign cube are fully accounted for by the cosh product. This is how general degree-H cross terms become compatible with tensor allocation.

## 6. General H width law and admissible scaling

Under the stability and sample-size conditions (6)–(7), the useful event (9)–(11) has average probability $>0.60$ conditional on target retention in the actual query experiment (the hybrid worst case; base and uniform have more slack). The same normalized good-count argument as §3.2, with $Y/n_0>0.60$ in expectation and $n_{\min}\ge128$, gives probability $>1/8$ of $n_0/2\le n\le2n_0$ and at least nMb/4 good rows. This event uses the *unconditional* residual permutation law after conditioning on original public seed, position class, outside raw data and independent retained set S. All label-dependent checkpoints and polynomial directions have been absorbed in the arbitrary choices allowed by the tensor theorem.

In this case (9) is already untruncated: we need **no graph pruning of large terms** inside the tensor-allocation argument. At least n/8 groups have at least Mb/8 good queries. Pick $k=\lfloor n/8\rfloor\ge n/16\ge n_{\min}/32$ such groups and $a=\lceil Mb/8\rceil$ slots per group. Use Phase 19's exact allocation image lemma on (11), with row squared-norm factor $9^H$, lifted spaces and local key marks. The conditional probability for any fixed class and S is at most the Nth power, $N=ka$, of
$$
 \frac{8e\,9^H s_{\rm lift}h_{\rm lift}}{k}\,
          (en/k)^{1/a}\,2^{(Mb+w)/a}.
$$
This follows by the same independent permutation allocation count and tensor trace with a product of all selected target coefficients. Every good row has the untruncated norm bound on the whole retained S, hence on any selected subset; no interference-edge graph is required. Because $n/k\le16$, $a\ge Mb/8$, $e<4$, it is bounded by
$$
 \boxed{\mathcal B_H=
 \frac{2^{16} 9^H H^2(s_0 h)^H}{n_{\min}}\,
 2^{\,8(1+w/(Mb))}.}                                           \tag{12}
$$
If $\mathcal B_H<1/8$ for every allowed class, the preceding positive-probability event is impossible. In particular the exact constructive sufficient contradiction conditions are:
$$
\begin{gathered}
 n_{\min}\ge128,\qquad
 2^{8H+5}(k_{\rm tot}+1)G_{\min}^{-1/(2D2^H)}\le1/32,\quad
 n_{\min}=2^{-D}G_{\min}^{1/(16DH2^H)},\\
 n_{\min}>2^{20}\,9^H H^2(s_0 h)^H\,2^{\,8(1+w/(Mb))}.
                                                                    \tag{13}
\end{gathered}
$$
Using a lower bound on $n_{\min}$ only strengthens the test. Here $G_{\min}$ is a uniform lower bound on the chosen eligible class size ($G$ for base/uniform, $T/(8bq_0)$ for Phase 20), and $s_0,h$ upper bounds. This is a width/resource theorem for arbitrary distinct denominators, affine or fixed-depth ReLU/residual, not merely a model of degree-H scalar PTFs. It eliminates the proposed polylog-width solutions under its exact scaling. Its underlying quantitative loss is roughly retained groups $G^{\Theta(1/(DH2^H))}$ versus lifted dimension $(s_0h)^H$. No Gaussian approximation, no regularity or margin assumption, no denominator freezing and no checkpoint union.

In the Phase 19/20 regimes $G_{\min}=T/\operatorname{polylog}T$ and $s_0,h,k_{\rm tot}=\operatorname{polylog}T$, with $D=O(1)$ and key charge $w/(Mb)=O(1)$ (or a charge smaller than $\log_2 n_{\min}$). Both conditions hold asymptotically whenever
$$
 D H^2 2^H\log m=o(m).                                            \tag{14}
$$
Indeed $\log_2 n_{\min}\ge (m-O(\log m))/(16DH2^H)-D$, while (12)'s lifted-dimension log cost is $O(H\log m+H+\log H+w/(Mb))$ and the stability log cost is $O(H+\log m)$ compared to $\log_2 G_{\min}/(2D2^H)$. In particular every fixed H works, as does $H\le(1-\eta)\log_2 m$ for any fixed $\eta>0$, at fixed depth. At fixed M with arbitrary content marks the charge may diverge too quickly; position-only marks have zero cost. The base and uniform growing-axis regimes have $w/(Mb)=2d_kp/M=O(1)$, and the Phase 20 small-incidence hybrid/own-record-key variants have the already audited budgets. Condition (14) does NOT cover arbitrary H polynomial in m, nor the entire range $H=o(\log T/\log\log T)$. The exact residual obstruction to extending this proof is the exponentially weak PTF resampling exponent and many moment tests, together with the tax of degree-H tensor lifting; it is NOT a counterexample showing an escape for large H. No growing-axis large-H escape established. For each other fixed H, (13) is an explicit finite test; under the same numerical resource caps a very coarse sufficient endpoint is $m=2^{32+4H}$ for $H\ge3$, and larger m at fixed H. To see this, bound the more general last-test logarithm by $12316+43H+58H\log_2m+2\log_2H$ and the left logarithm by $(m-63-32\log_2m)/(80H2^H)-5$ (D≤5). At that endpoint the latter exceeds $2^{24}8^H/H-5$, which dominates the former (the former is below $2^{15}(H+1)^2$, and $8^H\ge H(H+1)^2$). The stability exponent test is weaker there; the left sides increase faster than their logarithmic costs. This additional endpoint is a conservative general-fixed-H certificate, not an optimal threshold.

## 7. Explicit thresholds and verification discipline

For a conservative example across the Phase 20 architecture ceilings take $F_{\rm inc}\le8m^7,r\le m^2,p_b\le p,d_v\le5m^5,H\le8m^7,D\le5,k_\nu\le m^{30}$ (use actual H in (13)), and power-of-two analysis block $b=2^{\lceil\log_2(2^{24}m^9)\rceil}\le2^{25}m^9$ for finite lattice state, or b=1 for base/pure sparse. Phase 20 gives $G_{\min}\ge T/(8bq_0)\ge T/(2^{63}m^{32})$ with $q_0\le2^{35}m^{23}$, $R_*\le2^{31}m^{16}$. Thus $s_0\le2^{35}m^{21}$, $h\le16m^{37}$, $k_{\rm tot}+1\le5m^{30}$ (total hidden+final comparisons). These bounds are deliberately conservative.

* **H=2 sharper theorem (5):** for $D\le5$, $P_*\le2^{220}m^{480}$ (four hidden layers and one final test), $n_{\min}\ge T/(2^{283}m^{512})$, $L=200^2<2^{16}$, $D_*\le2^{43}m^{12}$, $k\ge T/(2^{333}m^{524})$, $n/k\le2^{49}m^{12}$. Base (4) is bounded by $2^{395}m^{582}/T$ times $2^{51}m^{12}$ times $2^{(Mb+w)/a}$. For position keys w=0; uniform/base or own-record keys at growing axes have $w/(Mb)\le48$, so the last exponent is at most $32(1+48)=1568$. Thus upper base $\le2^{2014}m^{594}/T<1/16$ for $m\ge16384$ (since $2^m>2^{2018}m^{594}$). For general hybrid keys at $F_{\rm inc}\le4m,M=m^3$, $w/(Mb)\le1536$ so exponent $\le49184$ and base $\le2^{49630}m^{594}/T<1/16$ at $m\ge65536$ (check $2^m>2^{49634}m^{594}$). The n-min validity floors hold well before these thresholds. Exactly two denominator families can have many heads; use the same h cap and degree-two argument.
* **General H=3 or 4:** sufficient example $m\ge2^{28}$. Indeed $G_{\min}\ge 2^{m-63}/m^{32}$, $D H2^H\le320$ and $\log_2 n_{\min}\ge(m-63-32\log_2m)/5120-5$. The key bound $w/(Mb)\le1536$ includes both uniform and small-incidence hybrid content regimes above. The RHS log of the last test in (13) is at most $12489+232\log_2 m$: $H^2 9^H\le2^{17}$, $(s_0h)^H\le2^{156}m^{232}$, and $8(1+w/(Mb))\le12296$. At $m=2^{28}$ the lower log of n-min is greater than 52420, versus upper cost less than 18986. For (7) the exponent $(m-63-32\log_2m)/(2D2^H)$ dominates $8H+10+\log_2(k_{\rm tot}+1)\le45+30\log_2m$. Both inequalities improve thereafter by $\log_2(1+1/m)\le2/m$. These are intentionally huge sufficient finite thresholds, distinct from the validity of the exact inequalities or an optimal threshold. For any other H use (13) directly; (14) is the asymptotic consequence.

## 8. Boundary ledger

**What is closed**: the two-head payload-dependent denominator asterisk is removed at all prior finite-word state and matched rounded-copy prefill scopes; general constant H and the stated growing log-log range are also covered. No payload-independent-key assumption or receiving-rank bound. All comparisons are exact, all reference selection applied before conditioning on actual mask matches, all moments from finite sign families, no lookup error union over exponentially many worlds without stability. The tensor lifting is local per block conditional on its two key banks, not a tensorization over globally conditioned denominators or input label marks. The original Phase 19 allocation theorem remains the only allocation count.

**What remains open**: arbitrary distinct denominators for H growing faster than the sufficient scaling (14), in particular full polylog-H; unrestricted dense nonuniform causal prefill beyond finite state/rounded-copy/probe classes; arbitrary rounded final decode; analog states with no finite increment fibers; fixed M content keys without the stated mark budget, where the prior fixed-axis escape can apply. The lower theorem does not conflate full context and the Phase 15 A' balanced indexed prefix; Phase 20 eligibility weighting covers that promise exactly. The positive Phase 15 construction is a particular payload-independent-key model, which is only stronger evidence for a capacity advantage once its matching acyclic class enlarged to payload-dependent keys in the regimes above is excluded; no uniform-vs-nonuniform substitution.

There is no new genuine large-H escape. The cancellation, XOR and cubic witnesses refute particular candidate proofs, not the addressability conjecture at growing axes. A better polynomial threshold stability bound exploiting the special structure of products of positive affine denominators, or a different finite-moment extraction not exponential in degree, is the precise next H frontier. No paper factory, no empirical accuracy claim.

## 9. Reproducibility

Run python3 working/addressing_order/check_phase21.py. Exact standard-library checks verify rational multihead cancellation/XOR/cubic comparisons, the influence recurrence on small polynomial thresholds, limited independence and degree-4H moment equality, exact L2/L4 singleton dominance on certified sign worlds, formal cosh/tanh-equivalent coefficient identities and tensor-space compatibility, and finite numerical inequalities. Finite checks supplement the analytic proofs, not replace them. Previous studies and all earlier phases remain untouched.
