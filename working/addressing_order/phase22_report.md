# Addressing Order, Phase 22 — deterministic rounding, carry-bit escape mechanisms, and integer tensor allocation

**Regime and verdict: PARTIAL + EXACT OBSTRUCTION (a both-stage-rounded separation for a bounded-coordinate-cut interface, NOT full R-ReLU or R-Arb closure).** Let $T=2^m$, $m\ge16$, $M=m^2,m^3$ or fixed $1\le M\le m^3$, independent permutations and shared or axis-specific binary payloads, $d_k=2m$, $A=100m$, $p=10m+32$, $\Delta=T^{-4}$, ordinary grid words inside p bits, $d_v=O(\operatorname{polylog}T)$ with strict surplus $d_vp/(Mm)\to\infty$, $H_{\rm pre},H=H_{\rm dec}=O(\operatorname{polylog}T)$, randomized per-input $\varepsilon<1/10$ and **unrestricted $r_d=T$**. We test base $L_{\rm prefill}=0,L_{\rm dec}=1$ and acyclic $C=T,J=1,L_{\rm prefill}=L_{\rm dec}=1$ with Phase 20's exact functional sparse/rounded-copy plus lattice-state-probe interface, arbitrary joint finite-word raw maps and arbitrary nonlinear writers. Decode is deterministically nearest-grid rounded once per head coordinate, with no dither, margin or noise assumption. R-ReLU is the full constant-depth/polylog-width signed residual network on these words; R-Arb is arbitrary Boolean processing of all their bits. **Neither full class is settled.** §1 proves that two rounded coordinates and even an affine readout compute exact dense parity and arbitrary selected radix bits; it gives a single designated permutation-query witness with perfect target accuracy but maximal clipped interference in EVERY real affine direction. This is not an all-query retrieval escape. Theorem A (§2–4) proves a full-decode-rank width law for either readout whenever its relevant coordinate-cut budget is $B$ (including arbitrary Boolean functions of at most B scalar comparisons, or at most B attained-cell transitions on the orientation cube). It covers arbitrary real or grid values with legal p-bit final words, **all polylog H even with distinct payload-dependent denominators**, position keys at fixed M, own-record content keys at growing M and broader content keys at the stated key-mark budget. At Phase 15/20 caps with $B\le m^{30}$, sufficient nonvacuity is $m\ge4096$ (position/own-record growing-axis keys; $2048$ for pure copy with $B\le Hd_v$), or $m\ge16384$ (general content keys, $F\le4m,M=m^3$); $T_0=2^{2048}$, $2^{4096}$ or $2^{16384}$ respectively for the stated cases, not practical thresholds. §5 pairs this restricted lower with Phase 15 A/A' on **both** rounded stages using the same bounded-cut bit-recovery interface (full context or precisely the balanced prefix). It does not cover general signed ReLU on unrestricted rounded coordinates. Theorem B (§6) gives an independent exact **integer tensor allocation law** for arbitrary Boolean readout of additive parity features of the rounded words, including integer-aligned mixtures with label-dependent denominators, and a disclosed odd-denominator payload-dependent variant. Arbitrary carry coupling/nonlinear use of higher bits, unrestricted dense full-cross-cut-rank prefill, and nonlattice analog prefill remain open. Existing fixed-axis content-key rounded escapes persist (§1.5); no NEW fixed-M position-key or growing-M general rounded all-query escape is established.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first: the quantizer is a computational operation

Write $R_\Delta(x)=\Delta\,\operatorname{nearestinteger}(x/\Delta)$, with a fixed tie choice at each half-integer. It is monotone regardless of that choice. All substantive escapes below avoid ties. Values supplied to physical heads can be p-bit grid words throughout. We use bits $b_t=(1+z_t)/2$ and the stipulated exact softmax followed by this single rounding, not a rounded sum inside attention.

### 1.1 Arbitrarily small tails select opposite grid cells

Give two positions identical low-score keys and the other $T-2$ positions identical high-score keys (one coordinate suffices). Arrange positions in equal-score pairs. In every pair put values 0 and $\Delta$, except add $z\Delta$ to one of the two low positions. The exact baseline mean is $\Delta/2$, since every pair independently has that mean; the actual mean is $\Delta/2+z\Delta w_{\rm low}$. Both nearest words differ for $z=\pm1$ although $w_{\rm low}$ can be extremely small. For actual integer keys 0 and 1, take query coefficient $-\lfloor4m\sqrt{2m}\rfloor$ in that coordinate, with normalization $1/\sqrt{2m}$. Low score lies between $-4m$ and $-4m+1$, both within the cap; high score is zero. Since $e>2$, $w_{\rm low}<2T^{-4}/(T-2)$. All source values are grid words in $[-\Delta,2\Delta]$. Thus the perturbation can be much smaller than $\Delta/T$, yet rounding is exactly the sign of the low-weight signal. This is a physical score witness with finite integer query/key parameters.

For a many-cell version with uniform attention, set
$$
 x=\Delta S,\qquad y=\Delta(S+1/2+z/T)
$$
where $S=\sum_t S_t$ is any nonnegative integer sum of bounded local integers, and z is a distinguished sign. Store $T\Delta S_t$ in each first-coordinate row; in the second coordinate add $T\Delta/2$ at one public row and $z\Delta$ at the signal row. Then $R_\Delta(y)-R_\Delta(x)=\Delta\,\mathbf1[z=1]$ independently of S, including when S varies over $T^2$ or more cells. With local powers of two on $2m$ rows and remaining rows zero, $0\le S<T^2$, raw magnitudes are at most $T^3\Delta<T^{10}$. To solve only a designated label query rather than a position query, add the signal on whichever row carries that label (record locality suffices). This illustrates cancellation across cells, not retrieval for all queries.

### 1.2 Stronger obstruction: affine readout of two rounded coordinates gives exact parity

Let uniform attention produce
$$
 x=\Delta S,\qquad y=\Delta(S/2+1/4),\quad S=\sum_t n_t,\quad n_t\in\mathbb Z.
$$
Use raw coordinates $T\Delta n_t$ and $(T/2)\Delta n_t$, plus $T\Delta/4$ in the second coordinate at one fixed row. These are grid words for $m\ge2$. For every integer S, including negative integers,
$$
 2R_\Delta(y)-R_\Delta(x)=\Delta(S\bmod 2).                 \tag{1}
$$
For even $S=2a$, the second rounding returns $a\Delta$; for odd $S=2a+1$, it returns $(a+1)\Delta$; no tie occurs. One affine threshold at $\Delta/2$ recovers the parity. The exact **unrounded** pair is on a line; every nonconstant affine comparison there is just one threshold in S.

For $n_t=b_t$ this is dense parity of all T independent fair bits. Resample a public random bin, assigning each bit independently to one of J bins and replacing all bits in a chosen bin by fresh fair bits. If the bin is nonempty its old and new parities are independent, so the exact flip probability is
$$
 \frac{1-(1-1/J)^T}{2}.                                      \tag{2}
$$
For $J=\operatorname{polylog}T$ it tends to $1/2$, not zero; the Phase 9 or Phase 21 affine/PTF bin stability is false after rounding even for an affine postprocessor and a single head. No assumed small rounding error rescues it.

Now the more dangerous **perfect target** witness. Fix one public query $q_*=(j_*,u_*)$ and let $i$ be its actual inverse-permutation position. Set local integers $n_i=b_i$, $n_t=2c_t b_t$ for $t\ne i$, where all $c_t\ge1$ are fixed public positive integers. Each raw map decides the case by its own record label, not by an external inverse. Equation (1) recovers $b_i$ for every permutation and every payload. Take $2m+1$ public positions with coefficients $c_t=1,2,4,\ldots,2^{2m}$ and all other $c_t=1$. Removing the target loses at most one of these powers, so S spans at least $T^2$ different integer cells with $b_i$ fixed. Every individual raw magnitude is at most $2T^3\Delta+T\Delta<T^{10}$, and the sum S is $<5T^2$ at $m\ge16$. It fits the stipulated p-bit grid. For a nonzero direction on the unrounded carrier the target half-contrast in the S coordinate has magnitude $1/2$, whereas each nuisance magnitude is $c_t\ge1$; all contrasts in the two-coordinate carrier are proportional. Thus the clipped relative energy from every direction with nonzero target contrast is **exactly $T-1$**. This directly refutes a rounded analogue of Phase 19's necessary Euclidean selectivity, even when prediction agrees with the target with probability one, not merely when a classifier is pivotal. Padding unused coordinates to surplus width leaves the witness unchanged.

All heads in these examples have position-only keys (uniform uses zero scores). They are deliberately **one designated query** or parity of the whole input. The same uniform read cannot select every inverse-permutation position; §1.4 gives the entropy obstruction. Neither example claims a matched growing-axis escape.

### 1.3 Exact radix bits, not merely LSB, at constant depth

For an integer S and $1\le r\le m-1$, let
$$
 x=\Delta S,\qquad y=\Delta\left(S/2^r-(2^r-1)/2^{r+1}\right).
$$
The fractional position above the nearest-cell lower boundary for the quotient of S is strictly between 0 and 1: writing $S=2^r a+j$ with $0\le j<2^r$, we get $-1/2<(j/2^r)-(2^r-1)/2^{r+1}<1/2$. Hence
$$
 R_\Delta(y)=a\Delta,\qquad
 R_\Delta(x)-2^rR_\Delta(y)=j\Delta.                           \tag{3}
$$
A comparison at $(2^{r-1}-1/2)\Delta$ extracts bit $r-1$ of S. Uniform raw coordinates as above implement the scaling and the offset on the common grid because $2^{r+1}\mid T$. Coefficients $2^r\le T/2$ are ordinary polynomial-size parameters. As long as S and each local summand have the polynomial bound in §1.2, all words fit. Thus a two-coordinate R-ReLU (in fact affine) can bypass a one-dimensional ReLU run-count argument: the quantizer supplies the discontinuity at every cell. An arbitrary Boolean R-Arb can trivially extract any desired bit of one rounded integer; it does not thereby acquire more than p output bits.

If "arbitrary fixed tie convention" literally permits a different prescribed choice at every midpoint, the pair $(S\Delta+\Delta/2,S\Delta)$ can also implement any prescribed Boolean map of the cell index by taking their rounded difference. Usual ties-up, ties-down and ties-to-even are special choices; our (1)–(3) require none of this extra freedom. The comparison law below works for every fixed choice, including such cellwise conventions.

### 1.4 Uniform transcript and a genuinely full-rank finite-word testbed

Uniform weights and identical observation vectors for every label query (even with arbitrary causal writers and arbitrary real values) cannot solve the task at polylog width: conditional on the label bank, a common B-bit observation must enable all T independent shared bits to be predicted, by querying the first axis at each of its labels. For axis-specific bits use all MT bits. Let N be respectively T or MT. Conditional entropy subadditivity and the bit error bound give
$$
 B\ge N(1-h_2(\varepsilon)).
$$
Indeed a bit is determined by its estimate and error bit; conditional entropy of the latter is at most its binary entropy, and concavity averages errors. Condition on the public seed as well; the independent target bits still have entropy N, and per-input randomized accuracy supplies the claimed average. Thus the uniform gadget is not an all-query solution even with R-Arb. More generally, U predetermined distinct common rounded transcripts cost at most $U p H d_v$ bits. The lower is vacuous at U=T, so we cannot replace full-rank weights by uniform ones. It is also sharp to order for uniform R-Arb with M=1: for an integer block of at most $p-m-2$ consecutive labels, put $T\Delta\,2^{a}$ times the payload bit in that block coordinate, where a is the label offset within its block. Since labels form a permutation, the exact mean is the packed binary word with no carries; one arbitrary Boolean bit extraction answers each query. This uses $\lceil T/(p-m-2)\rceil$ coordinates, ordinary legal grid magnitude, and works for all permutations. At tiny T it can use only one word; at genuine long context it is not a polylog-width escape. With M axes, separate packed banks give the analogous $M\lceil T/(p-m-2)\rceil$ upper bound for uniform R-Arb, including axis-specific bits. This example is an entropy calibration, not a new lower or a statement about small ReLU bit readers.

For a physical dense full-rank family take binary positions $t,u\in\{0,1\}^m$. Use their sign codes in the first m of $2m$ coordinates, remaining coordinates zero. The ideal query scale $\sqrt{2m}\ln(2)/2$ gives
$$
 W_{u,t}=\frac{2^{\#\mathrm{matches}(u,t)}}{3^m}
 =\left(\frac13\begin{pmatrix}2&1\\1&2\end{pmatrix}\right)^{\otimes m}_{u,t}.
$$
Every entry positive, rank T by the product of the invertible $2\times2$ factors. Use actual query scale rounded to the nearest $\Delta$ (not an irrational stored word) and keep the integer keys. The true scores differ from ideal scores by at most $m\Delta/2$, and the normalized weight ratios are between $e^{-m\Delta}$ and $e^{m\Delta}$. The actual matrix is still the tensor power of a positive invertible two-by-two stochastic matrix (scale strictly positive); the score cap is satisfied.

Store $V_t=3^m \Delta n_t$, with signed integers $|n_t|\le T$. Ideal outputs divided by $\Delta$ are integers $\sum_t2^{\#\mathrm{matches}}n_t$. Actual deviations in grid units are at most $3^mT(e^{m\Delta}-1)\le2m/T<1/2$ for $m\ge16$, using $3^m<T^2$ and $e^x-1\le2x$ on $0\le x\le1/2$ (series). Thus the *rounded* functional matrix is exactly the displayed integer kernel on this raw family. All stored words obey p and polynomial range. Its LSB reads **only the complementary position** (coefficient odd only when zero matches). This is an identity-position lookup if the query is relabelled accordingly, not random-permutation label lookup. The higher bits do contain nontrivial carries and information from other locations; the checker tests optimal finite-word decoding of two concrete position-independent/dependent label/payload codings on the ideal $m=2$ toy: both have uniform-input Bayes error $71/256$ on the integer word, with LSB success $9/16$ and $1/2$ respectively. The ideal toy is not a claim that the finite-word perturbation bound starts at $m=2$, nor an exhaustive search of arbitrary encoders. The general full-rank R-Arb problem is not dismissed by an invalid common-transcript argument. This actual integer-kernel example is also a useful test of the modular law in §6.

Other attempted schemes: packing an entire query dictionary in a single integer costs exponentially many bits; an arbitrary per-query real linear combination cannot undo that for a common scalar transcript. Polynomial/CRT label indicators would need exact isolation of a target residue from nuisance terms; §6 excludes the additive binary-residue route even with different fixed subspaces and arbitrary decoder on such residues. Neither fact excludes genuinely nonlinear carries on distinct full-rank observations. We did not find a general growing-axis escape.

### 1.5 Do not forget the already-established fixed-axis positive cases

The one-axis content-key solution is immediate even with both roundings: put the Phase 15 sign code of the record's label in its key, query the same code, and store its payload bit. The score gap $>11m$ implies nuisance mass $<T^{-10}$, hence exact rounded extraction. It is record-local, and the acyclic prefill writer can just ignore its prefill observation. This solves M=1 with content-dependent keys, not the position-only test.

More generally Phase 5 §4.1–4.3's signed spherical replicas already use rounded readouts on the grid $2^{-(m+12)}$, with $M\le11$ in their stated regime and finite-size certificates. Our finer grid $2^{-4m}$ contains that dyadic stored-key/query grid for $m\ge16$ and reduces the output rounding error. In their proof (11)–(12), the good-event target weight $w_i\ge1/(2T)$ gives normalized rounding error at most $T\Delta=T^{-3}\le1/4096$, so their existing accuracy certificates apply unchanged, with surplus padding if needed. No new fixed-axis content-key obstruction or priority claim here. Phase 8's exact-real multihead annihilator is a different mechanism; we do not automatically assert its stability after rounding. The open question is growing axes, and the fixed-M **position-only** arbitrary dense decoder test.

## 2. A new quantizer invariant: coordinate-cut budget

Fix the public seed, all labels, the outside data and (in the causal setting) the coupled alternative strings and exact increments. The orientation coins are still independent fair signs; no label probability will later be conditioned on these auxiliary objects. For each q let a **coordinate cut** mean a comparison of one rounded scalar $O_{q,h,r}$ to a real threshold, with a fixed strict/non-strict choice. A budget B means that there is a list of at most B such comparisons whose binary answers determine the prediction on the entire conditional orientation cube. The list and the Boolean postprocessor may even depend on the fixed auxiliary objects; neither may depend on the realized orientations except through the comparison answers. We use this as a proof condition, not extra inputs available to a network.

There are several precise sufficient conditions.

* A public comparison front-end with B scalar cuts followed by an arbitrary Boolean function works, whatever the readout's internal complexity. Each cut can be implemented on grid inputs by a two-hinge ReLU ramp over one grid step. For integer $j=O/\Delta$, $[j-b+1]_+-[j-b]_+$ is exactly $\mathbf1[j\ge b]$.
* If the attained rounded values of coordinate $(h,r)$ on the fixed cube have cardinality $\ell_{q,h,r}$, B may be $\sum_{h,r}(\ell_{q,h,r}-1)$, regardless of how many cells were skipped between attained values. Put a cut after each attained value except the largest. These answers reconstruct the vector on that cube, hence this works for **every R-Arb**, and in particular full R-ReLU, when this sum is bounded. Any rounded exact point-copy decoder at fixed public addresses has at most two attained values per coordinate on the Phase 20 disjoint orientation clusters, even for arbitrary large or signed grid words. The condition is about attainable values, not numerical rank or deleting small weights.
* A network on a **single rounded scalar** with hidden widths $k_1,\ldots,k_{D-1}$ has at most $P=\prod_\nu(k_\nu+1)$ open affine intervals before its output, including linear residuals: each old interval contains at most one zero per next affine preactivation, unless identically zero, in which case no split. The final affine score and its fixed tie rule need at most $4P$ cuts on the ordered grid (split at breakpoints and at any interior zero, allowing the singleton boundary values). Thus all scalar R-ReLU with $P=T^{o(1)}$ are covered. This is not a theorem for multiple jointly rounded scalars; §1.2 is a counterexample to extending this count by counting regions on the unrounded line.
* A p-bit scalar always has at most $2^p$ possible words, but $B\le Hd_v(2^p-1)$ is far too large here. Even width-two affine postprocessing can require many cuts, as §1.2 shows. The bound on B is NOT a consequence of polylog network depth/width or of finite-word arithmetic alone.

Crucially a coordinate cut on a rounded scalar is EXACTLY a single scalar threshold of the unrounded observation at a grid half-boundary (or a constant test outside its range). If the rounded scalar must be at least $b\Delta$, the boundary is $(b-1/2)\Delta$, and the strictness is fixed by the midpoint tie choice there. Even if the grid is finitely saturated, internal cuts have this property. At head h, numerator $N_{q,h,r}$ and positive denominator $Z_{q,h}$, the test is therefore the sign of
$$
 N_{q,h,r}-(b-1/2)\Delta Z_{q,h}.                              \tag{4}
$$
Every such expression is AFFINE in the block orientations after fixing the alternatives. This is exact for **arbitrarily many distinct payload-dependent denominators**; no product of denominators is necessary because a coordinate cut uses just ONE head. One can decide the threshold strictness separately at each cut; small-ball below includes both exact boundary conventions. This avoids Phase 21's degree-H loss, but only for this explicit interface.

## 3. Theorem A — width law for bounded coordinate cuts

### 3.1 Orientation reduction and local marked carriers

For the base model use one raw row per group ($b=1$), all n=T groups, $R_*=1$ affected archive row per group, independent original payloads. Position-only or record-local key marks as below. For the acyclic causal model use precisely Phase 20 §2: public sparse raw position references and probes of exact finite-lattice prefix states at prescribed past endpoints, with at most F distinct positional references per writer including its own row. The prefill observations may be nearest-grid rounded (or exact when they are functions of those exact references). This is a functional assumption, not a rank assertion about actual dense weights.

For a state of $r$ lattice coordinates with integer coefficient bit bound $p_b$, exact increments in b-record blocks have alphabet of at most $2^{B_0}$ with $B_0=r d_v(p+p_b+\log_2 b+2)$. Choose a power of two $b\mid T$, $b\ge2^{16} B_0$; in pure sparse mode use $b=1$. Here b is a proof block, NOT the architecture chunk C. Use Phase 17/18's exact increment-preserving complementary coupling conditional on labels: each endpoint marginal is uniform in the increment fiber, their average disagreement fraction exceeds .99. For a brief derivation, couple a uniform fiber to the fair cube one bit at a time, paying expected mismatch $\le\sqrt{b D_F\ln2/2}$, from binary entropy curvature $1-h_2(q)\ge2(q-1/2)^2/\ln2$ and Cauchy–Schwarz. Use complementary fair cube draws for two such couplings, then average the fiber deficit $D_F$ over the increment alphabet (mean $\le B_0$). Their expected disagreement fraction is at least $1-\sqrt{2B_0\ln2/b}>.99$. Each block pair is independently drawn conditional on the actual labels. Choose its orientation by an independent fair sign. This preserves the original payload law and every completed selected increment. For sparse b=1 take exact opposites.

For clarity, the Phase 20 eligibility and coloring constants are repeated here. Form contiguous groups first. A group's influence set $I_g$ includes every receiving row with a raw reference or state endpoint in g. Total incidence $\le TF$. Delete groups with $|I_g|>8bF$ (fewer than $T/(8b)$); greedily color the conflict graph with
$$
 q_0=8bF(F-1)+1
$$
colors (each of at most $8bF$ affected rows belongs to at most F groups). Retain eligible complete groups inside a promised prefix occupying at least $7/8$ of the groups, then discard color classes smaller than $T/(8bq_0)$. At least $5/8$ of groups remain, and each class contains disjoint influence sets. Choose seed weighted by its eligible fraction and class by its number of eligible groups; conditioning on this position-only event does not bias the label permutations. Fix the outside raw records. The remaining labels are independent uniform bijections on the selected slots and the corresponding per-axis residual label sets. Each archive row depends on at most one orientation (completed earlier active increments have identical values; a state endpoint inside an active block can depend on just that block). Hence all numerators and denominators are affine in orientations, even with discontinuous writers. Write
$$
 n=G_c\ge n_{\min}=\frac{T}{8bq_0},\qquad R_*=8bF .            \tag{5}
$$
For the base case use the stronger $n_{\min}=T,R_*=1$. Both actual and target-flipped payload banks have the same original law conditional on seed, class and labels. Each branch has error $\le(8/5)\varepsilon$ averaged in the eligible experiment; the desired target value changes with probability $>.99$. Therefore the average pivotal probability of the *actual rounded decoder* on flipping the target group exceeds $.99-2(8/5)\varepsilon>.67$. In base it exceeds .8. This is an average, not a statement about every conditioning fiber. For axis-specific payloads it suffices to restrict to shared bits, valid under the required per-input guarantee.

Use the common real carrier with $h=H(d_v+1)$ coordinates per query: the unnormalized $d_v$ numerator contrasts and one denominator contrast for each head. Fix one or both alternative **key** banks in each affected group (all p-bit even if values are real). The vector $u_g$ of all these half-contrasts, as a function of all q, belongs to a fixed vector-valued real subspace of dimension $s_0$. Specifically
$$
 s_0=R_*d_v \quad\text{for payload-independent keys (parallel)},\qquad
 s_0=2R_*d_v+1 \quad\text{for payload-dependent keys (parallel)}.
$$
The numerator is linear in the one or two banks of group values once keys fixed; the one extra dimension is the fixed vector of all denominator contrasts, no matter H. Marks per group are
$$
 w=\begin{cases}
 0&\text{position-only keys},\\
 R_* d_k p&\text{general payload-independent keys},\\
 2R_* d_k p&\text{general payload-dependent keys}.
 \end{cases}
$$
For own-record-only keys use $b d_kp$ or $2b d_kp$, since all other affected rows have fixed own records. These marks are allowed to depend on the entire label bank, and the consequent carrier spaces are fixed given the public seed, class, outside records and proposed mark. Denominators need not be constant or concentrated: (4) reads off a query-dependent linear direction on this exact real carrier. No orientation-dependent key is allowed to escape the two-bank charge. Score magnitudes and value dynamic range are NOT used in this lower bound except that keys are finite words and final rounded observations legal.

### 3.2 From bounded cuts to clipped selectivity

We recall, with proof, the exact small-ball bound used in Phase 19: for an affine comparison of independent fair signs with target coefficient $a\ne0$, its target-flip probability is at most
$$
 \frac{4}{\sqrt{\sum_{g\ne i}\min(1,|c_g/a|^2)}}               \tag{6}
$$
(capped at one). Indeed the nuisance sum must lie in a closed interval of radius $|a|$. Orient the coefficients of magnitude strictly bigger than $|a|$ positively; their allowed subsets form an antichain since inclusion changes the sum by more than the interval width. Counting random maximal subset chains bounds their mass by the central binomial probability $\le2/\sqrt{n_{\rm big}}$ (for $n=2r$, $\binom{2r}r/4^r\le1/\sqrt{r+1}$ by induction using $(2r+1)/(2r+2)\le\sqrt{(r+1)/(r+2)}$; the odd central probability is no larger than the preceding even one). For the smaller coefficients of variance $\sigma^2$, use the nonnegative triangular Fourier kernel
$$
 \left(\frac{\sin(x/(2|a|))}{x/(2|a|)}\right)^2
 =\int_{-1/|a|}^{1/|a|}|a|(1-|a||t|)e^{itx}\,dt ,
$$
which exceeds $9/10$ for $|x|\le|a|$. Independence and $|\cos(c_gt)|\le e^{-(c_gt)^2/2}$ on this support give interval probability $<3|a|/\sigma$, by bounding the integral by the Gaussian integral; this is an analytic inequality for a discrete characteristic function, NOT a Gaussian approximation or Gaussian assumption. Conditioning on either set of coefficients gives these respective bounds. Their minimum is at most $4/\sqrt{n_{\rm big}+\sigma^2/a^2}$. Zero target coefficient cannot flip a comparison, including at ties.

Set $L=(32B)^2$ for integer $B\ge1$. Call q good if it admits a real direction $a_q$ on the carrier such that
$$
 v_i(q)=a_q^\top u_i(q)\ne0,\qquad
 \sum_{g\ne i}\min(1,|v_g(q)/v_i(q)|^2)\le L.
$$
On a cube where coordinate-cut budget is at most B, failure of goodness implies each cut flips with probability at most $4/\sqrt L=1/(8B)$; hence the final arbitrary Boolean prediction flips with probability at most $1/8$. This proof uses no union over cells not actually needed. It is enough that the budget condition holds on **at least $7/8$ of queries on average** in the eligible experiment, with average over labels, coupling, seed, class and target, before orientations. On the exceptional eighth use flip probability at most one. Since the average flip probability exceeds .67, the expected good fraction exceeds $.67-1/8-1/8=.42$. The event of at least a quarter good queries has probability $>.42-.25>1/8$. The count of all such possible good profiles must be bounded without conditioning on the auxiliary objects.

### 3.3 Allocation count and conclusion

We use the exact Phase 19 tensor lemma and repeat its counting mechanism to make the transfer explicit. With $\alpha=1/8$, good fraction $1/4$ implies at least $\alpha n$ groups have at least $\alpha Mb$ good slots. In these rich groups draw directed edges when a good row has nuisance magnitude greater than its target; outdegree $\le MbL$. The undirected average degree is $\le2MbL$; by taking a random ordering and retaining vertices preceding every neighbor, Cauchy–Schwarz gives an independent set of size at least the number of rich groups divided by $D_*=2MbL+1$. Choose $k=\lfloor n/(8D_*)\rfloor$ groups and $a=\lceil Mb/8\rceil$ slots in each. On the retained good rows, untruncated squared nuisance energy is bounded by L times target squared energy.

Fix groups, masks and proposed key marks. Condition ONLY on the unordered sets of labels in these fixed selected slots of each axis. Their allocation $\phi$ to the groups is uniform with number
$$
 |\mathcal F|=\prod_j N_j!/\prod_g n_{gj}!\ \ge\ (k/(8e))^{ka}.
$$
Here $n_{gj}$ are selected slot counts, $N_j=\sum_g n_{gj}$, $\sum_j N_j=ka$; the inequality uses $N_j!\ge(N_j/e)^{N_j}$, $n_{gj}!\le b^{n_{gj}}$ and convexity of $x\ln x$. Label-dependent key marks are NOT conditioned on; they are union-counted.

All products
$$
 Y_\phi=\prod_{q\text{ selected}} a_q^\top u_{\phi(q)}(q)
$$
lie in one fixed real linear image of the tensor product of a copies of each group space and one direction space per selected query. Its dimension is $\le(s_0h)^{ka}$, no dependence on actual label allocation or checkpoint. If $\phi_*$ is realized with the good energy bound, $\|Y\|_2^2\le(1+L)^{ka}|Y_{\phi_*}|^2$ by including all assignments in the product of rowwise squared sums. Each such allocation has projection leverage at least $(1+L)^{-ka}$ in the fixed image; summing projection diagonals bounds their count. Union over group sets, masks and marks gives
$$
 \Pr(\text{at least a quarter good})
 \le \binom nk\,2^{k(Mb+w)}
 \left[\frac{8e(1+L)s_0 h}{k}\right]^{ka}.                    \tag{7}
$$
This holds conditionally on the position-only class and the outside records; all label-dependent augmentations, admissible readout cuts and directions are adversarial choices in the count. No checkpoint union or false residual independence.

For $n_{\min}\ge32D_*$, use $k\ge n_{\min}/(32D_*)$, $n/k\le16D_*$, $\binom nk\le(en/k)^k$. If the following failed, the RHS of (7) would be below $1/8$, contradicting §3.2. Thus the necessary **Theorem A** is
$$
 \boxed{\displaystyle
 s_0\ge
 \frac{n_{\min}}{2048 e D_* h(1+L)}
 (16eD_*)^{-1/a}\,2^{-(Mb+w)/a}.}                             \tag{8}
$$
The same bound applies to the base model with its stronger n and R. For all polylog resources and $w/(Mb)=O(1)$ or $o(m)$, this excludes $B=T^{o(1)}$. More substantially, for $M=m^2,m^3$ (so $a\to\infty$), a successful polylog-width model has to violate the $7/8$-budget condition for $B=T^{1/4-\eta}$ for every fixed $\eta>0$ and sufficiently large m: $D_*(1+L)(16eD_*)^{1/a}$ scales as at most $T^{4(1/4-\eta)+o(1)}$. If $n_{\min}<32D_*$ then B was already $T^{1/2-o(1)}$. For fixed M with position keys and b=1 the same argument gives the conservative threshold $B=T^{1/6-\eta}$ using $a\ge1$. These are necessary LARGE CUT COMPLEXITY conditions for an escape, not a bound on actual numerical range or a sufficient escape mechanism.

## 4. Explicit applicability at the previous resource ceilings

Take $F\le8m^7$, $H\le8m^7$, $d_v\le5m^5$, $r\le m^2$, $p_b\le p$, $1\le M\le m^3$, $B\le m^{30}$. For state probes choose $b=2^{\lceil\log_2(2^{24}m^9)\rceil}\le2^{25}m^9$ (pure sparse b=1). At $m\ge512$, $\log_2 b+2\le m$, $p,p_b\le11m$, $B_0\le115m^8$, so $b\ge2^{16}B_0$. The resulting bounds, valid also for base and sparse, are
$$
 R_*\le2^{31}m^{16},\quad q_0\le2^{35}m^{23},\quad
 n_{\min}\ge T/(2^{63}m^{32}),\quad h\le2^6 m^{12},\quad s_0\le2^{35}m^{21},
$$
$$
 L\le2^{10}m^{60},\quad 1+L\le2^{11}m^{60},\quad
 D_*\le2^{37}m^{72},\quad k\ge T/(2^{105}m^{104}),\quad n/k\le2^{41}m^{72}.
$$
The k estimates require $2^m\ge2^{105}m^{104}$, verified at the thresholds below. Since $e<4$, the per-selected-slot upper base in (7), BEFORE the key-mark factor, is at most
$$
 \frac{2^{162}m^{197}}{T}\,(2^{43}m^{72})^{1/a}
 \le\frac{2^{205}m^{269}}{T}
 \le\frac{2^{208}m^{270}}{T}.
$$
Position keys have $(Mb+w)/a\le8$. For own-record keys (even payload-dependent) $d_kp/M\le24$ for $M=m^2,m^3,m\ge16$, so $(Mb+w)/a\le392$. Thus the base is at most $2^{600}m^{270}/T<1/16$ at $m\ge4096$. For general content keys, including two alternative banks at **every** receiving head, $F\le4m,M=m^3$ gives $w/(Mb)\le16F d_kp/M\le1536$, so the factor exponent is $\le12296$; the base is at most $2^{12504}m^{270}/T<1/16$ at $m\ge16384$. These inequalities follow at the endpoints by integer powers of two, and then strictly improve since $(1+1/m)^{270}<2$ (bound binomial terms by a geometric series). All thresholds include b dividing T and the stated floor constraints. Key marks are for the common key bank, not H separately stored key banks.

**Sharper threshold for the actual one-cut-per-coordinate, pure-copy comparison.** Set b=1 and $B\le Hd_v$ (not the larger $m^{30}$ budget). Under the same ceilings, $q_0\le2^{10}m^{14}$, $R_*\le2^6m^7$, $n_{\min}\ge T/(2^{13}m^{14})$, $s_0\le2^{10}m^{12}$, $h\le2^6m^{12}$, $L\le2^{22}m^{24}$ and $D_*\le2^{24}m^{27}$. Hence $k\ge T/(2^{42}m^{41})$, $n/k\le2^{28}m^{27}$ and the pre-key base in (7) is bounded by $2^{86}m^{89}(2^{30}m^{27})^{1/a}/T\le2^{116}m^{116}/T$. The own-record growing-axis allowance adds at most $2^{392}$, giving $2^{508}m^{116}/T<1/16$ from $m=2048$ onward (also sufficient for position keys). The general content-key threshold $16384$ still suffices. The base-only model can use these bounds too. This smaller threshold is only for that narrow budget; use $4096$ above for $B\le m^{30}$ and the full hybrid state-probe comparator.

These are deliberately conservative asymptotic thresholds; $2^{4096}$ is still unusable at physical context sizes. No numerical/empirical performance claim. The general content condition at larger F is not removed; at fixed M we exclude position keys but do not infer a wall for arbitrary content keys (the key charge can be vacuous); the exact $w/(Mb)$ charge in (8) must be checked.

## 5. Both-stage-rounded comparison, with the exact readout restriction exposed

Phase 15 §2.1 uses the score gap $>11m$ at public addresses, for every visible bank, including its own-label key perturbation. Its raw/arch page coordinates are bits (and known half-bits from the preceding blend). With p-bit raw grid words, Phase 20 §5 certifies exact point-copy after nearest-grid prefill: $2B_{\rm raw}(1-w_i)\le2^p\Delta T e^{-11m}<\Delta/2$, using $3^{22}<2^{35}$ and $e>8/3$. For the actual positive construction the decoded target bit or half-bit likewise lies on grid and its error is $<T^{-10}<\Delta/2$, hence the **rounded decode word is EXACTLY the addressed bit or half-bit**. This statement includes the raw tail and known blend correction. No use of the unrounded decode theorem.

The positive final readout can first extract one bit from every addressed coordinate by comparing at $1/2$ for a full bit or $1/4$ for a half-bit, with public known scaling. It may replace Phase 15's two-hinge saturator by the two-hinge grid comparison in §2; this agrees on every legal positive observation, uses the same number of layers and units, and polynomial coefficients $O(T^4)$. The remaining page-query circuit is a Boolean function of these recovered bits (plus public query). Its original probability guarantee remains unchanged. The cut count is $B\le H d_v\le40m^{12}<m^{30}$ at $m\ge16$. Alternatively, as a **functional** condition the positive's coordinate alphabet already has at most two attainable values, hence the same law allows any Boolean postprocessor. On the negative side we allow all softmax decoder ranks and all coordinate comparison lists up to $m^{30}$, not merely copy-address decode; arbitrary Boolean processing of the cut answers only enlarges the positive's post-bit circuit.

| Parameter | Phase 15 A full context | Phase 15 A' full context | Phase 15 A' balanced prefix | Acyclic comparator |
|---|---|---|---|---|
| C,J; layers | $C=2^{\lceil\log_2 m^6\rceil},J=T/C$; one prefill, one decode | same C,J | $C=2^{\lfloor m/2\rfloor},J=T/C$ | $C=T,J=1$; one prefill, one decode |
| Buffer/blend | $B_0=1$, half blend | same | same | same rule vacuous |
| Raw observation | public address, physical softmax, exact nearest-$\Delta$ copy of visible raw/committed/half-blended word | same | same | identical functional public point-copy interface, visible raw word only; also allowed additional exact sparse/state probes within F |
| Heads | $H_{\rm pre}=C+2m\le3m^6$, $H=2C+2m\le5m^6$ | $H_{\rm pre}\le3m$, $H\le3m^7$ incl. raw tail | $H_{\rm pre},H\le3m$ | identical ceilings per column |
| Keys/range | $d_k=2m,A=100m,p=10m+32$; position or own-label perturbation | same | same | identical budgets, position keys or own-record content keys (growing M); for A' $M=m^3$ even general payload-dependent parallel keys with $F\le4m$ |
| Values | $d_v\le5m^5$, strict surplus; bits | same | same | same width cap, arbitrary legal words or real archive values with legal rounded output |
| Writer | six affine layers incl. output, polylog width | same | same | arbitrary nonlinear writer, contains positive |
| BOTH roundings | nearest $\Delta=T^{-4}$ | same | same | nearest $\Delta=T^{-4}$, no dither/no margin |
| Decoder interface | bit-recovery coordinate comparisons then page circuit | same | same | at most $m^{30}$ coordinate cuts and arbitrary Boolean postprocessing (or the corresponding budget condition of §2), receiving rank unrestricted |
| Target task | all rows | all rows incl. raw tail | only $[0,T-mC-2b_{\rm page})$, $b_{\rm page}=2^{\lfloor\log_2m\rfloor}$ | identical per-column promise |
| Error/threshold | $\le1/64$ for each query/input, $m\ge96$ | same | same on promise | impossible at $\varepsilon<1/10$ for $m\ge4096$ or $16384$ as in §4; actual pure-copy bit budget $B\le Hd_v$ allows $2048$ for position/own-record keys |

At balanced C the omitted fraction $(mC+2b_{\rm page})/T$ is $o(1)$, $<1/8$ from m=96; as in Phase 20, the positive's uniform-query error over all positions is at most $1/64+$ that fraction, not worst-case correctness on the tail. Its eligible prefix is sufficient for the lower proof, and the averaged all-position comparison follows separately from the same eligible-mass argument. No full-context balanced claim.

**What exactly has been closed?** A both-stage-rounded chunk-visibility-only separation in the previously matched prefill interface **with a coordinate-cut/bit recovery decoder interface**. The lower is stronger than the positive in allowing arbitrary post-cut logic and even arbitrary payload-dependent parallel keys where the mark ratio permits. This includes the practical *construction* of Phase 15, but not all R-ReLU architectures of the same width and depth. The extra restriction is necessary to THIS proof: §1.2 is an affine, two-coordinate counterexample to its unrestricted small-ball premise. We do not call it the requested full R-ReLU both-stage closure.

## 6. Theorem B — integer tensor allocation for binary-residue channels

The previous counterexample suggests that a useful invariant for genuine modular codes should be arithmetic rather than Euclidean. We prove a second result which does not assume a bounded cut budget or bounded frequency of grid transitions. It rules out a broad **exact additive parity** escape, even with arbitrary Boolean decoding of multiple such features; it does not show that general rounding is additive modulo two.

### 6.1 A binary-residue separation lemma

Let $x_g=(1+\omega_g)/2$ be independent fair group bits. Conditional on the fixed labels and alternative data, suppose the decoder receives a binary feature vector
$$
 B_q(x)=b_q+\sum_g x_g C_{q,g}\pmod 2,\qquad C_{q,g}\in\mathbb Z^f.
$$
It may apply ANY map on this entire binary vector. We require that each coordinate of the integer coefficient vector be a real linear direction on the SAME fixed local group carrier $u_g(q)\in\mathbb R^h$, with direction allowed to depend on q, fixed labels and alternatives but common across g. This is a statement about channel structure; it will follow in several exact rounded models below. Values in the carrier can be arbitrary reals; the integer coefficients are not assumed to form an integer basis.

Write reductions modulo 2 in $\mathbb F_2^f$. If $\bar C_{q,i}$ belongs to the span of the other columns, the conditional distribution of $B_q$ is identical for $x_i=0$ and 1, since a linear map of independent fair binary bits is uniform over its image. More explicitly, every point in that image has exactly the same kernel multiplicity; shifting by a member of it preserves the uniform law. Thus no decoder from $B_q$ predicts a target bit which changes with orientation i with probability greater than $1/2$. If the target column is outside that span, extend a basis of the nuisance span by the target and then to the full space. The linear functional $\lambda_q$ that vanishes on the nuisance basis and takes value 1 on the target exists explicitly. Its coefficients are bits. Therefore high accuracy requires many queries with exact modular isolation:
$$
 v_i(q)\equiv1\pmod2,\qquad v_g(q)\equiv0\pmod2\quad(g\ne i),
 \qquad v_g(q)=\lambda_q^\top C_{q,g}\in\mathbb Z.             \tag{9}
$$
Each v is a query direction on the real carrier; no restriction on decoder complexity is used. In the eligible experiment, let the event E mean the coupled endpoints for the target agree, of probability $<.01$. On nonisolatable AND $E^c$, conditional error is $1/2$. Thus the expected fraction of isolatable queries exceeds $1-.01-2(8/5)\varepsilon>.67$. With probability $>1/8$ there are at least a quarter isolatable queries. This argument uses correctness and independent orientations, not pivotal probability (a dense parity can have influence one on every bit and still predict none of them).

### 6.2 The integer image lemma — no Euclidean dominance needed

Use the same real carrier spaces and labels/marks as in §3, rich-group selection with $\alpha=1/8$, $a=\lceil Mb/8\rceil$. There are no interference edges: take $k=\lfloor n/8\rfloor$ rich groups. Fix masks, proposed marks and unordered selected label sets exactly as before. Form the SAME tensor products $Y_\phi=\prod_q v_{\phi(q)}(q)$, now all integers. The fixed real image $\mathcal L$ still has dimension $\le(s_0 h)^{ka}$, even when the integer coefficients came from real normalization depending on all labels. By (9),
$$
 Y_{\phi_*}\equiv1\pmod2,\qquad Y_\phi\equiv0\pmod2
 \quad(\phi\ne\phi_*).
$$
Every certifiable allocation produces an **integer vector in $\mathcal L$** reducing to its own standard basis vector modulo 2. Any collection of such vectors is real-linearly independent: choose their distinct indicated coordinates as rows of a square minor; it reduces to the identity over $\mathbb F_2$, so its integer determinant is odd, hence nonzero over $\mathbb R$. This simple lattice argument avoids any need for the spaces or denominators to be rational, and avoids ill-posed reduction of real basis vectors modulo 2. In particular the number of certifiable allocations is at most $\dim\mathcal L$ itself. The identical proof counts isolation modulo any common prime, but the arbitrary Boolean decoder reduction in §6.1 specifically uses the fair binary group and is NOT asserted for arbitrary moduli.

As in (7), union over group sets, masks and mark tuples yields
$$
 \Pr(\text{quarter isolatable})
 \le\binom nk\,2^{k(Mb+w)}
      \left[\frac{8e s_0h}{k}\right]^{ka}.
$$
For $n_{\min}\ge32$, we obtain **Theorem B**
$$
 \boxed{\displaystyle
 s_0\ge\frac{n_{\min}}{2048 e h}
 (16e)^{-1/a}\,2^{-(Mb+w)/a}.}                                \tag{10}
$$
This is a characteristic-two alternative to Euclidean leverage, with no loss L or graph pruning and no bound on number of crossed cells. It even handles simultaneously different real subspaces, arbitrary per-query real scalings, arbitrary orientation-conditional auxiliary observations in the adversary's coefficient selection, and the local key mark cost. The actual decoder must only see the specified binary features (and fixed public query parameters); we do not grant it orientation-dependent auxiliary inputs. The constants of §4 with $D_*=1,1+L=1$ are more than sufficient for nonvacuity. As always the auxiliary objects are not conditioned on in the allocation probability.

### 6.3 Exact connection to physical rounded attention

Here are concrete covered cases; scope matters.

1. **Payload-independent keys, integer-aligned mixtures.** Suppose each unrounded observation coordinate on the fixed cube is an integer multiple of $\Delta$, and decoder sees its LSB, for any or all heads/coordinates (arbitrary Boolean map of the LSB vector). The positive denominator $Z_h(q)$ is fixed over orientations but can depend arbitrarily on all labels. The integer contrast between the two alternative group contributions is the unnormalized numerator difference divided by $\Delta Z_h(q)$. It is integer: the two total observations obtained by flipping just this group differ by that exact amount. The common real carrier consists of these unnormalized numerator differences, with $s_0=R_*d_v$ and $h=Hd_v$; the query directions incorporate $1/(\Delta Z_h(q))$ and the bit selector coefficients. This is precisely why the integer image lemma works even though we cannot reduce the label-dependent denominators modulo two. Neither the real numerator subspaces nor the actual $Z_h$ have to be rational. The argument allows arbitrary real stored values as long as the aligned observation property holds. The actual key mark budget is the one in §3.

2. **Integer increments without alignment.** If every contrast is a grid integer, the baseline may be off-grid; whenever the rounding commutes with adding these integers, the same additive feature identity holds. This is automatic away from exact half-grid ties, and for translation-equivariant ties-up/down. For ties-to-even at an exact half-grid all rounded LSBs are simply zero; these coordinates can be omitted. We do NOT assert translation-equivariance for an arbitrary cellwise tie convention. The exact alignment case has no such issue.

3. **Higher bit extraction with divisible increments only.** If the rounded scalar is integer-affine on the cube and all its group increments are divisible by $2^r$ in grid units, its bit r is the parity of the integer quotient after dropping the constant low remainder. It is again an additive binary feature with integer coefficients (the query direction absorbs $2^{-r}$). Any collection of such bits, even with different query-specific r, is covered. This is a no-carry condition on the relevant bits, not a representation of all high bits of arbitrary integer sums. It directly covers attempts to solve retrieval by additive modular isolation of the kind in (1) or (3) where the selected bits obey the divisibility condition.

4. **Parallel payload-dependent keys, exact odd-denominator variant.** For each q,h suppose there is a PUBLIC positive scalar $c_{qh}$ so that every legal score exponential times $c_{qh}$ is an integer $A_{qht}$, and their sum $Z'_{qh}$ is odd for every legal input. Suppose stored values are grid integer words and the exact head outputs are grid integers on the cube. Then in $\mathbb Z/2\mathbb Z$, $Z'_{qh} (O_{qh,r}/\Delta)=\sum_t A_{qht}(V_{t,r}/\Delta)$ and the odd denominator becomes 1. Hence LSB features are affine in orientation with integer coefficient differences directly from these numerator banks; they lie in the same two-bank real carrier, now with the public scaling $c_{qh}/\Delta$. The real direction is fixed across groups, and marks charge both alternative key banks. This is a conditional arithmetic class, **not** true for all finite-word keys or general real softmax. One cannot simply reduce irrational exponential weights modulo two or divide by an even denominator.

5. **Rounded functional lattice kernels.** More generally if the actual rounded output on all inputs is EXACTLY a specified integer-affine observation with a fixed/common marked real local carrier, the result concerns that rounded observation, not its analog implementation. The dense full-rank finite-word physical family in §1.4 is an example on the given scaled lattice raw values. It is covered despite its actual unrounded finite-word query perturbation. A bounded score or tiny difference alone is insufficient to establish such a functional equality (see §1.1).

All of these lift verbatim from record-local base to Phase 19/20 causal prefill using the same exact group orientation construction. In particular arbitrary nonlinear *within-group* writers do not compromise the binary lemma: the two alternative archive banks per group were fixed before orientation sampling. At full decode rank, the no-carry binary modular mechanism alone is no escape, even for R-Arb on the whole collection of these bits.

### 6.4 Exact remaining obstruction: general carries are not additive

Even with uniform weights and ordinary grid words, one scalar
$$
 R_\Delta\!\left(\frac{3\Delta}{8}(x_1+x_2)\right)/\Delta
 =x_1x_2
$$
for bits $x_1,x_2$, with no ties. Store $3T\Delta x_i/8$ at the two positions and zero elsewhere, so this is physical for $m\ge3$. Its LSB is AND, not affine over $\mathbb F_2$. Also even an EXACT integer sum $x_1+x_2$ has its second bit equal to AND. Thus general R-Arb cannot be reduced to Boolean processing of additive LSB channels without an extra proof, and general R-ReLU can already exploit exact radix bits (§1.3). At a nonlattice analog weight, carries can couple arbitrarily many orientation groups (parity is already enough to destroy real PTF stability). Integer image counting applies to integer products of linear group contrasts, not to a nonlinear rounded-bit contrast that depends on all other orientations.

For a single integer-additive scalar observation with coefficients $d_g$, exact recovery of target x_i on all orientations is equivalent to disjointness of the nuisance subset-sum supports $S$ and $S+d_i$; for error $\varepsilon$ the optimal success is $(1+\operatorname{TV}(\mu,\mu+d_i))/2$, with $\mu$ the nuisance-sum law and equal priors. These follow respectively from disjoint sets of possible observations and choosing the more likely posterior bit at each word. Nonzero modular characters and Euclidean threshold dominance are two different sufficient mechanisms, neither established as necessary in general. The shift-TV law for vectors is the same. A possible next mathematical target is a local-subspace-compatible structural certificate for large translation TV of lattice subset sums (including arbitrary carries), with enough uniformity in q to preserve tensor allocation. Do not presume such a certificate is a low-degree PTF, a residue of one linear functional, or a bound on visited cells.

## 7. Boundaries and conclusion

| Case | Result in this phase |
|---|---|
| Full R-Arb on a common uniform rounded transcript | Entropy wall; does not handle distinct full-rank responses. |
| General R-Arb on a full-rank rounded bank | Open; tested exact physical tensor kernel, ordinary range, positional and local-label coding. |
| Full R-ReLU on multiple rounded coordinates | Open for random-permutation all-query retrieval; exact affine parity/radix witnesses kill naive stability/dominance transfer. |
| Scalar R-ReLU or bounded coordinate-cut budget (including arbitrary Boolean cut logic) | Theorem A; full rank, all polylog H, arbitrary payload-dependent keys, base and colored causal prefill. |
| Arbitrary Boolean of exact additive binary-residue features | Theorem B, integer rather than Euclidean tensor image, no cut budget; precise arithmetic hypotheses in §6.3. |
| Phase 15 both-stage rounding | Exact matched copy/state-probe chunk separation within bounded-cut decoder, full/prefix promise as in §5. Full matched R-ReLU / R-Arb claim remains open. |

No new all-query polylog-width escape beyond the known fixed-axis content-key positives, no general unconditional rounded wall, no practical-scale threshold, no general dense nonuniform prefill closure. The key lessons are that nearest-grid rounding changes the computational class even before an affine readout, and that arithmetic isolation can nonetheless obey its own exact allocation-capacity invariant. Further progress must control joint carries rather than treating them as small noise or as finite-width ReLU activations. All the finite certificates in the companion standard-library script are checks of explicit identities, inequalities and small countermodels; they do not substitute for the proofs or assert exhaustive search of the asymptotic question.
