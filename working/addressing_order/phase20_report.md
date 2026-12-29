# Addressing Order, Phase 20 — conflict-colored state probes and an exact matched copy-interface chunk separation

**Regime and verdict: EXACT MATCHED CHUNK-SIZE SEPARATION + DENSE-PREFILL FRONTIER (for the specified functional sparse/rounded-copy interface, not for arbitrary dense full-rank heads).** Let $T=2^m$, $m\ge16$, $1\le M\le m^3$ including $m^2,m^3$, independent permutations, shared or axis-specific binary payloads, acyclic $C=T,J=1,L_{\mathrm{prefill}}=L_{\mathrm{dec}}=1$, $d_k=2m,A=100m,p=10m+32$, ordinary grid $\Delta=T^{-4}$ inside p bits, strict surplus $d_v=O(\mathrm{polylog}\,T)$, $d_vp/(Mm)\to\infty$, $H_{\mathrm{pre}},H_{\mathrm{dec}}=O(\mathrm{polylog}\,T)$, randomized per-input $\varepsilon<1/10$. Raw maps can depend arbitrarily and jointly on all labels, payloads and position; arbitrary nonlinear writer; exact-unrounded affine or fixed-depth signed/residual ReLU final readout, **no receiving-rank cap**. Theorem A (§2–4) gives a new hybrid functional-dependency wall for seed-dependent public sparse raw reads (including certified rounded physical point copies) PLUS exact prefix-state probes at arbitrary past endpoints of global lattice states, before exact or rounded observations. This strictly generalizes smooth-at-current-position prefill to interval, dyadic-window and sliding-window state probes. Pure sparse uses analysis block b=1, hybrid uses $b\ge2^{16}B_0$ with finite exact increment capacity; architecture chunk remains T. For matched ceilings $F\le8m^7$ (raw/endpoint references per row incl. self), $r\le m^2,p_b\le p,d_v\le5m^5,H_{\mathrm{dec}}\le8m^7,D_{\mathrm{dec}}\le5,k_\ell\le m^{30}$, explicit sufficient $m_0=8192$ for position-only archive keys or record-local content keys at growing axes, and $m_0=32768$ for general payload-independent archive keys (parallel) or single-head payload-dependent keys when $F\le4m,M=m^3$; enormous, not practical thresholds. The comparison table (§5) exactly pairs Phase 15 A full context, A' full-context polylog C and A' balanced indexed prefix with their **rounded prefill + exact decode** variants, core position keys, own-record content variant and the stated broader content-key ceilings. General **exact unrounded softmax is not point-copy** and is not included merely for being near-one-hot. §6 constructs actual dense, even full-cross-rank rounded odd-window heads covered by the state-probe law, an actual dense full-cross-rank Vandermonde softmax with an exact weight-level sparse-plus-snapshot rigidity bound, and a tiny-tail rounding-cell counterexample. No growing-axis acyclic escape or unrestricted dense nonuniform prefill lower bound established. Parallel payload-dependent archive denominators, arbitrary rounded final decoding and arbitrary analog states remain outside this law.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first audit

The target is the same typed common-bank model as Phase 15, not a claim about the concrete source implementation's tied head widths, normalization, or RoPE. Both sides use one total shared key dimension, and all receiving heads read once in parallel.

### 1.1 Raw-copy graph, seed and error

For the pure copy case let $D=H_{\mathrm{copy}}$ or more generally the sum of sparse support sizes per row. Omit self-loops and include the row's own raw record explicitly. Each vertex receives at most D distinct earlier-source edges. There are at most TD edges. For D>0, fewer than $T/4$ vertices have outdegree $>4D$ (if D=0 no high hubs). For any low vertex s its influence set $I(s)$ consists of s and all readers of s; hence $|I(s)|\le4D+1$. For each row in $I(s)$ at most D other sources' influence sets can contain that row (at most D+1 including s). Therefore the conflict degree of s among low vertices is at most $(4D+1)D$, even if source overlaps occur repeatedly. The user's proposed $(4D+1)(D+1)$ is safe but slightly weaker. Greedy coloring gives at most one plus this degree classes. Small classes of size below $T/(4q)$ total less than $T/4$; large low classes cover at least T/2.

There is a significant quantifier trap. A graph fixed **given seed** need not be independent of the seed. Per-input randomized error does not imply error $\le\varepsilon$ after choosing a seed-dependent color class. E.g. a seed uniformly selects a small set of positions on which the algorithm deliberately fails; for every input/query its marginal probability to fail is the sampling fraction, but conditional on membership it is one. If graph/schedule is deterministic independent of seed, any predetermined active class works with the original $\varepsilon$, and independent fair target-bit flips give $1-2\varepsilon$. For seed-dependent graphs we instead use size-weighted conditioning on the entire union of eligible classes, independent of payload and label bank before query selection. Its mass $\ge1/2$ gives conditional error $\le2\varepsilon$ and flip probability $\ge1-4\varepsilon$ in pure copy. This does not imply that an arbitrarily chosen small class has the same accuracy. Section 2 treats this issue including prefix promises.

### 1.2 Naive hybrid coloring fails; group-level graph fixes it

Selecting pairwise disjoint source influence sets first and then grouping the selected sources into smooth analysis blocks creates a new possible overlap. A row t could read a sparse source in active block g and a smooth state inside a different active block h. An arbitrary writer of those features is a function of TWO orientation signs; its contrast is not block-additive. Also the smooth state may depend on a partial block over a long physical gap. Counting only the copy incidence misses both effects.

We instead form contiguous b-record blocks FIRST, and put both sparse references AND **past state endpoint references** into their group-level influence sets. Their conditional orientation dependence then becomes exact, and a single conflict graph deals with both. This avoids a quadratic copy-incidence penalty in the key mark and extends to sliding/dyadic windows.

### 1.3 Dense prefill screen

* Exact dyadic, multiscale and arbitrary sliding-window sums are differences of public prefix states at two past endpoints. Each individual source may affect many windows and the cross cut can have high rank. Nonetheless the group-level state-probe law below rules out all such acyclic polylog probe-count escapes.
* Actual dense softmax with large same-key odd windows can reduce EXACTLY after fixed-point rounding to a long window average (Theorem B, §6.1). This is a genuinely dense, non-copy, unbounded-cross-cut-rank example within the new law.
* Small discarded weight mass alone does NOT imply exact functional locality. Two nearly one-hot heavy entries can place the normalized local average exactly at a half-grid tie; arbitrarily tiny tails then select opposite words (§6.2). Nonlinear writers turn this into a real dependence, so no blanket delta-sparse reduction.
* Actual dense almost-uniform Vandermonde scores give a full-rank cross-cut matrix all of whose square minors are nonzero, with every prefix record able to change a rounded output. We prove an exact rigidity bound against even sparse-plus-many-prefix-snapshot *linear weight decompositions* (§6.3). It is not a construction of an all-axis acyclic retrieval escape, and nonlinear equality after rounding is a different problem.

## 2. The hybrid sparse + state-probe interface and coloring theorem

### 2.1 Exact functional definition

Keep the same raw local finite-word record bank $V_s^{(0)}(A_s,z_s,R)$ and arbitrary local embeddings. Let public seed R determine all position references, independent of the labels or payloads. At each receiver t the prefill observation is a deterministic function of:

1. at most D prescribed raw positions in $[1,t]$ (the union needed by all sparse heads);
2. at most J public past endpoints $e\le t$ at which an exact lattice state is evaluated, with state
$$
 Z_e=\sum_{s\le e} b_s\otimes V_s^{(0)},\qquad Z_0=0,
$$
where the total public lattice coordinate dimension r stacks all state types. A coordinate of $b_s$ has a common public lattice unit and integer magnitude at most $2^{p_b}$. The function of these states can use arbitrary exact real coefficients, deterministic nonlinear processing and the stipulated quantizer; no approximate lattice projection.

The writer also sees its own record and can be arbitrary nonlinear. Thus let $F=D+J+1$ be a bound on distinct positional references (own record included). State probes are genuine observations of exact prefix states used in this proof, not an extra inference resource granted to the lower model: we give a lower bound on this larger class of writers from these references, so a specific head that is an exact function of them is covered.

Examples: a fixed exact q-sparse read is a weighted sum of its raw positions; certified rounded physical copy is an exact function of one position; globally lattice-semiseparable causal weights $w_{t,s,h}=a_{t,h}^{\top} b_s$ evaluate the state at t; any weighted interval $[l,u]$ of this common lattice family evaluates states at u and $l-1$ and subtracts; any sum of a polylog number of such intervals or direct-copy corrections is covered. In particular exact dyadic windows, sliding windows, arbitrary interval starts/stops and dense piecewise-lattice heads with polylog segments need not have small cross-cut rank. J counts endpoints rather than every source involved. When r=0 and J=0 this is just the sparse interface, including the rounded physical point-copy case. We do not claim every dense softmax can be written this way.

When there are states, divide time into G=T/b aligned b-row analysis blocks, with b a power of two dividing T. Exact block increments of $Z$ have alphabet at most $2^{B_0}$,
$$
 B_0=r d_v(p+p_b+\log_2 b+2),\qquad b\ge2^{16}B_0.                \tag{1}
$$
This follows by counting integer coordinate sums, as in Phase 17. If no state probes, use b=1, G=T, no increment constraint or coupling needed. These analysis blocks are NOT architecture chunks: the acyclic architecture has C=T throughout.

### 2.2 Lemma 1 (block influence coloring and prefix retention)

For block g define its conservative influence set
$$
 I_g=\{t:\text{a sparse raw reference, the own-record reference, or a nonzero state endpoint of t belongs to g}\}.
$$
Every receiver appears in at most F such sets, including its own block. We count state endpoints exactly at block boundaries even though their eventual orientation dependence is zero; harmless conservative overcount. Thus $\sum_g |I_g|\le TF=GbF$.

Remove high-incidence groups with $|I_g|>8bF$. Fewer than G/8 are removed. Conflict graph on remaining groups joins g and g' when $I_g\cap I_{g'}\ne\emptyset$. Every low group's degree is at most $8b F(F-1)$: at each row in its influence set there are at most $F-1$ distinct other groups. Repeated edges do not increase degree. Greedy coloring uses at most
$$
 q_0=8bF(F-1)+1                                                 \tag{2}
$$
fixed color classes given R. Every group in a class has disjoint influence set from the other groups in that class.

For a fixed promised prefix, retain only groups completely contained in that prefix. Assume it contains at least $7G/8$ full analysis groups (full context always does). Discard any resulting color class with size below $G/(8q_0)$. The high groups remove at most G/8, the tail at most G/8, the small retained classes at most G/8. Thus at least $5G/8$ groups are eligible (at least $3G/4$ in full context). Each class has at least $G/(8q_0)$ groups. For the pure copy case this is just the user graph argument with safer constants; for mixed heads it is a coloring of **orientation influence clusters**, not of individual raw tokens. This is why the hybrid does not create an extra $F^2$ factor in each block's key count.

### 2.3 Correct hard-distribution selection and independent orientations

Start with the original distribution of R, independent uniform permutations and independent fair shared payload signs (also valid for the axis-specific task on the shared restriction), and a uniform label-pair query. Restrict to the event that its target is in an eligible group. This event has probability at least $5/8$; crucially the selection law is exactly equivalent to:

* draw R weighted by its eligible fraction;
* choose a class weighted by its number of eligible groups;
* draw independent full label permutations and payloads; choose a uniform query whose target is in this class.

For each R, eligible fraction is a function of positions only; uniform queries place equal mass on every position for every label bank. Hence the weighting operation has no label/payload dependence conditional on R and the class. The original per-input error $\varepsilon$ on the promised prefix gives conditional error at most $(8/5)\varepsilon$ for this experiment: the joint error mass on any included q is bounded by its original error probability averaged over inputs (or by overall uniform-query error if that is all one assumes). The opposite branch will have the same marginal conditional law.

Fix R, chosen class and all raw records outside its blocks (including both labels and payloads). Conditional on these data, residual labels in the chosen active rows are exactly independent uniform bijections of the per-axis remaining label sets. The number of rows is $K=bG_c$, where $G_c$ is the chosen class size. Given fixed outside data, query is uniform on all M sets of K remaining labels, which is equivalent to uniform active slot and axis. This label conditioning is allowed because the outside subset came from position-only coloring, not a payload or checkpoint criterion.

For the actual label array draw complementary pairs in each active block conditional on its exact lattice increment, as in Phase 18 Theorem B. Their marginals are the original independent fair block signs and expected total disagreement is $>0.99$ fraction, by (1). Pure sparse b=1: simply pair a fair bit and its complement, no increment mark. Independent fair block orientations select alternatives. Outside payloads are fixed from an independent original draw. For every original fixed seed and labels the selected alternative input has exactly the original joint distribution of payloads, even conditional on class and promised query. Flipping the block containing the target also preserves that conditional input marginal (it flips one independent coin after fixing labels/augmentation; class selection independent of payload). Consequently the output-flip probability in the conditional experiment is
$$
 >0.99-2(8/5)\varepsilon>0.67.                                   \tag{3}
$$
This meets the desired error budget without demanding a universal seed-independent good color or correctness conditionally on a chosen fiber. With the original 4D,1/(4q) construction and full context one could similarly use $1-4\varepsilon$ (or subtract the complementary disagreement loss); the stronger eligibility fractions used here handle the prefix promise too.

Exact smooth-state reset: completed selected analysis blocks have identical increments under either orientation, also when unselected blocks intervene. All outside records are fixed. At any queried endpoint e, the state can depend on at most the orientation of the selected block containing e; all earlier selected blocks' exact increments cancel from its contrast. At a row's raw reference, only its containing active block can vary. Since no two selected groups have intersecting $I_g$, **every archived row is an arbitrary map of at most one independent orientation coin**, with the remaining data fixed. This remains true at discontinuous writer maps and exact rounding ties. This is the central new hybrid-coloring invariant. Individual-source coloring applied before blocking would not guarantee it.

## 3. Theorem A — full-decode-rank wall for the colored hybrid class

With all labels and alternative payloads fixed, apply Phase 19's conditional orientation argument (not its full-input probability assumption). Each selected group influences at most
$$
 R_* = 8bF
$$
archived rows. For parallel heads with payload-independent archive keys, its half-difference in unnormalized first-layer numerator statistics across all queries is a linear image of at most $R_*d_v$ real value contrasts after fixing those influenced rows' keys. Head denominators fixed under orientation are absorbed into arbitrary query directions as in Phase 19. For one head with payload-dependent keys, mark both alternative key banks of these rows; clear the positive denominator through the ReLU/residual stages. Initial homogeneous numerator/denominator half-contrasts then lie in a subspace of dimension at most $2R_*d_v+1$. All other rows contribute orientation-independent offsets. No assumption about decoder rank, no approximate mask freezing.

Write
$$
 s_0= R_*d_v\quad\text{(parallel payload-independent, incl. position keys)},
 \qquad s_0=2R_*d_v+1\quad\text{(single head, payload-dependent)}.
$$
The per-group key budget is **not** in general only b keys:
$$
 w=
 \begin{cases}
 0 & \text{position-only archive keys},\\
 R_*d_kp & \text{general payload-independent archive keys},\\
 2R_*d_kp & \text{single-head payload-dependent archive keys}.
 \end{cases}                                                     \tag{4}
$$
If archive keys depend only on their own raw record and seed, not on prefill observations, the fixed outside raw records determine all but the b own-block keys in $I_g$. Then use $w=b d_kp$ or $2b d_kp$, respectively, even though values can depend on $R_*$ rows. This applies to Phase 15's own-label key perturbation, but not to an arbitrary content-key writer. All these marked vector-valued subspaces are fixed once outside data, R, group and proposed mark are fixed, independently of residual labels. Actual alternative payloads and checkpoint states can vary with labels; the tensor law lets an adversary choose the local additive vectors using all such information. No union over checkpoints.

Let final depth D include output, $l=D-1$ and widths $k_\nu$ (an affine readout embeds using width two). Put $h=H_{\mathrm{dec}}k_1+1$ in the parallel case, $h=k_1+1$ in the homogeneous single-head case. Use deterministic resource ceilings and pad with zeros if needed. Set
$$
 P_*=\prod_{\nu=1}^l(200l k_\nu)^2,\qquad L=(200(\sum k_\nu+1))^2.
$$
By the Phase 19 nested independent-bin / exact clipped-interval argument, from (3) the useful-direction probability, averaged over the chosen-class experiment conditional on target retention, exceeds $0.67-0.025>0.64$. The mask proof uses only fixed full labels/alternatives, their independent orientations and fresh bin references, never conditioning residual label probabilities on checkpoints. Draw independent retention flags at rate $1/P_*$ for each group in the chosen class (nested bins implement these flags). Let S be the retained set, n=|S|, $n_0=G_c/P_*$. The true query's target belongs to S with that probability independently of labels and orientation data. Define Y as the count of good retained-target queries divided by Mb, with goodness requiring a direction having target contrast nonzero and clipped nuisance over S at most L. Given varying R/class, $n_0$ varies but is known before the retained flags. Thus
$$
 \mathbb E[Y/n_0]>0.64,\qquad 0\le Y\le n,\qquad
 n_0\ge n_{\min}:=\frac{T}{8bq_0P_*}.                             \tag{5}
$$
For $n_{\min}\ge128$, the Chebyshev–Cauchy–Schwarz argument of Phase 19 conditional on each class gives outside-band expected contribution $\mathbb E[(n/n_0)\mathbf1_{n\notin[n_0/2,2n_0]}]\le4/n_{\min}$. On the middle band with $Y<n/4$, expected $Y/n_0\le1/4$, since $\mathbb E(n/n_0)=1$. On the event $Y\ge n/4$ and in-band, $Y/n_0\le2$. Hence the probability of that event exceeds $(0.64-0.25-4/128)/2>1/8$. This is the correct weighted averaging result, not selection of a seed-dependent class followed by an invalid unconditional accuracy assumption.

Apply Phase 19 Theorem A to the residual independent permutations on K active labels per axis, conditional ONLY on outside raw data, R, class and independent retained set S. The actual label-dependent coupling augmentation is not conditioned on in this counting probability. All receiving rank allowed. With $\gamma=1/4,\alpha=1/8,a=\lceil Mb/8\rceil$, let $D_*=2MbL+1$ and $k=\lfloor n/(8D_*)\rfloor$. The theorem uses b selected-label slots per group on each axis (not $R_*$ archive rows), so its exact allocation count and exponent w/a are unchanged. If $n_{\min}\ge32D_*$ then $k\ge n_{\min}/(32D_*)$ and $n/k\le16D_*$. The event in (5) has conditional probability at most the Nth power ($N=ka$) of
$$
 \frac{e(1+L)s_0h}{\alpha k}(en/k)^{1/a}2^{(Mb+w)/a}.
$$
Here the q label names are now the missing labels per axis; the proof of Theorem A conditions on the unordered labels on fixed selected slots, so it works verbatim for these arbitrary residual sets of equal size. As before an upper base uniformly below $1/8$ contradicts the good-event lower bound. Consequently
$$
 \boxed{s_0\ge
 \frac{n_{\min}}{2048 e\,D_* h(1+L)}(16eD_*)^{-1/a}
 2^{-(Mb+w)/a}.}                                                  \tag{6}
$$
This is the promised **hybrid sparse/state-probe full-rank width law**, with no cutoff rank for the actual prefill matrix. It is self-contained as a reduction to the locked Phase 19 tensor-allocation count, whose only ingredients are exact multilinear image dimension, norm and trace. There is no checkpoint union, no conditioned permutation forcing, no mask approximation: the new inverse-incidence coloring makes the exact orientation carrier match that theorem.

For polylog b,F,P_*,h,L,M and $w/(Mb)=O(1)$ (or $o(m)$), the RHS of (6) is $T^{1-o(1)}$ under the proposed resource ceilings, incompatible with $s_0=O(bF d_v)$ polylog. For position keys this works even M=1 and all polylog sparse/probe counts. For general content keys (4) gives $w/(Mb)\le8\kappa F d_kp/M$ with $\kappa=1,2$ respectively. This is the exact charge to check; it can be enormous at $F=\Theta(m^6)$ and M=m² or m³, so no such lower there for arbitrary content archive keys. For own-record keys instead $w/(Mb)\le\kappa d_kp/M$, covering growing axes independent of F. For general content keys and $F=O(m),M=m^3$, $d_kp/M=O(1/m)$, hence the product is O(1). Fixed M content-key exact parallel escape remains known (Phase 8); the law need not exclude it.

## 4. Explicit constants

Use the common ceilings from the header: $F\le8m^7,H_{\mathrm{dec}}\le8m^7,d_v\le5m^5,r\le m^2,p_b\le p,k_\ell\le m^{30},l\le4$. For smooth states choose $b=2^{\lceil\log_2(2^{24}m^9)\rceil}\le2^{25}m^9$; for pure sparse b=1. At $m\ge512$, $\log_2 b+2\le m,p,p_b\le11m$, $B_0\le115m^8$, so (1) holds in the smooth case. At the explicit thresholds below $G$ is large enough and the stated prefix condition can be verified. We can uniformly bound
$$
 R_*\le2^{31}m^{16},\quad q_0\le2^{35}m^{23},
 \quad h\le9m^{37},\quad P_*\le2^{80}m^{240},\quad L\le2^{22}m^{60},
$$
$$
 n_{\min}\ge T/(2^{143}m^{272}),\quad D_*\le2^{49}m^{72},
 \quad k\ge T/(2^{197}m^{344}),\quad n/k\le2^{53}m^{72}.
$$
In the middle band the floor conditions and $n_{\min}\ge128$ follow already from $2^m>2^{197}m^{344}$. Also $s_0\le2^{35}m^{21}$ and $1+L\le2^{23}m^{60}$. The factors before the key mark in the upper base satisfy
$$
 \frac{e(1+L)s_0h}{\alpha k}(en/k)^{1/a}
 \le \frac{2^{264}m^{462}}{T}\,2^{55}m^{72}.
$$
For position-only keys $(Mb+w)/a\le8$. For own-record content keys at M=m²,m³, $d_kp/M\le24$ at $m\ge16$, so $(Mb+w)/a\le8(1+2\cdot24)=392$. Thus the upper base is at most $2^{711}m^{534}/T<1/16$ for $m\ge8192$ (check at 8192 and use $(1+1/m)^{534}<2$). This contradicts the probability lower bound, individually for either key regime, and covers the displayed Phase 15 full-context and prefix head ceilings. Content keys here retain the stated payload-independent parallel / single-head payload-dependent distinction.

For general influenced-row content keys at $F\le4m,M=m^3$, $w/(Mb)\le16F d_kp/M\le1536$, including the single-head two-bank case. The factor $(Mb+w)/a\le12296$. The base is at most $2^{12615}m^{534}/T<1/16$ at $m\ge32768$ since $2^m>2^{12619}m^{534}$, then monotone. The threshold accommodates the actual Phase 15 A' head counts even with general content-dependent archived-key writers on the acyclic side. Extremely conservative; smaller pure-copy constants or architecture-specific graph counts could improve it. No near-term empirical accuracy threshold is implied.

## 5. Actual matched chunk-size separations versus Phase 15 A and A'

The prior positive result uses public position addresses, a full positive softmax at every actual causal mask, raw/archived bits, score gap $>11m$, and, in its rounded variant, copy retrieval. In the acyclic lower model we exactly match **rounded prefill functional point-copy heads** with the same grid, not claim the corresponding unrounded physical scores equal a point selector. Here is the all-input rounding certification: all signed raw coordinates are p-bit grid words bounded by B, $2B\le2^p\Delta$. If the addressed word has attention mass $w_i$, its read differs from it by at most $2B(1-w_i)$. When the position code has gap $>11m$ (see Phase 15 §2.1), $1-w_i<Te^{-11m}<T^{-29/2}$ using $3^{22}<2^{35}$ and $e>8/3$. Thus $2B(1-w_i)<2^{32}T^{-9/2}\Delta<\Delta/2$ for $m\ge16$. It rounds to the designated raw word exactly for every legal raw bank. In the recurrent model the addressed bank may contain **committed** words and the known preceding-chunk half blend; both are on this grid for the bit-valued positive construction. Its writer uses the public blend correction and compacting gates. In the acyclic model all addresses see only raw words. This is precisely the difference in chunk visibility, not a numerical approximation, uniform-vs-nonuniform substitution, or extra read.

The content-key perturbation of Phase 15 §2.1 is $K_t^0=K_t^{arch}=c(t)+(\chi_t/16)e_1$, with $\chi_t$ the low own-record label bit in axis 0. Hence raw scores then are literally content-dependent, a point that must not be hidden under the words "position-only weights". However their fixed public address has gap $>11m$ for every legal label; the SAME ROUNDING CERTIFICATE holds and both actual models have the identical exact point-copy functional interface. In this variant the archive key is a function of its own raw record alone. We prove the lower for the larger class of all exact point-copy observations with fixed public addresses regardless of how their physical score gap is achieved. Consequently it matches the perturbed variant as well; with literal position-only weights use the unperturbed variant. For A' and $M=m^3$ the lower is even valid for arbitrary payload-independent **archived** content keys (provided prefill still certified copy); we do not claim a positive construction for arbitrary such keys, only the established own-label one.

### Side-by-side parameter audit (rounded prefill, exact decoder on both sides)

Here $b_{\mathrm{page}}=2^{\lfloor\log_2m\rfloor}$ is Phase 15's logical page size, not our analysis block b=1 for pure copy. Let $P=T-mC-2b_{\mathrm{page}}$ for A'. All rows real context rows. The separation is in the typed shared-bank models; no stock source/kernel claim.

| Parameter | Phase 15 A full context | Phase 15 A' full context | Phase 15 A' balanced indexed prefix | Acyclic comparator in all columns |
|---|---|---|---|---|
| Actual chunk C, J | $C=2^{\lceil\log_2 m^6\rceil},J=T/C$ | same C,J, longer service delay | $C=2^{\lfloor m/2\rfloor},J=T/C$ | $C=T,J=1$; analysis b=1 only |
| Layer count / buffer | 1 prefill, 1 decode; $B_0=1$, blend 1/2 | same | same | 1 prefill, 1 decode; no earlier chunk, same rule vacuous |
| Positional prefill interface | public address, actual softmax, exact rounded copy of visible word | same | same | identical public-address class, exact rounded copy of visible raw word; arbitrary address schedule, even seed-dependent |
| Head budget prefill | $C+2m\le3m^6$ | $b_{\mathrm{page}}+2m\le3m$ | same | same upper ceiling for respective column |
| Head budget decode | $2C+2m\le5m^6$ | $3m+mC+2b_{\mathrm{page}}\le3m^7$ | $3m$ | same upper ceiling; arbitrary exact softmax heads |
| Total key coordinates, cap, precision | $2m,100m,10m+32$ | same | same | identical |
| Value width, surplus | $M(m+1)+(\#\text{levels})K_{\mathrm{page}}w_{\mathrm{page}}\le5m^5$, $K_{\mathrm{page}}=M+1+\lceil\sqrt{64Mm}\rceil$, $w_{\mathrm{page}}=m+\lceil\log_2M\rceil+2$; surplus | same formula using long-delay levels | same | same value-width cap and strict surplus range; no extra persistent bank |
| Raw/archived keys | position keys, or own-label perturbation §2.1 | same | same | position keys, or same own-record-key class; general payload-independent content archive keys also excluded for A' at $M=m^3$ |
| Stored words / prefill arithmetic | bit fields, half-blended bits; nearest $\Delta=T^{-4}$ | same | same | arbitrary raw p-bit grid words and arbitrary archived real or grid values; nearest $\Delta$ prefill |
| Writer | 6 affine layers incl. output, fixed polylog width | same | same | arbitrary nonlinear writer (contains the positive writer); no narrower bound required |
| Decode arithmetic/readout | exact unrounded softmax, bit recovery ReLU, depth $\le4$ (or $\le5$ with query bits), width $\le m^{30}$ for $m\ge96$ | same | same | exact unrounded, constant-depth signed/residual ReLU, same depth/width ceilings, full receiving rank unrestricted |
| Target domain | every row $[0,T)$ | every row, incl. raw tail | only $[0,P)$, same prefix promise for every fixed input | identical respective task/promise |
| Error | $\le1/64$ each input/query | same | $\le1/64$ each input/query whose target in prefix | cannot achieve even randomized $\varepsilon<1/10$ at thresholds below |
| Validity / comparison | positive from $m\ge96$; negative $m\ge8192$ for position or own-record growing-axis keys | positive from 96; negative $\ge8192$ for position or own-record growing-axis keys, $\ge32768$ for general content archived keys, $M=m^3$ | same thresholds with prefix promise | see §4 |

The writer/query-FFN bounds in Phase 15 §3.1–3.2 are covered by these ceilings: for the final network it suffices to take $64[H_{\mathrm{dec}}d_v+(3mK_{\mathrm{page}}+mC+2b_{\mathrm{page}}+2C)(w_{\mathrm{page}}+1)+1]$ units per hidden layer, covering saturators, bit-equality/payload gates and sums in all variants. At $m\ge96$, $w_{\mathrm{page}}\le2m$, $K_{\mathrm{page}}\le2m^3$, $H_{\mathrm{dec}}\le3m^7$ and, in the full-context rows where the tail is read, $C\le2m^6$; in balanced prefix omit the tail terms entirely. The bound is $<m^{30}$. The own-label perturbation case uses (4) with the own-record refinement; hence even A's larger prefill head count does not enlarge the key mark, provided this key condition is retained. For unrestricted content-dependent archive keys A's large F still makes (6) vacuous, although A' at M=m³ fits $F\le4m$. Position keys in all three columns cover every fixed M including one; own-record content variant growing axes M=m²,m³ works too. No full fixed-axis content-key lower claimed.

**Balanced prefix arithmetic.** At balanced C, $(mC+2b_{\mathrm{page}})/T=o(1)$, already less than 1/8 from $m\ge96$ (both parity sequences decreasing), so the prefix contains at least $7T/8$ b=1 blocks. For every fixed permutation bank and uniform query, target is uniform over T rows. Consequently Phase 15 A' on balanced chunks has uniform-query error on full context at most $1/64+(mC+2b_{\mathrm{page}})/T<1/10$ from m≥96 (the latter fraction is actually far below 1/64). It does NOT guarantee the remaining targets individually. On the exact promised prefix, comparison above uses the same per-input error condition for those queries only. The lower also excludes total uniform-query error $<1/10$ under the uniform permutation/payload experiment, by the eligibility argument irrespective of prefix; hence the averaged full-context interpretation is legitimate separately. We do not label the balanced positive as an every-query full-context solution.

These are exact chunk-visibility-only separations within the **rounded point-copy (and larger sparse/state-probe) interface**, not a claim that recurrence with arbitrary dense heads is necessary for every resource setting. Analysis color classes, hidden block coin couplings and tensorizations are only proof devices and impose no extra architecture input, padding or training assumption.

## 6. Dense nonuniform softmax: new covered class and precise non-decomposition frontier

### 6.1 Theorem B — actual dense rounded softmax implementing odd-window states

The preceding state-probe class genuinely goes beyond the union of polylog sparse sources and small exact cross-cut rank. Let $N=T/2$, choose odd window length $\ell=2^{\lfloor m/2\rfloor}-1$. Partition the first N rows into $G_0=\lfloor N/\ell\rfloor$ complete windows of length $\ell$ and a possible leftover segment. Assign each window a distinct sign code of length $2m$ from the Phase 15 code, with a separate code for the leftover and suffix rows. All positions within one window have identical key. For first-half prefill queries use zero (uniform prefix). For the first $G_0$ suffix receivers choose the public query targeting a different complete window; for any remaining suffix receiver repeat a window query. Each target window is fully visible, no other row shares its key, and the gap to every exterior position exceeds $11m$.

The exact softmax is positive everywhere and uniform within the chosen window. Its output differs from that exact window average by at most $2BTe^{-11m}<2^{32}T^{-9/2}\Delta$. The exact window mean for any raw grid coordinate is $\Delta k/\ell$ for integer k. Because $\ell$ is **odd**, its distance to any half-grid boundary $\Delta(n+1/2)$ is at least $\Delta/(2\ell)$: $|2k-(2n+1)\ell|\ge1$. Since $\ell<T^{1/2}$ and m≥16, $2^{32}T^{-9/2}<1/(2\ell)$. Thus the actual rounded observation equals **exactly** the rounded uniform window mean for every legal raw bank. This is a rigorous all-input rounding-cell certificate, not robustness of a final decision. For prefix queries the head is exactly uniform. The entire head consequently uses two prefix-state endpoints per receiver and one common rank-one lattice state (or one endpoint for uniform prefix). The hybrid wall applies.

This head is not sparse: on a targeted suffix receiver, changing any of its $\ell$ window raw coordinates from zero to one with all others zero changes the rounded output, since the mean $1/\ell>\Delta/2$. So an exact raw-dependency envelope must contain all $\ell$ source records. Its exact cross-cut rank is at least $G_0=\Omega(T^{1/2})$: choose one column in each complete window and its designated suffix receiver. The score-gap bound makes this square exponential submatrix, after positive row normalization, strictly row diagonally dominant, hence invertible (test a largest-magnitude component of any hypothetical null vector). The full rank of this submatrix is unaffected by suffix normalizers. Therefore the new state-probe representation covers an actual dense softmax with superpolylog exact cut rank and superpolylog point-dependency size. Exact unrounded softmax outputs differ from the window mean, so this particular representation is proved only for rounded prefill. Exact interval sums themselves, as discussed above, are covered in either precision.


### 6.1a Full exact cut rank AND exact rounded window semantics in the same head

The previous example can be sharpened to **maximum exact cross-cut rank**, without changing its exact rounded state-probe semantics. This also distinguishes (8)'s linear weight-decomposition question from rounded functional equivalence.

Use one odd prefix window $I$ of length $\ell$ as above, and reserve two key coordinates. Put $K_s=(\chi_s,s/T^8,0,\ldots)$, where $\chi_s=+1$ on I and $-1$ elsewhere. Use zero query in the prefix; at each suffix row t use $Q_t=(q_0,t/T^8,0,\ldots)$ with $q_0=\lfloor90m\sqrt{2m}\rfloor$. Both tiny coordinates are ordinary nonzero magnitudes at least $T^{-8}$, representable in p-bit fixed-point words with $8m$ fractional bits (the **raw value and observation** grid remains $\Delta=T^{-4}$; this optional construction uses a finer legal p-bit key/query grid, as in Phase 16's finite-query construction). All scores stay below $100m$. The score on s is
$$
 q_0\chi_s/\sqrt{2m}+ts/(T^{16}\sqrt{2m}).
$$
The within-window score variation is at most $\zeta=T^{-14}$; the heavy/exterior gap exceeds $178m-1$, and exterior mass $\eta\le T e^{-(178m-1)}<T^{-14}$ at m≥16. Inside I the conditional weights differ from uniform in total absolute mass by at most $e^\zeta-1\le2\zeta$. Thus the read differs from the uniform odd-window mean by at most $2B(\eta+\zeta)<2^{33}T^{-4}\Delta<\Delta/(2\ell)$ for every legal raw coordinate. Exactly the same no-tie rounding argument proves that every suffix rounded read equals the rounded odd-window mean. This head really uses two fixed prefix endpoints on the suffix, one on the prefix. No sparse envelope of polylog size is possible (every window source can change the rounded output).

Nevertheless the exact cut matrix now has entries proportional by positive row and column factors to
$$
  \left(e^{t/(T^{16}\sqrt{2m})}\right)^s .
$$
The bases are distinct positive numbers, so every square minor is nonzero by the monomial-root argument in §6.3. The exact weight matrix therefore has the full sparse/snapshot rigidity of (8), even though the **rounded functional observation** is in the state-probe class of Theorem A. This offers a particularly clean matched pair of countermodels: full cut rank does not preclude certified rounded snapshot semantics, while §6.3's nearly uniform Vandermonde head has all-source rounded dependence and fails simple replacement by uniform attention. We do not infer from rank alone which semantic class a general head lies in.


### 6.2 The light-tail loophole is real

Use one actual head at a receiver t≥3 with two heavy raw positions keyed +1 in the first coordinate, all other visible positions keyed −1. Choose first query coordinate $\lfloor90m\sqrt{2m}\rfloor$ (other dimensions zero), keeping scores within ±90m and heavy-light gap greater than $178m$ at m≥16. Every tail weight is far below $\Delta/(2TB)$ for the full grid bound: since $2TB/\Delta\le T2^p$, $e^{-178m} < 2^{-178m}<2^{-(11m+32)}$. Put raw values 0 and $\Delta$ on the two heavy positions. Their renormalized-heavy mean is exactly $\Delta/2$. Every tail value can be either zero (first input) or $\Delta$ (second input). For total tail mass $\eta>0$, exact outputs are $(1-\eta)\Delta/2$ and $(1-\eta)\Delta/2+\eta\Delta$, strictly on opposite sides of the rounding boundary, hence round to 0 and $\Delta$. The tiny tail changes an actual word, no noise assumption; all words are ordinary grid values. Merely having at most q entries above $\Delta/(2TB)$ does not establish sparse rounded locality, even with bounded logits.

This simple head DOES have a sparse-plus-smooth state representation: the light part is uniform and its exact contribution can be recovered from the entire prefix sum and two raw heavy positions. The point is not a retrieval escape but a trap for dropping the tail without a certified cell. More generally a weight error bound $B\|w-\widehat w\|_1$ is valid for exact value error, but it yields equal rounded observations only if the whole error interval is in one quantization cell for every legal input. Odd windows above provide such a certificate. No claim that all near-sparse softmax has this property.

### 6.3 Full cross-cut rank and exact sparse/snapshot rigidity

Use position-only scalar keys $K_s=(s,0,\ldots,0)$, scalar queries $Q_t=(t/T^4,0,\ldots,0)$ in the total $2m$ bank. The key/query entries are finite grid words. The scores are $ts/(T^4\sqrt{2m})$ and bounded by $T^{-2}$. Let $b_t=\exp[t/(T^4\sqrt{2m})]$, all distinct positive. At the middle cut (prefix columns $1,\ldots,N=T/2$, suffix receivers $N+1,\ldots,T$) actual normalized weights are
$$
 W_{t,s}=\frac{b_t^s}{\sum_{u\le t}b_t^u}.
$$
Every entry is between $1/(2t)$ and $2/t$ for m≥16. At each suffix receiver, changing ANY single prefix raw coordinate from zero to one (all others zero) produces at least $1/(2T)>\Delta/2$, so no polylog raw-dependency envelope can describe the rounded outputs. All square minors of the cut matrix are nonzero: positive row factors do not affect the issue, and a nonzero linear combination of k distinct monomials $x^{s_1},\ldots,x^{s_k}$ has at most k−1 distinct positive roots. Divide by the lowest occurring power, differentiate, and induct with Rolle's theorem (a constant or a single monomial starts the induction; discard zero coefficients). Thus k distinct positive bases cannot annihilate those k columns. In particular the cut has exact rank N, despite arbitrary numerical closeness to uniform.

We prove an exact **weight-decomposition rigidity** for this real matrix, strengthening the sparse-plus-low-rank countermodel to many snapshots. Suppose it admitted a decomposition into D arbitrary sparse corrections per row plus a linear combination of J prefix-state snapshots per row built on a common r-coordinate feature bank $b_s'$, even allowing arbitrary real features, coefficients and signs:
$$
 W_{t,s}=S_{t,s}+\sum_{\nu=1}^J a_{t,\nu}^{\top}b'_s\,
                  \mathbf1\{s\le e_{t,\nu}\},
 \qquad |\operatorname{supp}S_t|\le D.                            \tag{7}
$$
Every exact linear hybrid (sparse+smooth intervals/state probes) is a special case. Pick any k suffix rows. Remove their at most kD exceptional columns; cut the prefix at all their interior snapshot endpoints, and at holes from removed columns. There are at most $k(J+D)+1$ remaining contiguous runs (consecutive removed columns only reduce their number), total at least $N-kD$ columns. In each run, every endpoint indicator for every chosen row is constant, all sparse terms are zero. If $N\ge2 k^2(D+J+1)$, one run has at least k columns, since $kD+k[k(J+D)+1]\le2k^2(D+J+1)$. On its k-by-k submatrix each row is a fixed linear functional of the same r-coordinate features, rank at most r. But the actual Vandermonde cut is totally nonsingular, so
$$
 \boxed{r\ge \left\lfloor\sqrt{N/[2(D+J+1)]}\right\rfloor}
 \quad\text{whenever the RHS is at least one.}                   \tag{8}
$$
Thus polylog sparse corrections and polylog endpoints cannot yield any polylog-rank exact linear state representation of this actual full-rank dense softmax, even allowing unlimited real lattice precision in the hypothetical features. This is stronger than merely exhibiting a high-rank matrix, since a sparse permutation matrix also has high rank but easily lies within our theorem. (8) does NOT rule out nonlinear functional equivalence **after rounding** to a small set of probes for all inputs, nor an unrelated counterexample or alternative proof of a retrieval lower bound.

The small exponent scale also invites an invalid "approximately uniform" argument. The actual two-input midpoint test of Phase 16 §6.1 applies verbatim with these $b_t$: at the final receiver, set prefix values $\Delta$ on the first quarter or the second quarter (others zero), and hold the suffix alternating 0,$\Delta$. Both full uniform averages are exactly $\Delta/2$. For $a=T/4$, the magnitude of the difference between the two quarter sums of powers is at least $a^2(b_T-1)$; the suffix alternating difference is at most $2a(b_T-1)$ since $b_T^T<2$. They are therefore on opposite strict sides for a>2 and round to different words. This makes the rounding issue real even for the actual dense, bounded-key, tiny-logit example used in (8). On the other hand it remains a one-bit comparison witness, not an acyclic growing-axis lookup escape.

## 7. Verdict and remaining frontier

* The exact apples-to-apples separation for rounded point-copy prefill is established by Theorem A and Phase 15 A/A', including arbitrary nonlinear acyclic writers, full decode rank, constant-depth exact receiving ReLU, both payload variants, fixed M for positional archive keys, and growing M under the exact key-mark conditions. The matched prefix/full-domain distinction and physical rounding are explicit. A' in particular permits **arbitrary** payload-independent content archive keys on the negative side at M=m³ with its O(m) prefill heads. This is more than the earlier both-stage-copy restriction of Phase 16 and does not require acyclic copy schedules to be seed-independent.
* Hybrid sparse + low-rank smooth state + arbitrary position-dependent state endpoints is closed by group-level coloring. It includes exact interval sums, multiscale dyadic windows, sliding windows, and actual high-rank or even full-rank dense softmax when a certified rounding-cell reduction to these snapshots exists. No need for a small rank of the full prefill cross cut.
* General dense nonuniform causal softmax is still open, but its frontier is now precise: actual bounded-key Vandermonde heads can be both fully dependent and totally nonsingular, and defeat every small exact linear sparse/snapshot decomposition by (8). Tiny positive tails can be information-bearing at rounding boundaries. We found no growing-axis acyclic escape, and do not claim an unconditional wall for arbitrary such W. In particular low logit rank does not imply low prefix-state rank or small endpoint count. The next proof must give a different exact coupling/representation of the dense rounded outputs or exploit their actual exponential geometry directly. It cannot simply assume negligible weights have no effect.
* The positive Phase 15 recurrence uses committed archive values; this proof establishes separation when raw-prefill interfaces are of the same certified copy type. It does not declare recurrence necessary when the acyclic comparator is enlarged to every possible dense position-only head, nor claim any practical-length threshold. Parallel payload-dependent denominators, unrestricted rounded final decoding and genuinely nonlattice exact analog increments also remain outside the theorem.

No PDF, no new Study, and only the two requested files. Run python3 working/addressing_order/check_phase20.py for standard-library exact certificates: hub pruning and conflict counts, seed-sensitive error conditioning, hybrid endpoint orientations and disjoint rows, odd-window rounding, light-tail ties, generalized Vandermonde minors and sparse/snapshot submatrix rigidity, explicit numerical budgets and both Phase 15 horizons. These finite checks support the analytic argument, not substitute for it.
