# Addressing Order, Phase 16 — rounded cut rank, exact comparison channels, and a restricted physical chunk separation

**Regime and verdict: PARTIAL ACYCLIC LAW + EXACT DENSE-MATRIX BARRIER ISOLATED.** Let $T=2^m$, $m\ge16$, $M=m^2,m^3$ or fixed $1\le M\le m^3$, independent permutations on $[T]$, both shared and axis-specific binary payloads, $C=T,J=1$, $L_{\rm prefill}=L_{\rm dec}=1$, $d_k=2m,A=100m,p=10m+32,D_0=10$, $d_v=O(\mathrm{polylog}\,T)$ with $d_vp/(Mm)\to\infty$, public position-only raw keys and queries, $H_{\rm pre},H_{\rm dec}=O(\mathrm{polylog}\,T)$, per-input $\varepsilon<1/10$. Prefill uses exact real softmax followed by a monotone p-bit quantizer; for the physical-packet theorem use a common nearest fixed-point grid of step $\Delta=T^{-4}$ within p bits for raw values and rounded observations (representable magnitude at most $2^{p-1}\Delta$, not all of $[-T^{10},T^{10}]$ at this fine grid), with arbitrary nonlinear writes. The new **restricted matched separation** (§3) applies to acyclic readers whose public seed-independent address envelopes have at most $H_{\rm pre}+1$ sources per row and whose actual dense softmax heads provably round to the addressed raw words; receiving keys either position-only or payload-independent functions of their own record ONLY, not arbitrary functions of the packet. For the single-rounded-stage law decode is exact unrounded, parallel heads, affine or constant-depth ReLU/residual final head. In the additional **both-stage rounded-copy** subclass (§3.1), with archived values also on the same grid and receiving heads certified to return public addressed words, arbitrary decode maps and even seed-dependent address schedules obey the stronger cover law $H_{\rm dec}(H_{\rm pre}+1)\ge(1-2\varepsilon)T$; the matched separation already holds at $m\ge96$ ($T_0=2^{96}$, the Phase 15 positive threshold). For the Phase 15 schedule $C_*=2^{\lceil\log_2 m^6\rceil}$, $H_{\rm pre}=C_*+2m,H_{\rm dec}=2C_*+2m,d_v\le5m^5,D\le5,k_\ell\le m^{30}$, the explicit sufficient nonvacuity threshold for this restricted separation is $m\ge8192$ ($T_0=2^{8192}$, enormous, not practical). The recurrent positive side is locked Phase 15 A ($B_0=1$, blend $1/2$, $C=C_*$, $J=T/C_*$, six-affine-layer ReLU writes, full context, $\varepsilon\le1/64$); it works even at rounded decode. §4 proves an exact conditional cut-mark bound for **any** real rank-r cross-cut matrix and monotone p-bit rounding, including unbounded raw values, and a two-cut capacity law for arbitrary writes, including general payload-independent archived keys; the latter also charges the receiving rank and covers rounded decode separately. §5 proves a rank-one actual softmax **comparison-channel counterexample** to a suffix-independent p-bit global mark, with randomized constant-error one-way cost $\Omega(T)$ (valid $m\ge16$). §6 gives a near-uniform full-rank actual softmax rounding countermodel and a maximal-bit near-uniform full-rank stochastic relaxation (the latter is NOT realizable at $d_k=2m$). No general full-rank or low-cross-cut-rank-only acyclic lookup lower bound, growing-axis acyclic escape, general rounded-decode packet lower bound, or unconditional chunk-size separation is claimed.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first: what the one-layer experiment actually changes

The task is the same as Phase 15. All prefill heads query the same total key bank; values are not separately replicated in uncharged head banks. In the acyclic model every head sees raw local values even for old positions. In the recurrent positive construction completed chunks export computed pages, and a previous-chunk page is blended with its zero raw page field. The typed abstraction and source scope remain those of Phase 15 §1; we are not asserting stock LastKV equal-head-width/RoPE compatibility. No suffix padding.

A tempting upper bound is to give every destination a different dense linear sketch, then decode its own bucket with an unrestricted write map. Here are the actual outcomes of checking this proposal:

| Mechanism | Outcome |
|---|---|
| Exact rational / exponential prefix inversion of Phase 14 | A single rounded scalar has at most $2^p$ outcomes; cannot invert $T/2$ independent bits. Across all heads and channels, full prefix unpacking still costs $\Omega(T)$ bits. This does not preclude computing a smaller useful sketch. |
| Small-block gather, local bucket compaction | Realizable even with positive dense attention after rounding (§2). Acyclic writes of this kind satisfy the exact dependency wall even with arbitrarily nonlinear compaction (§3). No need to assume a sparse matrix. |
| Uniform / Toeplitz-like / low off-diagonal rank pooling | Rank-r exact real statistics suffice conditionally on suffix records. Their p-bit quantizations generally do NOT suffice (§4–5). Even rank-one pooling can compute a comparison whose exact rounded bit costs linearly many prefix bits to simulate independently of suffix. |
| Dense Vandermonde rows / nearly identical positive rows | They can have maximum cross-cut rank and exploit exact rounding ties (§6). No general numerical-rank or light-weight deletion is valid. |
| Hadamard / Fourier / signed perturbations | A signed linear combination of positional sketches may cancel common components, but does not supply a label-dependent destination weight to an individual raw record. Arbitrary W could deliver many rounded bits by tiny perturbations; the diagonal construction in §6 is not a bounded-key softmax construction. No all-axis retrieval construction follows. |
| Random hash / Count-Sketch at every receiver | Raw features may hash labels into public polylogarithmic channels; collision filtering of a `T`-record bucket is not accomplished by just producing another scalar positional mixture. A global set of T differently weighted sketches may conceivably help; no lower bound follows simply from a single receiver's capacity. |
| Fixed M, content-key bank, exact receiving arithmetic | Phase 8 §1.1 already gives a record-local parallel annihilator for every fixed M, with $H=1+\lceil m/(2M)\rceil(2^{2M}-1)^2$ at $m\ge\max(16,2M)$. An identity write ignores rounded prefill. It does not solve growing M, requires enormous exact real decoder coefficients, and is not in the position-only archived-key class. For the Phase 15 head ceiling a conservative sufficient $m$ is $m\ge\max(96,2^{4M})$, since then $H\le1+m2^{4M}\le1+m^2$. This fixed-axis threshold is explicit, not realistic. No rounded-decode claim. |

Acausal transposition and receiving heads that dynamically query the raw records after reading a page are not legal. Nor may we substitute a hypothetical bounded-message causal oracle for the fixed-weight rounded sum. The two main new results below concern precisely these actual sums.

## 2. Exact rounded dependency, not small-weight deletion

Let a prefill head have fixed public weights $w_s$ on a nonempty causal prefix. Each raw coordinate belongs to a common uniform grid $\Delta\mathbb Z$ intersected with a representable bounded interval; let $|V_s|\le B$. Rounding is nearest, with any fixed tie convention and optional saturation at the extreme grid words.

**Lemma 1 (rounding-cell envelope).** Suppose for every assignment of the records in a public set $E$ the interval
$$
\left[\sum_{s\in E}w_sV_s-B\sum_{s\notin E}w_s,
       \sum_{s\in E}w_sV_s+B\sum_{s\notin E}w_s\right]
$$
lies wholly in one rounding cell, coordinate by coordinate. Then the actual rounded observation is exactly a function of records in E. This is a sufficient condition; inclusion of endpoints must respect the actual tie rule. More generally one can use certified asymmetric local bounds on the omitted sum. Proof: every legal full assignment has its exact observation in the displayed interval. All elements round to the same word, which can be computed from the local assignment.

In particular a designated position i with
$$
2B(1-w_i)<\Delta/2                                               \tag{1}
$$
returns its raw word exactly: $|\sum w_sV_s-V_i|\le2B(1-w_i)$. This is a **strict rounding-cell theorem**, not a stability assumption on the final prediction. It allows *any* write map after rounding, of arbitrarily high gain.

Here is an actual Phase-15-matched all-input certificate. Use the public length-$2m$ sign code $c(t)$ of Phase 15 §2.1, with pair distance $>2m/16$, key $c(t)$ and query $\lfloor48\sqrt{2m}\rfloor c(i)$. The scores lie in $[-96m,96m]$, the target gap exceeds $11m$, and the nuisance mass is strictly below $T e^{-11m}$. All entries of the real softmax matrix are positive. Since $e>8/3$ and $3^{22}<2^{35}$,
$$
T e^{-11m}<T(3/8)^{11m}<T^{-29/2}.
$$
For p-bit signed fixed-point words $2B\le2^p\Delta$, the ratio in (1) is at most $2^{10m+32}T^{-29/2}=2^{32-9m/2}<1/2$ at $m\ge16$. The source word lies on the grid, so even the most adverse allowed raw values cause **zero** error after rounding. The same bound holds for every permitted causal mask containing i. It also holds if all scores differ by a bounded amount preserving the $11m$ gap (the explicit local key perturbation in Phase 15 is one example; here raw keys remain position-only as requested). Query-self is not a new independent source. The code existence argument is the elementary random-linear-code union bound in Phase 15, not a lookup oracle.

The exact-real, unrounded prefill does not have this property. A tiny positive coefficient can transmit another record and an arbitrary write can decode it. Likewise the lemma is not an assertion about unrestricted general float grids: for a nonuniform grid one must use the actual distance to the nearest rounding boundary at the designated word. If raw values outside the observation grid's range were permitted unboundedly, (1) could fail. This is why the fixed-point and unbounded models are kept separate.

## 3. Theorem A — a matched physical packet separation and separate key-incidence charge

Let every acyclic head return an exact raw word by Lemma 1 (or some bounded exact envelope), with a **common input- and seed-independent** union $D_t$ of the source positions needed at row t, including its own record. Suppose $|D_t|\le b$ and let $d_v$ be the archived value dimension. Each writer is arbitrary, including arbitrary discrete label/payload dependence. Keys are payload-independent. We separately count the number of archive keys that can vary when a single active source varies.

As in Phase 15 §5.3, the sum of source incidences is at most Tb. At least $T/2$ sources have incidence at most $2b$ (or there are more). On those sources connect two if they occur together in any $D_t$. The degree is at most $2b(b-1)$. Greedy selection gives an independent set of size at least $T/[2(2b(b-1)+1)]$. Take a subset of size $K=2^\kappa$ at least $T/[4(2b(b-1)+1)]$, and set $r=2b$. Each archive row depends on at most one active source, and each active source influences at most r rows. We require $K\ge2^{16}$. Fix outside records via the independent-permutation missing-label distribution, outside payloads +1. Remaining labels on each axis are independent uniform permutations of the K missing labels, and shared active signs remain independent fair. Choose the query uniformly among the missing labels and axes. Since the active set was chosen independent of public seed, the original per-input randomized error guarantee applies. All labels and both payload variants of the writer are retained within each active group as arbitrary local functions.

**Refined key-incidence law.** Suppose after fixing outside records at most $r_K\le r$ of the keys in each active group depend on that active source. The identities of these possibly varying key slots must be predetermined given the outside records and seed, not selected by unknown inside tuples. Position-only archive keys have $r_K=0$. If the archived key is any payload-independent function of its own record alone, $r_K\le1$, even though values may depend arbitrarily on the entire packet. For unrestricted packet-dependent payload-independent keys use $r_K=r$.

Attach just the possibly varying key words as the local mark. Its entropy is at most $r_K d_k p$ bits. The rest of the keys are fixed by the outside records and seed, so they cost no entropy. Conditional on this local mark, the group value contrast across its r rows is linear in at most $r d_v$ unknown reals; the numerator directions at every head/query are fixed locally. All denominators are independent of active payload signs, but may depend on the full label array. Use the Phase 10 parallel-head engine and the Phase 15 group reduction: augment the first-layer numerator statistics by 1, dimension $h=H_{\rm dec} k_1+1$; exact maximum-volume normalization allows every denominator direction, rather than treating label-dependent denominators as constant. The nested reference pattern, size-biased permutation forcing and sampled leverage argument concern these K grouped signs. The local projection dimension is at most $r d_v$ and the mark charge is at most $r_K d_kp/M$ per uniformly chosen axis: prior to conditioning the M labels of that source are independent uniform labels; entropy subadditivity gives the charge without any posterior-independence assumption. In Phase 10 Eq. (7) (also Phase 15 Eq. (9)), substitute these two quantities. This gives the new separate-incidence bound
$$
\boxed{r d_v\ge \frac{K}{192Q}\,2^{-3 r_K d_kp/(2M)}.}             \tag{2}
$$
Here for final depth $D\ge2$, $l=D-1$, hidden widths $k_1,\ldots,k_l$, $k_{\rm tot}=\sum k_j$,
$$
P_*=\prod_{j=1}^{l}(100lk_j)^2,\quad
D_*=8(M+1)[h(M+5)\kappa+64],\quad
Q=h^3P_*[D_*+2(100(k_{\rm tot}+1))^2+2]+h.
$$
An affine output can be realized with a width-two hidden layer. The proof uses the previously self-contained Phase 10 discrete engine, not an external lower bound; the new steps are exact reduction of physically dense rounded reads to functional envelopes, and splitting the value incidence from the variable-key incidence. No approximation of the actual final decision, no conditioning on its correctness and no count of write ReLUs are used. This is not a general rounded receiving-channel theorem: rounding at decode introduces new comparisons not accounted for in Q.

**Matched constants.** Choose exactly the Phase 15 positive resource ceilings $C_*=2^{\lceil\log_2 m^6\rceil}$, $H_{\rm pre}=C_*+2m\le3m^6$, $H_{\rm dec}=2C_*+2m\le5m^6$, $d_v\le5m^5$. Assume every prefill head is the certified positional copy of §2 with its predetermined address (a common envelope suffices for all seeds), but allow arbitrarily nonlinear acyclic writes and any admissible receiving queries and fixed real ReLU/residual final coefficients of depth $D\le5$, width $k_j\le m^{30}$. These ceilings cover Phase 15 A's final bit circuit: at most $64[H_{\rm dec}d_v+(2mK_{\rm page}+2C_*)(w+1)+1]$ units per layer suffice for its bit saturators, equality gates, payload gates and output; $K_{\rm page}\le2m^3$, $w\le2m$ there, so this is below $m^{30}$ at $m\ge96$. Then $b\le4m^6$, $r\le8m^6$, $K\ge T/(2^8m^{12})$, $\kappa\le m$, $h\le6m^{36}$. At $m\ge16$ and $M\le m^3$, conservative estimates are $P_*\le2^{72}m^{240}$, $D_*\le2^{10}m^{43}$, $2(100(k_{\rm tot}+1))^2+2\le2^{20}m^{60}$, $Q\le2^{120}m^{410}$. For $M=m^2$ or $m^3$ and $r_K\le1$, $3r_Kd_k p/(2M)\le36$ (since $d_kp=20m^2+64m$); for position-only archive keys it is zero even at fixed M. Equation (2) therefore requires
$$
40m^{11}\ge r d_v\ge 2^{m-172}/m^{422}.                           \tag{3}
$$
At $m\ge8192$, $2^m>2^{178}m^{433}$ (check at 8192 and use $(1+1/m)^{433}<2$); also $K\ge2^{16}$. Contradiction. The bound is conservative; no smaller threshold is claimed.

This is a **restricted matched separation**: the recurrent Phase 15 A uses precisely such *physical position-copy heads* on raw/archived/blended words, but parent page reads access previously computed packets, not raw records. Its actual functional source envelope grows across chunks and can cover exponentially many positions. Its six-affine-layer writer works at the same rounded prefill precision, and the final exact decoder meets the stated width/depth/head caps. The acyclic copy family fails even with arbitrary writers. The positive side covers the entire context, not just a ready prefix, and both payload variants. For a general acyclic fixed-weight head that aggregates many records rather than copying a bounded number, no such envelope is justified. A seed-dependent, input-independent address pattern without a common envelope also requires a separate randomized argument. Neither is silently included. If the archived key itself can vary in every packet row, $r_K=r$ may make (2) vacuous; this is explicitly the general payload-independent-key gap.

### 3.1 Stronger cover law when both stages really round to positional copies

In the fully rounded version suppose archived values are representable on the same fixed-point grid and each receiving head is certified by (1) to return its addressed archive word for every legal input. The address of each receiving head may depend on the public query and seed, not on the unknown records (one parallel read). There are at most $H_{
m dec}$ such addresses. Allow arbitrary final decoding; even content-dependent archive keys are harmless provided the all-input copy certificate for the specified position holds. Each acyclic raw packet has size at most $b=H_{
m pre}+1$. Its addresses can depend on the seed; **no common envelope** is needed in this variant.

Fix the seed and query. The union U of input sources influencing the selected archive words has size at most $H_{
m dec}b$ and is independent of the records. Under independent uniform permutations and uniform query, the target position I conditional on query and seed is uniform in $[T]$, so $Pr(Iin U)lemin(1,H_{
m dec}b/T)$. Fix all labels and all payloads except the target's shared bit. If $I
otin U$, the actual rounded response vector is unchanged when that bit is flipped; even an arbitrary nonlinear final decoder cannot predict a fair independent sign better than probability one half. Hence any per-input error $
arepsilon$ requires
$$
oxed{H_{
m dec}bge(1-2
arepsilon)T.}                         	ag{3a}
$$
For the axis-specific task the same shared restriction suffices. This is not a cell-probe assumption substituted for softmax: both exact-copy steps follow from the physical rounded attention certificate. It is not a lower bound when a receiving head returns a nontrivial pooled rounded sketch, or when an exact unrounded receiving head preserves the tiny non-target contributions.

With Phase 15 A's actual public position queries and bit-valued archived bank, pure frozen decode (or the known preceding-chunk blend) satisfies the same head-gap certificate; blended half bits are representable and recoverable by the public factor two. The recurrent proof uses the actual post-commit words, and their raw dependency sets are no longer size b. On the acyclic side $H_{
m dec}ble20m^{12}<0.8T$ already at $mge96$ (check $2^{96}>25cdot96^{12}$ and monotonicity). Thus this is a fully matched **restricted** separation at the positive theorem's own validity threshold, with both writers and final decoders arbitrarily nonlinear in the acyclic copy family, and with arbitrary content dependence of archived keys subject to the same exact copy guarantee. It is distinct from (2), which allows *any exact-real receiving head* at the price of the ReLU readout and key-incidence conditions. Neither is a proof against arbitrary acyclic pooled prefill.

## 4. Theorem B — what exact cross-cut rank actually buys

Let $I=[1,N]$, $U=[N+1,T]$, $n_U=T-N$. Across all suffix receiving positions and prefill heads stack the prefix weights in a real matrix $W_{U,I}$ with $n_U H_{\rm pre}$ rows, $N$ columns, rank r. Fix seed and **all suffix raw records**. Write any rank factorization $W_{U,I}=AB$, with B of size $r\times N$. For raw coordinate v let $x_v=B(V_{s,v}^0)_{s\in I}\in\mathbb R^r$. Every suffix scalar observation before rounding has the form
$$
A_a x_v+c_{a,v},                                                  \tag{4}
$$
where $a=(t,h)$ and $c_{a,v}$ is determined by those fixed suffix records. This is exact even if raw values are unbounded, weights irrational, or the rank basis extremely ill-conditioned. It does not imply that rounding the r basis coordinates preserves the observations.

**Lemma 2 (conditional rounded cut mark).** With any fixed monotone scalar quantizers having at most $2^p$ outcomes, the collection of all rounded suffix observations, for fixed suffix data and seed, has at most
$$
 (1+2 n_U H_{\rm pre}(2^p-1))^{r d_v}
$$
possible patterns. Consequently it can be specified by a binary mark of length
$$
B_{\rm cut}=\left\lceil r d_v\log_2(1+2n_U H_{\rm pre}(2^p-1))\right\rceil. \tag{5}
$$
For each coordinate, each quantizer has at most $2^p-1$ ordered transition boundaries. Their inverse images in (4) are affine hyperplanes (discard constant tests). The complete ternary sign arrangement including exact ties has at most $\sum_{j=0}^r2^j\binom nj\le(1+2n)^r$ cells for n hyperplanes, by addition of a hyperplane and its induced arrangement in dimension one lower. On each cell all rounded outputs are fixed, irrespective of decoding conventions at ties. Multiply over independent coordinates as an upper bound; no independence of inputs is asserted. A canonical finite enumeration of the patterns conditional on suffix records yields the mark, without computing an unstable approximate rank. The additional cost above $r d_v p$ is logarithmic in the number of observations. In particular uniform prefix weights $w_{t,s}=1/t$ have r=1 and exact bounded conditional suffix-output entropy. The conditional mark can depend on *both* halves and on payloads. It is not a one-way p-bit message from the prefix that works for every suffix, not independent of permutations, and not necessarily a mark computable by a small network. Section 5 shows why the stronger one-way interpretation is false.

### 4.1 A two-cut width/entropy law, without assuming affine writes

This gives a useful genuine lower bound for a class of low-rank acyclic readers, while explaining why low **prefill** cross-cut rank alone does not close the problem.

Fix all labels and suffix payloads, with shared prefix bits independent fair. Alternatively let all $MN$ prefix axis-specific bits be independent fair. Let $P=N$ in the first case (query a fixed axis) and $P=MN$ in the second, and consider all P public label queries whose targets are in I. For every seed and fixed labels, if archived keys are payload-independent, the entire receiving softmax weight matrix for these queries/heads is fixed. Denote its restriction to I by $W_{\rm dec,I}$, of size $P H_{\rm dec}\times N$, with exact rank $r_d$. We may use a uniform upper bound on r and $r_d$ over seed and labels. If keys depend on payloads, this argument no longer applies. In the general payload-independent-key case the keys can be arbitrary functions of all labels: we fix the actual labels, not condition on the random keys and claim uniform permutations.

Conditional on a cut mark from (5), all suffix archived values are fixed; the suffix raw records were fixed and the writer is deterministic. Earlier archived values can still be arbitrary functions of earlier data. Their entire contribution to all receiving heads is in an affine image of $r_d d_v$ real variables, using a rank factorization of $W_{\rm dec,I}$. For arbitrary query-dependent depth-D ReLU/residual final heads, the number of simultaneous predicted P-bit vectors for any fixed mark is at most
$$
(1+2P)^{r_d d_v}\prod_{\ell=1}^{D-1}(1+2P k_\ell)^{r_d d_v}.
$$
Indeed each layer on a fixed previous-mask region imposes at most $P k_\ell$ affine tests in the same variables; the region is convex with possibly open or lower-dimensional faces, and the bound on ternary arrangements applies. The final P thresholds add the first factor. This is exact, with arbitrary gain and tie rules. An affine head uses only the final factor.

There are at most $2^{B_{\rm cut}}$ choices of cut mark, so the entropy of the prediction vector, conditional on seed, labels and fixed outside payloads, is at most the log of the resulting product. Per-input error $\le\varepsilon$ implies entropy of the error vector at most $P h_2(\varepsilon)$ by subadditivity and Jensen, also averaged over seed. The P desired bits are independent fair before accessing the prediction vector. Each is determined by its prediction and error bit. Therefore
$$
\boxed{P(1-h_2(\varepsilon))\le
 B_{\rm cut}+r_d d_v\left[\log_2(1+2P)+\sum_{\ell<D}\log_2(1+2P k_\ell)\right].}       \tag{6}
$$
One could use average ranks instead of uniform upper bounds by averaging the logarithmic count over fixed seed/labels. The proof handles completely arbitrary nonlinear writers, including dependence on both labels and payloads; it never assumes the cut mark is independent of the desired bits. For rounded decoder observations followed by **arbitrary** nonlinear decoding, apply Lemma 2's arrangement argument again to the $P H_{\rm dec} d_v$ receiving observations and replace the square bracket in (6) by $\log_2(1+2P H_{\rm dec}(2^p-1))$. Once the entire rounded query-response array is specified, all predictions are fixed. No extra final-head assumptions in this precision variant.

For instance at $N=T/2$, both r and $r_d\le T^{1/2}$, $d_v\le5m^5$, Phase 15 head ceilings, $D\le5,k_\ell\le m^{30}$, $M\le m^3$, the RHS is bounded by $2^{12}T^{1/2}m^6$ for both precision variants at $m\ge16$ (logs bounded by $40m$ per term; the rounded-decoder log also bounded by $40m$). Meanwhile $1-h_2(\varepsilon)>1/2$ since $h_2(1/10)<1/2$. At $m\ge512$, $T^{1/2}>2^{14}m^6$ and even P=N is too large. More generally simultaneous sublinear polynomial ranks suffice at polylog widths. This is an unconditional **two-cut** obstruction, not the claimed low-prefill-rank-only theorem. If the early archive has full-rank late response, its contribution cannot be discarded: $r_d=N$ is entirely possible at fixed $d_k=2m$. Conditioned on (5) the early writers still depend on their own raw prefixes, so the exact packet reduction does not follow, and conditioning on a payload-dependent mark would also destroy the independent-sign premise of the pivotal lemma. Neither defect is repaired by invoking a small mutual information number.

## 5. Rank-one prefix channel whose universal rounded sketch costs linearly many bits

Here is a counterexample to the proposed unconditional replacement of the entire suffix prefill by $r d_v p$ bits of *prefix-only* information. It is an actual causal position-only softmax of rank-one cross cut, not an arbitrary signed matrix.

Let $N=T/2$, one head and one active scalar raw coordinate (pad the other widths as required). Let positions s and N+s use the same key $(s-1,0,\ldots,0)$. Choose the fixed query with first coefficient $\sqrt{d_k}\log b$, where $b=(2N+1)/(2N)>1$, other coefficients zero. All scores lie in $[0,1]$, the keys are integer words, and positional queries are real as in the score-bounded model. At every suffix row the prefix weights are proportional to $(1,b,\ldots,b^{N-1})$, hence the cross cut has rank exactly one. If finite-word queries are also required, take instead the grid query $T^{-1}$ in the first coordinate. Then $b=\exp(1/(T\sqrt{d_k}))$ is transcendental by the classical Hermite–Lindemann theorem (as in Phase 14); the same proof below works. The rational-base version needs no transcendence theorem or finite-precision approximation of the read.

Let prefix payloads be $x\in\{0,1\}^N$, suffix payloads $y\in\{0,1\}^N$, labels fixed identity, values in the prefix $\Delta x_s$ and in the suffix $\Delta(1-y_s)$. At the last prefill row, with $F(x)=\sum_{s=1}^N b^{s-1}x_s$ and $Z=\sum_s b^{s-1}$,
$$
 O_T^{\rm exact}=\Delta/2+\frac{\Delta(F(x)-F(y))}{2Z}.           \tag{7}
$$
The rounded observation is 0 or $\Delta$, depending exactly on the comparison of $F(x)$ and $F(y)$, with its fixed tie rule. No extremely small raw coordinate: only 0 and the legal grid word $\Delta=T^{-4}$. No large score. The weight vector has positive entries bounded within a factor e. In particular the phenomenon is not a sparse-read construction.

For distinct bitstrings $F(x)\ne F(y)$. In the rational version, the difference is a nonzero integer polynomial with coefficients in $\{-1,0,1\}$; after removing its lowest power of b the constant and highest coefficients are $\pm1$. A rational root in lowest terms must have numerator and denominator dividing these coefficients by reduction of the cleared polynomial modulo them; hence the only possible rational roots are $\pm1$, contradicting $b>1$. In the finite-word-query version nonzero integer polynomials cannot vanish at a transcendental b. Sort the $2^N$ distinct codes and label their ranks by N-bit integers.

**Theorem C (one-way cut obstruction).** Any randomized one-way message depending on the prefix x and public/independent randomness only, from which the suffix can recover the last rounded scalar bit in (7) for every x,y with error $\varepsilon<1/10$, must have at least
$$
N(1-h_2(\varepsilon))                                             \tag{8}
$$
bits in the worst-case fixed-length budget. For zero error the exact bound is N bits, achieved by sending x.

Proof: interpret Alice's x via its uniformly random N-bit rank $U$. To recover its jth bit given its preceding bits (most significant first), Bob chooses a rank with that prefix at the middle boundary of the remaining interval: choose the lower endpoint of the upper half for an inclusive comparison, or the upper endpoint of the lower half for a strict comparison. This is a valid y, computable from j and the earlier bits; not dependent on the unknown remaining bits. The rounded comparison recovers bit j with error at most $\varepsilon$. For the message L and independent seed R, the conditional entropy of each bit given L,R and the preceding true bits is at most $h_2(\varepsilon)$: use the specified estimator, its one-bit error, and Jensen (private receiver randomness can be independently included in R). The chain rule gives $H(U|L,R)\le N h_2(\varepsilon)$, while $H(U|R)=N$. Thus $H(L|R)\ge N(1-h_2(\varepsilon))$. This proves (8) from scratch. In zero error H(L|R) is at least N, and raw prefix bits suffice. No imported pointer-chasing argument.

In contrast a mark allowed to depend on y can simply specify the rounded final bit. For the whole suffix the arrangement bound (5) gives $O(p+\log T)$ bits at rank 1 and one active dimension, conditional on y. Thus **conditional entropy and suffix-independent communication have fundamentally different rank laws** even under ordinary p-bit raw values and nearest-grid rounding. A low rank real latent statistic can act as a high-information comparison operand despite finite observed words. This is not an acyclic all-axis lookup escape: (7) solves a comparison, not arbitrary permutation retrieval. It identifies exactly why one cannot turn (5) into a small prefix-only cache or combine it blindly with a communication cut. Padding the unused scalar coordinates with zeros meets the surplus-width allowances without changing this obstruction.

## 6. Dense full-rank rounding countermodels

### 6.1 Actual bounded-key softmax: full cross-cut rank arbitrarily close to uniform

Use $N=T/2$, keys $(s,0,\ldots,0)$, s=1..T, and suffix query t with first coordinate $\sqrt{d_k}\log b_t$, where $b_t=1+t/T^6$. The weights are
$$
 w_{t,s}=b_t^s/\sum_{a\le t} b_t^a, \quad s\le t.
$$
For the N suffix rows and N prefix columns the unnormalized matrix is a Vandermonde times nonzero row factors: determinant $\prod_{t>N} b_t \prod_{N<t<t'\le T}(b_{t'}-b_t)>0$. Denominator normalization preserves rank. The scores are in $[0,T^{-4}]$, and $b_t^T\le e^{T^{-4}}<2$. Every weight lies between $1/(2t)$ and $2/t$; at the final row between $1/(2T)$ and $2/T$. By choosing the scale smaller, the entire matrix approaches uniform prefix attention, of cross-cut rank one, with no change to this exact rank. For a finite-word query version take first coefficient $t/T^6$ (representable with 6m fractional bits), base $b_t=\exp(t/(T^6\sqrt{d_k}))$; the same strict inequalities, Vandermonde proof and following sign proof hold. These scores are polynomially small; no numerical-rank assumptions.

Nearest-grid output at t=T can distinguish two equal-uniform-sum prefix records with the SAME fixed suffix. Write $a=T/4$ and $b=b_T$. Suffix positions are consecutive alternating 0,$\Delta$, ensuring balance in the suffix. In the prefix put $\Delta$ exactly in positions 1..a in one input, and exactly in positions a+1..2a in the other (zeros elsewhere). Both uniform full-read outputs are exactly $\Delta/2$. Half the signed unnormalized difference against the uniform boundary is proportional to the sign of
$$
\pm E+E_U,\quad E=\sum_{s=1}^a (b^{s+a}-b^s)\ge a^2(b-1),\quad
|E_U|\le 2a(b-1).
$$
The suffix inequality pairs adjacent terms and uses $b^T<2$. Since a>2, the signs are strict opposite. Rounded outputs are 0 and $\Delta$ even as $b-1$ tends to zero. This is an actual full-rank dense softmax, with grid-valued finite payload bits and identical suffix. The observation difference can be much smaller than the grid step **before** rounding. This refutes the universal implication that small neglected weights or closeness to low numerical rank makes rounded observations equal. It is not a many-query retrieval construction and does not show that all dense full-rank softmax sketches retain $\Omega(T)$ bits conditionally on suffix.

### 6.2 A maximal-bit stochastic relaxation, and its exact geometry failure

A stronger abstract matrix example clarifies what a proof exploiting only stochasticity would miss. On the cut $N=T/2$ choose the N prefix weights of suffix receiver $N+i$ to be
$$
W_{i,s}=\tfrac12[(1-\delta)/N+\delta\mathbf1_{s=i}],\qquad 0<\delta<1/N.
$$
Assign the other half weight uniformly among its visible suffix positions. The prefix weights are dense, nearly uniform, and have rank N, and all rows are causal. Use grid-valued prefix raw values $2\Delta x_s$ with balanced $x$ (exactly N/2 ones), all suffix values zero. Every suffix rounded output is exactly $\Delta x_i$: the exact value is $\Delta/2+\delta\Delta(x_i-1/2)$, on the strict corresponding side of the midpoint. Thus the rounded suffix transcript carries at least $\log_2\binom N{N/2}\ge N-\log_2(N+1)$ bits even as $\delta\downarrow0$. No noise or extra dynamic range. This demonstrates why a generic low-variation/numerical-rank argument treating these as stochastic matrices is false.

But this precise square cut **cannot** arise from a single bounded-dimension shared softmax key bank at $d_k=2m<N-1$. Entrywise log of the prefix matrix is a constant matrix plus $\lambda I$ with $\lambda=\log(1+\delta N/(1-\delta))>0$. Right-centering by $P=I-\mathbf1\mathbf1^\top/N$ therefore gives rank N−1. For actual score matrices $QK^\top/\sqrt{d_k}$, entrywise log weights differs by row constants (including suffix normalizers); right-centering has rank at most $d_k$. This holds for arbitrary input-independent real keys and queries, not just integers. The example may be used to refute a stochastic-only lemma, **not** as a matched acyclic construction. The actual dense matrix in §6.1 passes the geometry condition but establishes only a rounding-sensitivity obstruction. Conflating those two witnesses would be a false escape.

## 7. Exact ledger and next mathematical boundary

* Physically addressed rounded acyclic reads now admit the both-stage rounded exact cover law (3a) at the positive threshold, and (with public common exact envelopes) admit a genuine matched lower law versus recurrent Phase 15 A, even arbitrary acyclic write maps and with local content-dependent archived keys at growing axes. This is a new restriction on the **actual** prefill weights, not a declaration that every dense matrix is sparse.
* Exact low cross-cut rank gives a finite conditional arrangement mark and a quantitative two-cut law. It does **not** yield a cheap suffix-independent communication message: §5 refutes that proposition with a sharp linear-bit comparison lower bound even at rank one. Nor does a low conditional mark alone decouple signs or eliminate early archived contributions.
* Arbitrary dense full-rank, bounded-key, fixed-weight prefill with rounded observations, arbitrary nonlinear writer and arbitrary late read remain unresolved. The rank-one comparison witness means a rank-based proof must be conditional or avoid one-way simulation; the near-uniform rank witness means a perturbation proof must account for data-dependent proximity to exact rounding cells. The remaining challenge is to bound **label-addressable collective computation** from many such rounded comparisons with the actual shared exponential score geometry. One scalar comparison does not unpack a permutation, but a collection of T polylogarithmically wide distinct comparisons may encode much more than an individual one. Neither the local packet law nor two-cut entropy addresses full cross rank and full receiving rank simultaneously.
* No result here finds an acyclic growing-axis escape; no unconditional general separation is established. The enormous thresholds in §3 are sufficient only for the typed mathematical model, not an empirical claim at ordinary contexts. No experimental prediction is warranted.

## 8. Targeted certificates

Run `python3 working/addressing_order/check_phase16.py`. The standard-library script verifies the physical grid-copy margin on dense rational causal heads, the exact cover constants, the exact rational rounding comparison on full binary fibers, both tie conventions and the augmented-prefix rank-bit extraction; the failure of rounding a rank basis; rational dense softmax Vandermonde ranks and strict midpoint signs; balanced diagonal perturbation output codes with arbitrarily tiny rational perturbations; exact grid and packet margin constants and conservative matched nonvacuity inequalities. These finite checks supplement the analytic proofs, not a substitute for the general claims. Only this report and the script are new.
