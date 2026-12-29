# Addressing Order, Phase 17 — independent fiber orientations for finite-state causal prefill

**Regime and verdict: PARTIAL LAW + EXACT BARRIER ISOLATED.** Take $T=2^m$, $m\ge16$, $M=m^2,m^3$ or fixed M, independent permutations of $[T]$, shared or axis-specific binary payloads, $C=T,J=1$, $L_{\mathrm{prefill}}=L_{\mathrm{dec}}=1$, total shared key dimension $d_k=2m$, $A=100m$, $p=10m+32$, ordinary fixed-point grid $\Delta=T^{-4}$ within p bits (representable magnitudes $\le2^{p-1}\Delta\le T^{10}$), $H_{\mathrm{pre}},H_{\mathrm{dec}}=O(\mathrm{polylog}\,T)$, strict surplus $d_v=O(\mathrm{polylog}\,T)$, $d_vp/(Mm)\to\infty$, randomized per-input $\varepsilon<1/10$. Prefill weights are public, uniform or globally factorable $w_{t,s,h}=a_{t,h}^{\top}b_s$ for $s\le t$, total semiseparable state rank $r=O(\mathrm{polylog}\,T)$ including all heads. **No receiving-rank restriction anywhere: $r_d=T$ is allowed.** Theorem A (§2–4) proves a near-linear width law for arbitrary nonlinear writers with **raw prefill values independent of the free lookup LABELS** (they may depend arbitrarily on PAYLOADS, position, seed, and fixed other axes), and finite-word block increments, including all uniform grid-valued prefill (r=1) in this label-independent subclass and semiseparable lattice coefficients. It covers arbitrary payload-independent archived keys, parallel exact-unrounded decode with affine or constant-depth signed/residual ReLU head; also single-head payload-dependent archived keys. The new proof uses independent complementary couplings within block fibers, not conditioning on independent signs after fixing payload-dependent marks. Equations (7)–(8) give explicit bounds, with Phase 15-sized caps $H_{\mathrm{pre}}\le3m^6,H_{\mathrm{dec}}\le5m^6,d_v\le5m^5,D\le5,k_\ell\le m^{30},r\le m^2,p_b\le10m+32$ a conservative block schedule and nonvacuity threshold $m\ge8192$ ($T_0=2^{8192}$, enormous); fixed M is covered with position-only archived keys. Theorem B (§5) separately handles **payload-independent, label-dependent raw prefill** and arbitrary writers when the entire rounded observation path has at most $2^B$ possible patterns per seed, with $B\le T^{1-\eta}$ for some $\eta>0$; full-rank exact decode, general payload-independent keys or one-head payload-dependent keys. It does NOT follow from low cross-cut rank. Explicit threshold examples below. The fixed-M parallel exact-real record-local escape of Phase 8 remains valid by ignoring prefill. Exact and p-bit rounded decode countermodels are separated; no general rounded-decode lower bound is proved. Unbounded/non-grid values and unrestricted real factor coefficients may have singleton exact state fibers even at rank one (§6). No growing-axis acyclic escape or unconditional low-rank/full-decode-rank theorem for arbitrary label- and payload-dependent prefill is claimed.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first: the observation path is not the state at one cut

Keep the same typed shared-bank model and finite-word conventions of Phase 16. In particular all heads share the total key dimension, and late queries do not adapt between heads. No stock-kernel implementation is asserted.

### 1.1 Actual rounded uniform prefill can preserve a whole bit path

Take one raw coordinate $x_t\in\{0,1\}$, uniform causal prefilling, and write the rounded observation $o_t=\operatorname{round}_\Delta(S_t/t)$, where $S_t=\sum_{s\le t}x_s$, into the archive. Let $o_0=0$. Then
$$
|t o_t-(t-1)o_{t-1}-x_t|\le (2t-1)\Delta/2<T^{-3}<1/2.
$$
Thus the entire rounded observation path is injective on the binary input cube, despite exact cross-cut rank one at EVERY cut. Each individual running sum uses only $m+1$ bits. The statement remains true if $x_t$ is the low bit of a label on an actual permutation: there are exactly $\binom{T}{T/2}$ distinct balanced paths. Consequently a label-only rank-one prefill can have path entropy at least $T-\log_2(T+1)$, not polylogarithmic. This is an explicit obstruction to replacing the entire path by a single rounded cut mark.

It is also possible to recover a prescribed POSITION in one two-head receiving read, with exact or rounded decode, and full-rank receiving weights. Use the public sign-position code and query gap $>11m$ of Phase 15 §2.1. Store $o_t$ and read addresses t and t−1 (the latter omitted at t=1). Each receiving head copies its addressed word after rounding by the strict cell certificate of Phase 16 §2; in the exact-real version the total scalar error multiplied by $2T$ is still $<1/4$ since all written values lie in [0,1]. The affine difference and threshold at 1/2 recover $x_t$. The matrix of the first position heads over all T positions has each diagonal entry $>1/2$, hence is invertible by strict row diagonal dominance: if $Wx=0$, a largest-magnitude component of x contradicts the strict dominance inequality. This is genuine full-rank attention with ordinary words but is NOT permutation lookup: the query is the position, not the unknown inverse image of a label.

As a stronger warning, even an entropy deficit of one bit does not imply a pivotal coupling: conditioning independent fair signs on their product leaves every single-coordinate marginal fair (T≥2), all but one coordinates independent, but the fiber contains no pair differing in a single coordinate. Raw uniform prefill can compute this mark by summing bits and a nonlinear writer taking parity. The deficit is one, not T; naive independent-sign proofs still fail.

### 1.2 Screen of proposed escapes

| Proposal | Result |
|---|---|
| Decode consecutive uniform prefix averages | Recovers raw POSITION words, by §1.1, not labels' inverse images. |
| One fixed rank-one prefix statistic plus many suffix threshold comparisons | Phase 16 conditional arrangement bound still applies when the suffix is fixed. It cannot unpack an arbitrary long prefix despite possible exact comparison complexity. |
| Distribute many nonlinear writers along a growing prefix | Whole path can be injective, so neither a single-state bit count nor one cut excludes it. |
| Uniform pooling / hash buckets in each small block | Querying a common hash bucket across many blocks gives many entries from other blocks; no global index built. Direct block-copy envelopes have Phase 16's restricted law, not a rank-one aggregation theorem. |
| Rank-one exponential weights | Exact latent states may be injective, even with finite raw words and scores $O(1)$; rounded scalar then exposes ordered comparisons, not full unpacking. §6 precisely distinguishes this from a lattice state. |
| Fixed M and unrestricted content-dependent archived keys, exact decode | Phase 8 §1.1 annihilator ignores prefill; therefore every fixed M escapes in that model, with $H_{\mathrm{dec}}=1+\lceil m/(2M)\rceil(2^{2M}-1)^2$ for $m\ge\max(16,2M)$. To fit $H_{\mathrm{dec}}\le5m^6$, the explicit sufficient $m\ge\max(96,2^{4M})$ works. The coefficients can be extremely ill-conditioned. No rounded-decode analogue claimed. |

No tested general growing-axis acyclic escape follows. The rest of this phase gives new positive lower mechanisms which apply without a decode-rank cap, rather than claiming the search proves impossibility.

## 2. Finite-state blocks without conditioning away their bits

Partition T positions into $G=T/b$ aligned consecutive blocks of common power-of-two length b. Fix seed R, and fix completely the labels of any axes not used in the hard distribution. Retain M free axes (in the formulas below M denotes the number of free axes); their permutations remain independent uniform. All payloads in the actual hard distribution are independent fair signs, shared across axes (also a legal restriction of axis-specific tasks). Assume the raw value maps are independent of *these* label permutations; they can be arbitrary functions of a record's own sign and the position, seed and fixed labels. This assumption is important: it does not require the writer to ignore any label, or to be affine, and prefill itself can transmit nonlinear payload correlations. The class includes genuinely payload-dependent prefill. For example raw prefill that uses only an explicitly fixed subset of axes and the payload is covered on the remaining axes.

For a uniform prefill, $S_t=\sum_{s\le t}V^0_s$ is an exact integer-grid running state. More generally let $S_t=\sum_{s\le t} b_s\otimes V_s^0$ in dimension $r d_v$; the factorization means every head's observation is a deterministic linear function of this state followed by its actual rounding. If coefficient coordinate $b_{s,j}$ belongs to a public common lattice (unit may depend on j) and has absolute integer coordinate $\le2^{p_b}$, each block increment has at most $B_0$ bits of possibilities, where we can take
$$
 B_0=r d_v(p+p_b+\log_2 b+2).                                    \tag{1}
$$
For uniform prefill a smaller $B_0=d_v(p+\log_2 b+2)$ suffices. Just bound the integer product and sum: there are at most $2^{p+p_b+\log_2 b+2}$ integers per coordinate. An arbitrary real factorization or merely a bound on cross-cut ranks is NOT sufficient for (1). We also allow any additive state with a public bound $B_0$ on each increment's alphabet, separately. Observations may be rounded or exact in the ensuing proof; the exact lattice increment condition is on raw state, not a finite-precision approximation to an analog one.

The key technical difficulty is that exact endpoint state marks are **payload-dependent**; conditioning on them does not leave the original signs independent. We will replace the signs by independent block *orientations*, using a coupling which preserves the original distribution and changes nearly all payloads.

### 2.1 Lemma 1 (complementary fiber coupling)

Let a fair b-bit string X be mapped by any deterministic map f to at most $2^B$ marks. There exists a distribution of (mark, ordered alternative pair $X^+,X^-$) such that:
* each endpoint is marginally a fair b-bit string and has the specified mark;
* each endpoint conditional on the mark is uniform in its fiber;
* the expected Hamming distance between the two endpoints is at least $b-\sqrt{2bB\ln2}$.

Proof. For a nonempty fiber F, let P be its uniform distribution and U the uniform b-bit cube. In bits $D_{\rm KL}(P\|U)=b-\log_2|F|=:D_F$. There is a sequential coupling of $X\sim P$ and $Y\sim U$: at step i, conditional on the joint past, maximally couple the conditional bit of X with an independent fair bit of Y. The X marginal law is maintained and each Y bit is fair even given the joint past. Its expected distance is $\sum_i \mathbb E|p_i-1/2|$, where $p_i$ is the conditional probability of X's next bit. The binary entropy inequality $1-h_2(p)\ge2(p-1/2)^2/\ln2$ follows by twice integrating $-h_2''(p)=1/[p(1-p)\ln2]\ge4/\ln2$ from 1/2 (endpoints by continuity). Cauchy–Schwarz and the entropy chain rule therefore give
$$
 \mathbb E d_H(X,Y)\le\sqrt{bD_F\ln2/2}.
$$
Use the same conditional coupling kernel to draw $X^+$ from Y and $X^-$ from the complemented Y (independently given Y if desired). Both endpoints have distribution P. The triangle inequality gives $\mathbb E d_H(X^+,X^-)\ge b-2\sqrt{bD_F\ln2/2}$. Draw the mark according to its original probability and average. Since $\mathbb E D_F=H(f(X))\le B$, Jensen proves the assertion. No independent-coordinate claim inside any fiber. Symmetrization of the two endpoints is optional.

Draw the block increment marks distributed as actual independent uniform block payloads, and conditionally sample the coupled alternatives in each block independently. Finally let each block use an independent fair orientation $\xi_g\in\{\pm1\}$ to select its alternative. Given seed R the actual payload bank has exactly the original independent fair distribution. All alternatives and increment marks are independent of the free label permutations because the raw values do not use them. We may expose all these auxiliary variables as an augmented seed, leaving the whole label array uniform and all G new orientation signs independent fair. Earlier block increments give a fixed exact initial state for every block, irrespective of the chosen orientations. A within-block archived output is now a function of its block's local M-by-b label array and just its own orientation (possibly uses any of the block's b records; enlarging the causal map this way is safe). There is no hidden dependence on earlier orientations.

If $b\ge2^{16}B_0$, a uniformly selected record differs between its two alternatives with probability at least $1-\sqrt{2\ln2/2^{16}}>0.99$. For a uniformly drawn query the target record is uniform, independent of seed/alternatives. Flipping its *block* orientation preserves the full original marginal input law: for fixed labels, alternatives and increment marks, it flips one fair independent coin. Thus the probability that the prediction flips on this operation is at least
$$
 \Pr(\text{desired bit differs})-2\varepsilon>0.79.                \tag{2}
$$
It is unnecessary to insist on correctness conditionally on a rare fiber. Both predictions have unconditional error at most $\varepsilon$ on the original per-input task. Note also why choosing deterministic far-apart strings depending on the randomized encoder seed would be unsafe; the above coupling instead has correct marginals for every seed.

## 3. Block-local pivotal and routing law with independent permutations, not independent blocks

We give the full modification of the locked Phase 10 argument needed for block label tuples. The nested-discrete small-ball and random-bin lemmas are the self-contained lemmas from Phases 9–10; we recall precisely how they apply. We never condition on the global label bank for any subsequent forcing or entropy argument.

Fix a seed (including the fiber choices), q=(j,u), and labels. Let $g_*$ be the block whose axis-j labels contain u. For payload-independent archived keys and parallel heads, let $h=H_{\mathrm{dec}}k_1+1$ and form the unnormalized first-layer numerator statistics (one block of $k_1$ coordinates per head) plus constant 1. For each block g define its contrast vector $v_{q,g}(A_g)$ as half the difference of its two summed numerator contributions. It depends only on the block labels and augmented seed. The overall statistics are affine in the independent orientations. The head denominators may depend on the full labels but are fixed when the orientations vary, by the assumed payload independence. They are not approximated. For the additional single-head payload-dependent-key case put $h=k_1+1$: use first-layer numerators with biases cleared and the positive denominator, as in Phase 10 §2. Multiply every ReLU/residual stage by that same positive denominator. Each block's contrast is again an affine statistic in its orientation. In both cases an arbitrary activation-mask history acts by affine directions in the same h-dimensional statistic space. This remains true with arbitrary real coefficients, regardless of conditioning or depth. No writer ReLU gates need be counted; writers are arbitrary maps of the block inputs.

Set $l=D-1$, $k_{\rm tot}=\sum_{\nu=1}^l k_\nu$, $J_\nu=(200l k_\nu)^2$, $P_*=\prod J_\nu$, $L_0=(200(k_{\rm tot}+1))^2$. An affine final map can be implemented with one width-two hidden layer. As in Phase 10 attach independent uniform bins to each non-target orientation, and repeatedly restrict to bin 1 with a fresh independent reference orientation pattern at each hidden layer. At each stage all former referential evaluations read actual orientations only outside its retained set, so actual signs on the smaller retained set remain independent fair given former samples and outside signs. A single affine threshold disagrees with its one-bin-resampled reference with probability at most $J_\nu^{-1/2}$ (orient the independent bin signs monotonically and apply Cauchy–Schwarz to the sum of influences). An affine threshold with target contrast magnitude a>0 has target-flip probability at most $4/\sqrt{\sum_{g\ne g_*}\min(1,|c_g/a|^2)}$ on independent retained signs, by the exact discrete clipped interval lemma of Phase 9 §2.1 (large coefficients via the antichain bound, small via the triangular Fourier bound). Ties are included. No conditioning on agreement of actual masks with reference masks. Applying the nested-reference argument of Phase 10 §3 with these constants, the probability lost by replacing the positive-target masks is at most $1/200$, and the probability lost for all hidden and output changes on a bad profile is at most $4/200$. Thus by (2) the probability of a normalized useful direction with retained clipped nuisance energy at most $L_0$ exceeds $0.79-0.025>3/4$. This step uses independence of block orientation coins, not of their individual original payloads.

For each q, define for every direction a the unconditional expected full nuisance energy
$$
 F_q(a)=\mathbb E\sum_{g:A_g\text{ does not contain }u\text{ on axis }j}
                       \min(1,|a^\top v_{q,g}(A_g)|^2).
$$
This expectation is over the *original independent full permutations*, not independent group label arrays. The retained-bin flag per block is an independent Bernoulli $1/P_*$, generated even for the target and ignored there. We need the following modified forcing count.

**Lemma 2 (block forcing).** For a sum X of [0,1]-valued block-local terms, also allowing independent per-block flags, with mean $\mu>0$, there is a size-biased coupling $X^s\le X+c$ with $c=Mb+1$.

Choose a block proportional to its mean contribution and sample its full tuple/flag according to the local size-biased law. On each axis force its b designated labels into the b positions by successive swaps; at each step the as-yet-unfixed positions have uniform remaining permutations, and swapping the desired label into the designated position leaves exactly the uniform conditional fiber. This can be checked by counting the same number of preimages for each resulting permutation of the remaining positions. Thus each specified whole block fiber is uniform, jointly across the independent M axes. Change the chosen flag only. At most Mb other original positions, hence at most Mb other blocks, have been modified; the chosen block adds one. Every term is at most one. The standard size-bias identity follows directly by conditioning on the sampled block and weighting its term. For negative $\lambda$, integration of $(\log\mathbb E e^{\lambda X})'=\mu\mathbb E e^{\lambda X^s}/\mathbb E e^{\lambda X}\ge\mu e^{\lambda c}$ gives
$$
 \Pr(X\le\mu/2)\le e^{-\mu/(8c)},
$$
using $\lambda=-1/c$ and $1/2-e^{-1}>1/8$. The same coupling gives the upper bound $\Pr(X\ge2V)\le e^{-V/(4c)}$ when $V\ge\mu$, by integrating the reversed inequality at positive $\lambda=1/c$, and $e<11/4$. This is a block-level joint permutation coupling, not replacement by i.i.d. labels.

Round auxiliary clipped square terms down to multiples of $1/T$. Their possible arrays over finite block label tuples and directions are defined by at most $2T^{Mb+2}$ affine hyperplanes in h dimensions (at most T blocks, at most $T^{Mb}$ tuples, T thresholds and two signs). The ternary arrangement count is at most $(1+4T^{Mb+2})^h$, log base 2 at most $h(Mb+5)m$. Rounding these fictitious terms changes their summed expectation by at most one; it does not round the actual attention. Use the preceding multiplicative lower tail and union bound over arrangements, exactly as Phase 10 §4, with
$$
 D_*=8(Mb+1)[h(Mb+5)m+64],\quad
 U=P_*(D_*+2L_0+2),\quad Q=h^3 U+h.                              \tag{3}
$$
Except with probability $<1/64$ for each q, every useful normalized direction on a good profile has $F_q(a)\le U$; explicitly its retained energy satisfies $P_*^{-1}F_q(a)\le D_*+2X_S(a)+2$. No conditioning on the chosen directions. Select, for every q and augmented seed, a maximum-volume basis from the finite useful normalized directions with $F_q\le U$ plus h tiny coordinate vectors as in Phase 10 §4. All useful directions have coordinate magnitudes at most one in that basis by Cramer's rule. Define $C_{q,\ell,g}=h\,b_{q,\ell}^{\top} v_{q,g}$ using its h basis directions $b_{q,\ell}$. For each q, the expected clipped nuisance sum over the h coordinates is $\le h^3 U$ (scale by h), and a large target coefficient at least 1 exists with probability $>3/4-1/64$. The target block is unique. Therefore for a uniform block g and its local tuple,
$$
 \mathbb E \sum_{q,\ell}\min(1,|C_{q,\ell,g}|^2)\le M b Q.         \tag{4}
$$
We used $MT/G=Mb$, not M. Taking a uniform label query is equivalent to taking a uniform block, uniform within-block position, uniform axis, and its label. Both agree on the true target block even when its alternative strings agree at that position.

### 3.1 Local key mark divided by block query entropy

For payload-independent keys, mark the b archive keys of a block (each at most $d_kp$ bits); conditional on that one mark and augmented seed the entire coefficient vector across all q and h basis coordinates belongs to a fixed linear image of its b archive value contrasts, dimension $s_0\le b d_v$. Fixed position keys require no mark. For one head with payload-dependent keys mark both alternative key banks, at most $2b d_kp$ bits; the dimension is $s_0\le2b d_v+1$ including the denominator contrast. Both ranks are local subspace ranks, not bounds on decode rank. No assumption is made about which queries the key actually addresses.

The query label is sampled from without-replacement tuples, so we must include the exact entropy correction. Let W be the local key mark, $A_g$ the M-by-b local labels, and $q_0$ the query from a uniform axis and slot in that block. With augmented seed and block fixed, each label marginal is uniform on [T], the joint entropy of the full tuple is $M\log_2(T)_b$. Revealing the uniform slot can only increase information. By entropy subadditivity,
$$
 I(q_0;W)\le\frac{1}{Mb}\sum_{j,s} I(A_{g,s}^{(j)};W)
 \le\frac{H(W)}{Mb}+\log_2 T-\frac{\log_2(T)_b}{b}.               \tag{5}
$$
If $b\le T/4$ the correction is at most one (by $-\log(1-x)\le2x$ for $x\le1/2$, and $\ln2>2/3$). For position-only keys the true information is zero exactly. This is where grouping pays for b keys with b possible target labels; no independent-block label premise. For general payload-independent keys use $\beta=d_kp/M+1$; single-head payload-dependent keys use $\beta=2d_kp/M+1$. These bounds hold without posterior uniformity given marks.

Perform the sampled leverage argument of Phase 10 §5 with all query blocks (a block here means the h coefficient coordinates belonging to one query, not a time block). Include each query block at probability $\rho=1/(32 M b Q)$, conditional on target-query inclusion. By (4) the probability of another large block or of total sampled small squared energy exceeding 1 is at most $1/32$ (union and Markov combined). A surviving target block has at least half of the restricted vector's squared norm (its own squared norm at least one); its trace of the orthogonal projection onto the restricted local subspace is at least 1/2. The list of trace-at-least-1/2 query blocks therefore has length at most $2s_0$ and depends only on the local mark, augmented seed, group and sample. Target hit probability $>3/4-1/64-1/32>2/3$. Under the reference law retaining mark and sampling kernel but making target query uniform independent of the mark, hit probability is at most $2s_0/(\rho MT)=64s_0 b Q/T$ by unconditional sampling followed by forced inclusion. KL divergence is at most $\beta$ from (5); binary log-sum gives $\beta\ge(2/3)\log_2(1/P_{\rm ref})-1$. Hence
$$
 s_0\ge\frac{T}{192 b Q}\,2^{-3\beta/2}.                          \tag{6}
$$
Only the previously proved discrete small-ball and nested-reference engine was reused; the coupling in §2, block forcing, entropy correction and grouping of local contrasts are new. This is not a statement about the size of the global state bit count alone.

## 4. Theorem A and explicit applicability

Combining (1)–(6) proves, for $b\ge2^{16}B_0$, power-of-two $b\mid T$, $b\le T/4$, $G\ge2^{16}$, the following exact full-receiving-rank inequalities:
$$
 \boxed{b d_v\ge\frac{T}{192 b Q}\,2^{-3(d_kp/M+1)/2}}
 \quad\text{(parallel, payload-independent archive keys)},        \tag{7}
$$
$$
 \boxed{2b d_v+1\ge\frac{T}{192 b Q}\,2^{-3(2d_kp/M+1)/2}}
 \quad\text{(single head, payload-dependent archive keys)}.       \tag{8}
$$
For position-only archived keys in (7) the exponential factor is one. All arbitrary nonlinear writers allowed by the label-independent prefill condition are covered. Labels themselves are not frozen in the writer: every block label tuple enters arbitrary local nonlinear maps, including payload/label interactions. Head query geometry and receiving rank have not entered the bound. The positive Phase 15 recurrent construction uses **free labels in prefill** and arbitrary previous committed pages; it is not in the excluded class. Neither (7) nor (8) is an unconditional matched separation against all acyclic uniform readers.

For $M=m^2,m^3$, polylogarithmic finite increment bit budgets, depths constant and heads/width polylog, choose b a sufficiently large polylog power of two; Q is polynomial in m, and (7)–(8) give the stated near-linear-in-T necessary RHS within that proposed budget. In particular the RHS after dividing by b is $T^{1-o(1)}$ under a proposed polylog budget; this contradicts that budget. Since b and Q depend on the proposed resources, this is not an optimal exponent for arbitrary growing $d_v$. Position-only archive keys give this at every fixed M too. General content keys at fixed M have the existing Phase 8 escape with sufficiently many exact-real heads; even for a single head we do not get a fixed-M geometric wall by replacing all b keys by coarse representatives. Summed within-block contrasts can cancel: two coefficients $+1,-1+\delta$ have sum $\delta$, and independent relative reweighting by $1+\eta,1$ changes it to $\delta+\eta$; changing the opposite coefficient instead can reverse sign. The pointwise relative-contrast argument for one record does not survive grouped numerator cancellation. Our growing-axis exact key charge does not use approximate keys.

For an explicit sufficient nonvacuity regime at the matched ceilings in the header, $m\ge8192$, use $b=2^{\lceil\log_2(2^{24}m^9)\rceil}\le2^{25}m^9$. At $m\ge512$ we have $\log_2 b+2\le m$, $p,p_b\le11m$, and $B_0\le115m^8$, so $b\ge2^{16}B_0$, and $G\ge2^{16}$. Uniform real raw sums with the common fixed-point grid satisfy this with smaller r. At the stated ceilings, $h\le6m^{36}$, $P_*\le2^{80}m^{240}$, $D_*\le2^{62}m^{61}$, $2L_0+2\le2^{22}m^{60}$ and $Q\le2^{170}m^{410}$. For $M=m^2,m^3$, $d_kp/M\le24$, hence the weaker exponent in (8) is bounded by 74. Equations (7)–(8) imply conservatively $2d_v+1\ge2^{m-302}/m^{428}$, contradicting $d_v\le5m^5$ at $m\ge8192$ (since $2^m>2^{306}m^{433}$ there and the ratio increases). These are deliberately huge verification thresholds, not realistic-scale head counts. The validity of the conditional inequalities is not dependent on this numerical choice. For general rounded decode the pivotal engine does not cover the extra quantizer boundaries and nonlinear decisions; no blanket transfer is made.

## 5. Theorem B — a second, label-side path law without decode rank

Now switch to the opposite regime: **prefill raw values can depend arbitrarily on labels but NOT payloads**. The entire rounded observation path $\mathcal P$ then depends only on the labels and seed. Assume it has at most $2^B$ possible values per seed. Here B is a bound on the log of the support of the WHOLE path, not the size of a running state, or a conditional cut mark. For uniform prefilling §1.1 proves that low rank does not imply this assumption, even one active label-bit coordinate. Nevertheless it covers genuine label-dependent prefix writes when the distinct global paths are limited. We prove a full-decode-rank law, including arbitrary writers, without pretending that $\mathcal P$ is independent of labels.

Given a candidate path P, define local archive maps by placing its prescribed observation at each writer. Keys may depend on local labels and P, but are payload-independent in the parallel case. For impossible local tuple/path combinations extend these maps arbitrarily by finite words/reals. For any realized combination, use the actual writer; no need to cap scores on artificial tuples for the finite-word key law below. The one-head payload-dependent-key homogeneous variant is identical to §3 with b=1. Fix labels in the real computation: signs are strictly independent because the path uses only labels. The Phase 10 nested-reference lemma with the constants in §3 gives useful directions on a fraction $>3/4$. For each candidate path P, define $F_{q,P}(a)$ as expected clipped nuisance energy of its local coefficients under uniform full permutations WITHOUT conditioning that the actual path equals P. Use the arrangement count with b=1 and the size-biased lower tail with $c=M+1$; now union over all paths as well as arrangements. Replace (3) by
$$
 D_*'=8c[h(M+5)m+B+64],\quad U'=P_*(D_*'+2L_0+2).
$$
Thus at the actual selected path, except with probability $<1/64$ for each q, all useful normalized directions satisfy $F_{q,P}\le U'$. Choose maximum-volume bases separately for every q and every candidate path, fixed prior to input. A basis with small *unconditional* expected energy cannot be simply averaged under the selected path! We must also use the upper tail. For each fixed basis vector of each fixed path the clipped nuisance sum has mean $\le U'$; by Lemma 2 with b=1 and
$$
 V=U'+4c[B+\log_2(h+1)+2m+64],
$$
its probability of exceeding $2V$ is $\le e^{-V/(4c)}$. Union over at most $2^B h$ vectors shows that their actual clipped sums are simultaneously bounded by $2V$ with failure probability $<T^{-2}$ for each q. Upon scaling by h and summing, the expected nuisance sum for the selected actual basis is $\le2h^3 V+h/T$ (on failure the sum is bounded by hT). Including the target, set
$$
 Q'=2h^3V+2h.                                                     \tag{9}
$$
Thus the same large-target and expected-energy hypotheses of Phase 10 §5 hold with $Q'$. This explicitly handles label/path correlations in the upper estimate.

The local mark now includes the **global path P and the row's key(s)**. With seed fixed, all labels before taking the mark have the original entropy $M\log_2 T!$. For a uniform row/axis, chain rule and subadditivity give
$$
 \begin{split}
 \mathbb E_t\sum_j I(A_t^{(j)};\mathcal P,K_t)
 &\le M\log_2 T-\tfrac1T H(\mathcal A\mid \mathcal P)+d_kp\\
 &\le M\log_2 e+B/T+d_kp.
 \end{split}                                                     \tag{10}
$$
The last inequality uses $\log T!\ge T\log T-T$ in natural logarithms by integration. For counterfactual key pairs double the last term; for position-only keys omit it. Uniform q conditional on t and R initially holds, so binary KL reference-law argument applies with $\beta'=d_kp/M+B/(MT)+\log_2 e$. Conditional on path and local key, all auxiliary contrast coordinates belong to a fixed rank-$d_v$ subspace, even if the path leaks labels. Sampling as in Phase 10 at rate $1/(32 M Q')$ yields
$$
 \boxed{d_v\ge\frac{T}{192Q'}2^{-3(d_kp/M+B/(MT)+\log_2 e)/2}}.    \tag{11}
$$
For one head with payload-dependent keys replace the LHS by $2d_v+1$ and double the $d_kp/M$ term. For position-only keys omit it. This is an unrestricted receiving-rank law with arbitrary nonlinear label-dependent writes, not a correction to the payload-dependent case (conditioning on a payload-dependent path would destroy the pivotal premise).

At fixed depth and polylog heads/FFNs, $B\le T^{1-\eta}$ gives $Q'=O((B+1)\operatorname{polylog}T)$ and for growing axes excludes polylog $d_v$ asymptotically. For fixed M, position-only archive keys retain this conclusion; general content keys still require their entropy charge. Example: with the Phase 16 head and width caps from the header, $B\le T^{1/2}$, $m\ge1024$, conservative $Q'\le2^{170}m^{410}(B+1)$ follows directly from the same (larger) polynomial caps used in §4 with b=1. At $m\ge16384$, the RHS of (11), even for the one-head doubled-key variant, exceeds $2^{m/2-260}/m^{410}$, larger than $2(5m^5)+1$; $2^{m/2}>2^{264}m^{415}$ at the endpoint and increases faster. This threshold is sufficient for both growing-axis and position-key settings. More generally (9) gives direct finite checks for any specified B. We use only the stated support bound here, not a Shannon-entropy replacement.

This proof legitimately pays for global label information; no assertion of uniform permutations after revealing the path. However $B=O(r d_v p)$ at *one cut* says nothing about the count of the whole path. At uniform prefix, §1.1 already gives $B=\Omega(T)$ for a scalar label-bit raw input, rendering (11) vacuous at the full regime. Rank-one exponential paths can likewise have large support. Trying to use a separate per-block checkpoint of a label-dependent state as a single global mark would typically pay for G checkpoint messages, and the union over that selection plus the larger block forcing cannot be dropped without a new argument. This is why the independent fiber orientation theorem above was proved for free-label-independent prefill, not misrepresented as a result for the entire label-dependent class.

## 6. Exact remaining divide: finite-word sums versus exact analog semiseparable state

Theorem A's fiber coupling does not follow from bounded scores or from rounded observations alone. Consider rank-one weights $w_{t,s}=b_0^{s-1}/\sum_{i\le t} b_0^{i-1}$ with $b_0=(2T+1)/(2T)>1$. Raw values are ordinary bits. The exact running sum on any block is injective on bitstrings: subtract two sums, remove the common block power of $b_0$, and use the Rational Root Theorem (constant and leading coefficients $\pm1$) as in Phase 16. Consequently its increment alphabet has b bits, every fiber is a singleton, and Lemma 1 gives no nontrivial complementary pair. All cross-cut ranks are one, scores in [0,1]; this also has a finite-word query variant $b_0=\exp(1/(T\sqrt{d_k}))$ by the classical Hermite–Lindemann theorem, already used in Phase 14/16. Equalizing only the **rounded** checkpoint output does not equalize the latent state seen by future rows. The rank-one comparison witness of Phase 16 shows why tiny unequal latent states can matter after adding suffix observations. No unbounded raw values are needed. Polynomial-range arbitrary real raw values not on the common grid can also produce singleton block sums even for uniform weights (e.g. raw coefficient $b_0^s$ times a bit). Unbounded raw values permit even simpler superincreasing integer weights. None is an ordinary fixed-point uniform state in (1), and none by itself gives a permutation lookup escape.

The essential missing mechanisms are now precise:

1. For **uniform p-grid actual prefill** the exact increments really do have low entropy, and (7) controls arbitrary nonlinear payload copy-forward by constructing *new* independent fair orientation coins even after exposing payload-dependent checkpoints. But if the raw prefill also carries the unknown labels of every queried axis, the fibers and the alternative pairs may depend on those labels. Exposing them may change the local permutation law; the size-biased group forcing and local key entropy calculation are no longer justified. They cannot be used silently. Conversely the separate label-side path law (11) can charge a global selected path only when that path is sufficiently restricted; a scalar balanced label path already exceeds that restriction.
2. For **exact-real semiseparable coefficients**, even rank one may have no useful exact increment fibers. Rounding of the readout does not define a small finite-state Markov process. A proof must use the actual rounded comparison geometry of many causal observations, not a fictitious p-bit state or an approximate numerical rank.
3. Both lower laws permit full receiving rank; neither covers arbitrary rounded decode with general readout, though the explicit countermodels and fixed-point construction calibrations include rounded receiving observations. Fixed M exact-real multihead escape by record-local content keys continues to stand, not an all-axis-growing result.

No conclusion of unconditional general separation, no empirical prediction, and no new Study. A next targeted problem could attack *label-dependent uniform finite-word prefill* by constructing a balanced coupling of **both** labels and payloads which preserves block increment fibers and still gives sufficient randomized target-label entropy. The present argument delineates exactly which independence is needed. Alternatively, compare rounded state updates with exact accumulation followed by rounding; the two are not interchangeable.

## 7. Targeted verification

The accompanying Python stdlib script checks exact entropy/fiber combinatorics, simple explicit complementary couplings, the two-orientation block-state reset and uniform marginal frequencies, permutation-forcing fiber multiplicities and block incidence counts, without-replacement entropy correction bounds, balanced rounded prefix-path inversion and full-rank positional attention, singleton latent exponential fibers, and the analytic parameter inequalities. Finite tests support the proofs but are not replacements for the conditional-independence, entropy and anticoncentration arguments above. Only this report and its script are added.
