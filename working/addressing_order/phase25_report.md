# Addressing Order, Phase 25 — strict ultracliffs, rank-preserving fine lattices, and nonadditive rounded capacity

**Regime and verdict: PARTIAL + EXACT OBSTRUCTION, with an unconditional ultracliff-necessity law for arbitrary real-to-rounded R-Arb/R-ReLU, unconditional full-word closure for common-denominator fixed-point weights and a genuine irrational-softmax subclass, and a matched both-stage-rounded separation in the explicitly disclosed ultracliff-free subclass.** Take $T=2^m,m\ge16$, $1\le M\le m^3$ (including fixed M), independent permutation axes, shared or axis-specific payloads, $d_k=2m,A=100m,p=10m+32,\Delta=T^{-4}$, $H=H_{\rm dec},H_{\rm pre},d_v=O(\operatorname{polylog}T)$, strict surplus $d_vp/(Mm)\to\infty$, randomized per-input $\varepsilon<1/10$, unrestricted $r_d=T$. Base $L_{\rm prefill}=0,L_{\rm dec}=1$ and Phase 20's acyclic $C=T,J=1,L_{\rm prefill}=L_{\rm dec}=1$ colored sparse/rounded-copy + exact lattice-state-probe interface, arbitrary joint finite-word raw maps and arbitrary nonlinear writers, payload-independent archive key banks. The Phase 24 marked model allows arbitrary real normalized contrasts in history-fixed local spaces and bounded real observations, with deterministic nearest-grid rounding and any fixed tie convention. R-Arb is arbitrary Boolean decoding of all p-bit words, including carries; R-ReLU is included. **No alignment, cut-budget, margin, or rationality assumption in Theorem A:** at the specified resource ceilings any successful model must exploit strict nonzero half-grid offsets at distance at most $\Delta\,2^{-2^{\lfloor m/8\rfloor}}$ on more than 1/20 of the eligible query-orientation experiment, even with exact ties simulated correctly. The proof uses an auxiliary finer lattice preserving the local real carrier dimension, not a change to hardware precision. Explicit sufficient thresholds: $m_0=2048$ for position keys (including fixed M) and own-record keys ($M\ge m^2$); $m_0=16384$ for general content keys ($F\le4m,M=m^3$). Theorems B/C close common-denominator rational normalized weights (including fixed-point weights with exact product/accumulation prior to final rounding), and actual irrational normalized exponential softmax with grid-valued archive words and at most $\max(3,\lfloor m/(128\lceil\log_2m\rceil)\rfloor)$ distinct rational scores per query/head of common denominator $D\le m$. Both use the same thresholds; no assumed margin. Section 4 verifies the precise Phase 15 A/A' comparison in the additional ultracliff-free subclass; without that condition no unrestricted both-stage-rounded separation is claimed. Finite-word real exponential softmax CAN produce offsets even smaller than the new scale, and unrestricted termwise-rounded products/accumulators need not have fixed linear carriers. Full arbitrary real-to-rounded capacity, fully omniscient abstract allocation, distinct payload-dependent denominators and general dense nonuniform causal prefill remain open. Every $T_0=2^{m_0}$ is conservative and enormous, not a practical context-length claim.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first screens

Work in grid units unless multiplying by $\Delta$ explicitly. Write $R$ for deterministic nearest-integer rounding. Literally more than polynomially many distinct scalar half-grid boundaries is impossible at the prescribed p-bit range, which has at most $2^{p+1}+2=O(T^{10})$ boundaries. But $T^2$ alternating cells already defeat the previous subpolynomial coordinate-cut budget.

### 1.1 Rounded entropy increments can be negative

Let U be uniform on $\{3/8,5/8\}$, B an independent fair bit, and $y=-1/4$. Then $R(U)$ is a fair bit, $R(U+y)=0$, and $V=R(U+By)$ has distribution $(3/4,1/4)$. Consequently
$$
 H(V\mid B)=1/2,\quad H(V)-H(R(U))=h_2(1/4)-1<0,
 \qquad I(B;V)=h_2(1/4)-1/2>0.                             \tag{1}
$$
Indeed $h_2(1/4)=2-(3/4)\log_2 3$ and $2^4<3^3<2^6$. No tie occurs. This is a Bernoulli partial sum with a fixed intercept. Phase 24's exact integer translation-invariant entropy increment cannot be applied directly to rounded observations.

### 1.2 Simultaneous physical many-cell / fractional cliff / nonfactorization witness

Put $b=2^{\lceil\log_2(2m+2)\rceil}$, $n=T/b$. In each b-row block put equal-score pairs with position-only archived keys $j=0,\ldots,m$ (integer in one coordinate), padding with score-zero pairs. A query coefficient $\Delta$ gives score $j\alpha$, $\alpha=\Delta/\sqrt{2m}$. Scores are less than one. Denote the common denominator by $Z=nZ_b$, with all blocks having the same multiset of scores. In every pair set baseline values 0 and $\Delta$; their exact normalized baseline is $\Delta/2$. In a designated target block, add in one row of each j-pair the value
$$
 z\Delta(-1)^{m-j}{m\choose j},\qquad z\in\{-1,1\}.
$$
Copy z from the block's earliest row using Phase 16's certified rounded position-copy prefill (raw position keys, payload-independent archived scalar keys). The remaining writer is a public signed affine map. This is a designated source/query stress test, on a label bank placing that label at the source, not a solver for all permutation queries.

Give $2m$ other blocks independent bits $x_0,\ldots,x_{2m-1}$. Add to every row of block k the grid value $n\Delta 2^{k+1}x_k$; equal score multisets give exactly $2^{k+1}\Delta x_k$ in the output. One more block with fair bit a contributes $\Delta a/4$ by storing $n\Delta a/4$ on every row (n divisible by four). All these values fit the original p-bit grid and ordinary range: the largest added value is at most $T^3\Delta$, the binomial coefficients are at most T, and the score cap holds. The exact normalized grid-unit observation is
$$
 U=S+1/2+a/4+z\kappa,\quad S=2\sum_{k=0}^{2m-1}2^kx_k,\quad
 \kappa=\frac{(e^\alpha-1)^m}{Z}\in(0,T^{-4m}].              \tag{2}
$$
Here $e^\alpha-1\le2\Delta,Z\ge T$. In fact $e^\alpha-1\ge\alpha$ and $Z\le2T$ give $\kappa\ge\Delta^m/[(2m)^m2T]$. With $u=(z+1)/2$, the exact rounded cube is $R(U)=S+\operatorname{OR}(u,a)$. At fixed S, the parity character of the rounded increment has mean $-1/2$ (the four table entries are $0,1,1,1$), whereas the product of the averages of the individual singleton increments relative to the base $u=a=0$ is zero. The mixed finite difference is -1. The rounded characteristic function therefore does NOT factor.

The target-conditioned rounded laws have TV $1/2$; over the $T^2$ equally probable even S values the optimal decision alternates on each adjacent pair (success $3/4$). A scalar B-cut decoder can split at most B such pairs, and its success is at most $1/2+B/(4T^2)$, because an unsplit pair is at chance and a correctly split pair gains $1/4$. This is a many-cell *useful* carry effect, not merely an unused large coordinate.

For all real frequencies $|\xi|\le T^C$ for any fixed C, the difference of the two unrounded characteristic means is at most $4\pi T^{C-4m}$, by $|e^{ia}-e^{ib}|\le|a-b|$ and the translation $2\kappa$. Thus all polynomial-band alias searches and all polynomial-grid rounded coefficient approximations miss the target signal at this scale: rounding $2\kappa$ to a grid of step $T^{-C}$ gives zero for large m. No numerical tolerance is required to obtain the rounded OR. The much finer proof-side lattice below *can* resolve the original binomial scale.

### 1.3 Small exact permutations

For T=4 take fixed rank-one column spaces of $W_{qg}=2^{2-\operatorname{Hamming}(q,g)}$ (zero-based two-bit indices), with observation $R(1/4+\sum_g W_{qg}a_g x_g)$, ties up. Exhaust all 24 inverse permutations and column scales $a_g\in[0,2]$ respectively on integer, half-step and quarter-step grids. For each scale vector evaluate all 16 fair bit strings, and for each permutation maximize the minimum shift-TV across its four queries. Counts of permutations with best minimum TV $1/2,3/4,1$: integer grid (20,1,3), half-step (0,6,18), quarter-step (0,6,18). In inverse assignment (0,1,3,2), the best integer minimum is $1/2$, while (2,2,1/2,1/2) achieves TV=1 on all four queries. This shows a genuine finite fractional carry advantage, but the scale choices are omniscient, T is tiny, and no record-local or asymptotic escape follows.

## 2. Theorem A — deterministic rank-preserving fine-lattice surrogate

### 2.1 Preserve the actual local carrier exactly

Condition on the public data and the compressed query-independent mark of Phase 24. The marked reconstructibility model says that conditional on $(J,X_{<g})$, the possible stacked arrays $D_g=(d_{qg})_q$ are in a fixed real space of dimension $s\le s_0$, with entries bounded by $B=2^{p+1}$ since each is the difference of two bounded observations. The actual baseline c can depend on the entire augmented input but is fixed over orientations.

Choose a basis matrix for that space and a square coordinate minor of maximum absolute determinant among its full-rank minors. The chosen coordinate vector $Y_g\in\mathbb R^s$ represents $D_g=A_gY_g$. Every entry of $A_g$ has magnitude at most one: Cramer's rule gives the ratio of a determinant obtained by replacing one pivot row to the chosen maximum determinant. The rank-zero case is the zero map. This selection depends on the same marked history, not on the freshly drawn $X_g$. Thus no basis conditioning assumption is needed, even for irrational bases.

For an accuracy exponent $\lambda\ge1$ put
$$
 \eta=2^{-\lambda},\qquad
 u=\lambda+\left\lceil\log_2[16Ts_0(B+2)]\right\rceil,\qquad
 Q_0=2^u,\qquad p'=p+2u+4.                                \tag{3}
$$
Use a public uniform bound for $s_0$ if necessary. Round A and Y separately to the nearest multiples of $1/Q_0$ to form $\widetilde A_g,\widetilde Y_g$. The rounding used here is purely a proof operation. Set $\widetilde D_g=\widetilde A_g\widetilde Y_g$. Since $|Y_g|\le B,|\widetilde A_g|\le1$, the coordinate error per group is at most $s_0(B+1)/(2Q_0)$. For every orientation and query,
$$
 \left\|\sum_g x_g(D_g-\widetilde D_g)\right\|_\infty
 \le \eta/32.                                              \tag{4}
$$
Moreover $D'_g=Q_0^2\widetilde D_g$ is integer, entries bounded by $2^{p'+1}$, in the span of the fixed columns of the rational $\widetilde A_g$ (dimension $\le s_0$). It is reconstructible from $(J,X_{\le g})$ and public data. No mark bits are added to record the basis or approximations. This is distinct from independently rounding every coordinate of a stacked array, which can destroy its rank. The auxiliary receiver uses p', not p; p' is charged explicitly in (6). No original word length is enlarged.

### 2.2 Exact ties are reconstructible even under cell-dependent tie rules

The auxiliary receiver observes the additive integer sum $Z'_q=\sum_g x_g d'_{qg}$. Conditional on the augmented input, form $\widetilde U_q=c_q+Z'_q/Q_0^2$; granting c to this test receiver is permissible since Bayes optimal TV compares the two orientation laws conditional on that augmented input. For each coordinate, if $\widetilde U$ is within $\eta/8$ of a half-integer, return the specified tie rule at that half-integer; otherwise return its ordinary nearest grid word. Denote the simulated output by $\widehat W$. There is at most one candidate half-integer. By (4), every actual exact tie is simulated correctly, including ties-to-even or a fixed cell-dependent convention. Every actual strict distance greater than $\eta$ is also simulated correctly. Hence simulation can fail ONLY on
$$
 {\cal C}_\lambda(q,x)=\left\{\exists r:\ 0<
 \operatorname{dist}\left(c_{qr}+\sum_gx_gd_{qg,r},\mathbb Z+1/2\right)
 \le2^{-\lambda}\right\}.                                  \tag{5}
$$
Exact ties are excluded, no matter their mass. Define $\Gamma_\lambda=\Pr({\cal C}_\lambda)$ over the eligible query-orientation experiment; for the actual arbitrary Boolean f, let $\Gamma^{\rm pred}_\lambda=\Pr(f_q(W_q)\ne f_q(\widehat W_q))\le\Gamma_\lambda$. For every fixed augmented cube, by contraction of TV under deterministic processing and the two conditional simulation-error probabilities,
$$
 \mathrm{TV}(W_+,W_-)\le \mathrm{TV}(Z'_+,Z'_-)+2\Pr_x({\cal C}_\lambda).
$$
The prediction-mismatch version below is sharper: unrelated ultracliff coordinates need not carry target information. This is an exact statistical comparison with an analytic receiver, not dithering the architecture, changing its grid, dropping numerical rank, or assuming any margin.

### 2.3 Fine precision in the Phase 24 wall

Recall the previously proved Phase 24 Theorem A (including its actual finiteness constants). For reconstructible integer arrays in local dimension $s_0$, word bound $2^{p'+1}$, $n\le T$ groups each with Mb true slots, and mark entropy at most $n w_*$, define
$$
 l'=p'+m+3,\quad P'=2^{p'+m+4},\quad
 K'=8[d(p'+m+4)+\lceil\log_2(MT)\rceil+16],\quad
 \beta=w_* /(Mb)+1,\quad C_\beta=2^{9+\lceil8(\beta+1)\rceil}.
$$
Mean fraction $>.42$ of true queries with target shift-TV $\ge1/4$ forces
$$
 2^{30}C_\beta(K'+1)d s_0(l')^2\ge n.                       \tag{6}
$$
For no leakage one may use 4096 instead of $C_\beta$. To recall why this is the appropriate integer theorem: embedding in $(\mathbb Z/P')^d$ is injective on the union of the shifted supports; the flat-passband shifted kernel extracts target sine at least $2^{-10}$ with nuisance squared-sine energy at most $d(p'+m+4)+8$. The marked rational martingale transfers observed to predictable energy with failure $<1/32$, union only over public query-frequency pairs. Its proof is the product of $(1-f_g/2)/(1-\mathbb E[f_g\mid J,X_{<g}]/2)$, with $\ln(1-x/2)\ge-x$ and $-\ln(1-x/2)\ge x/2$. Synthetic independent posterior draws and retention yield at most $64(K'+1)dl'/\theta$ high groups per query via exact integer entropy increments; local carrier projection and independent posterior copies bound the low-event probability by $128\theta s_0l'/2^{-20}$. Per-slot KL chain rule with $\theta=C_\beta(K'+1)dl'/n$ bounds the actual early-high rate by 1/8; dropping the last eighth and the martingale failure yields (6). These are Phase 24's proved lemmas, not new assumptions on the posterior. We apply them only to the actual additive **integer** surrogate of (3), not the nonadditive W for which (1) refutes entropy telescoping.

In the eligible experiment the target endpoint disagreement exceeds .99 and per-branch error is at most $(8/5)\varepsilon$ (improved in the base). Thus the original decoder gives mean $\mathbf1_{\rm disagree}\mathrm{TV}(W_+,W_-)>.67$. Running the simulated decoder gives
$$
 \mathbb E[\mathbf1_{\rm disagree}\mathrm{TV}(Z'_+,Z'_-)]
 >.67-2\Gamma^{\rm pred}_\lambda .
$$
If $\Gamma^{\rm pred}_\lambda\le1/20$, this exceeds .57, and since TV is at most 1 the mean good-query fraction with disagreement and TV at least $1/4$ exceeds $(.57-.25)/.75>.42$. Therefore the unconditional dichotomy is
$$
 \boxed{\ 2^{30}C_\beta(K'+1)d s_0(l')^2\ge n_{\min}
 \quad\text{OR}\quad
 \Gamma_\lambda\ge\Gamma^{\rm pred}_\lambda>1/20.\ }         \tag{7}
$$
The actual per-input architectural accuracy supplies these constants. For abstract good-query fractions at different constants use the querywise TV comparison and Phase 24's rescaled-constant statement. No regularity assumption on the real arrays is made in (7). An irrelevant coordinate cannot by itself produce the prediction mismatch required by the second branch.

### 2.4 Explicit thresholds; full base and colored hybrid lift

Use the Phase 24 mark exactly. In base n=T,b=1, reveal the payload-independent key bank as required, with $w_*\le d_kp$ (zero for position keys). In the hybrid interface make contiguous b-record analysis blocks with $b\ge2^{16}B_0$ for lattice states, $B_0=rd_v(p+p_b+\log_2b+2)$, pure copy b=1. Conflict-color by sparse-source and state-endpoint incidences, giving disjoint influence clusters of size $R_*\le8bF$, $q_0=8bF(F-1)+1$, $n\ge n_{\min}=T/(8bq_0)$. Eligibility mass at least 5/8. Complementary within-fiber coupling preserves each active block increment and gives disagreement fraction $>.99$. Choose seed weighted by eligible mass and class proportional to size. The mark consists of the n active block increments and affected archive keys, at most $n(B_0+w_{\rm key})$ bits, with $w_{\rm key}=0,bd_kp,R_*d_kp$ for position/own-record/general keys. All states outside active interiors, including future completed endpoints relative to a given group, reconstruct from the increment mark and outside records. Any writer in its disjoint cluster depends only on its local endpoints and J. Entire frozen bank and actual positive denominators become fixed given J. Thus the real normalized group contrasts lie in marked local spaces of dimension $s_0=R_*d_v$, with $d=Hd_v$. No uniformity after checkpoint conditioning is assumed. No reduction of arbitrary dense full-rank prefill to this interface is used.

Set $\lambda=2^{\lfloor m/8\rfloor}$, $F,H\le8m^7,d_v\le5m^5,r\le m^2,p_b\le p$. For $m\ge2048$ the explicit prior estimates give
$$
 b\le2^{25}m^9,\quad R_*\le2^{31}m^{16},\quad q_0\le2^{35}m^{23},\quad
 n_{\min}\ge T/(2^{63}m^{32}),\quad s_0\le2^{35}m^{21},\ d\le2^6m^{12}.
$$
For lattice states choose b a power of two between $2^{24}m^9$ and $2^{25}m^9$: $p\le12m,\log_2b\le4m$ imply $B_0\le145m^8$ and $b\ge2^{16}B_0$. It divides T. In (3) use public dimension upper bound $2^{35}m^{21}$. Then $\lceil\log_2[16Ts_0(B+2)]\rceil\le15m\le\lambda$, $u\le2\lambda,p'\le8\lambda,l'\le16\lambda,K'+1\le2^9d\lambda$. The ratio in (7) is bounded by
$$
 \frac{2^{157}C_\beta m^{77}\lambda^3}{2^m}
 \le \frac{2^{157}C_\beta m^{77}}{2^{5m/8}}.                 \tag{8}
$$
Position keys: $\beta\le2,C_\beta\le2^{33}$. Own-record keys at $M\ge m^2$: $d_kp/M\le24$, $\beta\le26,C_\beta\le2^{225}$. Ratios <1 at m=2048 since $190+77\cdot11<1280$ and $382+77\cdot11<1280$. General content at $F\le4m,M=m^3$: $R_*d_kp/(Mb)\le768$, $\beta\le770,C_\beta\le2^{6177}$, ratio <1 at m=16384 since $6334+77\cdot14<10240$. They improve thereafter by monotonicity of $5m/8-77\log_2m$. Also $n_{\min}\ge128$. All estimates uniform over public classes. If the full unconditioned uniform-input/query strict-cliff probability is at most $1/32$, eligibility inflation by at most 8/5 gives $\Gamma_\lambda\le1/20$. Exact ties and arbitrary variable-length carry patterns are allowed. Corollary: in that disclosed subclass unrestricted rounded decoding fails; more generally (7) forces successful models to extract information from truly extreme **strict** offsets, not simply exact ties. The old binomial cliff (2) is far larger than the new scale. For fixed M with content-key marks the mark ratio need not be bounded; fixed M position keys are covered.

### 2.5 Unconditional geometric common-span law, even for ultracliffs

There is a separate exact geometric result. For one fixed oriented cube suppose the stacked real increments all lie in a common real linear span of dimension r (may depend on the augmented input; orientation coins remain independent). This is an explicit common-carrier hypothesis, not a rank restriction on individual attention matrices in Theorem A. The joint rounded observations of the $Q_c=Mnb$ true slots arise from a point in this r-space plus the fixed baseline. At most $L_c=Q_cd(2^{p+1}+2)$ affine half-grid hyperplanes cut it; constant coordinates can be omitted. Joint rounded words are fixed on each ternary sign face, including equality faces.

Let $F(L,r)$ count nonempty ternary sign patterns of L affine hyperplanes. Adding a hyperplane splits only faces it cuts, each adding at most two patterns; cut faces inject into old arrangement faces restricted to the new hyperplane (their old signs determine them). Thus $F(L,r)\le F(L-1,r)+2F(L-1,r-1)$, with $F(0,r)=F(L,0)=1$. Induction gives
$$
 F(L,r)\le\sum_{j=0}^r2^j\binom Lj\le(2L+1)^r.
$$
The joint observation entropy is at most $r\log_2(2L_c+1)$. When fraction $\gamma$ of true queries have target shift-TV at least $1/4$, at least $\gamma n$ distinct groups have witnesses. Each selected orientation has MI at least $(1/4)^2/(2\ln2)>1/32$ with its word (Bayes error and binary entropy curvature). Independence and conditional entropy subadditivity bound the sum of these MI by the joint observation entropy. Hence
$$
 r\log_2(2L_c+1)\ge\gamma n/32.                             \tag{8a}
$$
This is unconditional for arbitrary real common carriers, including all exact ties and useful strict ultracliffs, no precision assumption. For the architectural experiment average with mean $\gamma>.42$. Distinct low-dimensional local spaces can have common span of dimension order n, so this is not an unrestricted full-rank wall.

## 3. Exact normalized-weight subclasses and the physical ultracliff obstruction

### 3.1 Theorem B: fixed-point/rational normalized weights, exact products and accumulations

Suppose each head/query's weight vector has a common positive integer denominator $Q_{qh}$, fixed by J, so every weight is an integer divided by $Q_{qh}$. Stored values are actual grid words, and weighted products and accumulation are computed exactly until the final deterministic rounding. Then rowwise multiply the unrounded group contrasts (in grid units) by $Q_{qh}$. Each becomes an integer sum of integer value differences times integer weight numerators. The same fixed linear group space is scaled diagonally by the known factors; its dimension does not increase. The exact final rounded word is a deterministic function of this integer sum, the baseline and $Q_{qh}$; exact ties pose no problem. If $\log_2 Q_{qh}\le\lambda$ uniformly, the artificial bound is $2^{p+\lambda+2}$, so (6) applies with at most the p' budget of (3). No common lcm across all q or all heads is needed, and no bound on the number of rounded cells or carries. This proves the unrestricted full-word law for that subclass at the thresholds of (8) without a margin assumption. More generally it suffices that a known per-query/head multiplier makes all contrasts integral with this bit bound and preserves the same row-scaled local carriers.

In particular: (i) directly rounding attention weights to a common binary fixed-point grid $2^{-f}$, with $f=O(p)$, gives denominator $2^f$, even if the weights no longer sum to exactly one; (ii) computing nonnegative quantized exponentials $a_t/2^f$ and *exactly* renormalizing them gives weights $a_t/\sum_t a_t$, denominator bit length at most $m+\max_t\lceil\log_2(a_t+1)\rceil+1=O(p+m)$ when that integer word is bounded; (iii) a final normalization rounded to fixed point again has the common dyadic denominator. These all fall far inside $\lambda$. Arbitrary rational weights given by individually unrelated small denominators need not have a small common lcm over T terms; our condition is on the actual common denominator, not individual word lengths. Binary floating-point weights of bounded mantissa and with an exponent range of polynomial dynamic range have a common dyadic denominator with $O(p+m)$ bits, likewise grid/dyadic archive values with that common precision. Ordinary finite values with arbitrary unbounded exponent range do not automatically have this bit bound.

**Scope of physical arithmetic.** This closes the usual mathematical fixed-point-weight / exact multiply-accumulate / final-round model. It is not a proof about every implementation described as finite-precision softmax. If individual weighted products are rounded, or an accumulator rounds after each addition (possibly depending on order or partial sums), their final functions need not be linear maps of a shared value carrier at all. For example termwise rounding of $w V$ can select different value-dependent grid transitions at different q; simply granting finite precision does not prove preservation of $s_0$. Such arithmetic needs a separately proved group-additive bounded-carrier representation or another analysis. Nor are exact real $e^s/\sum e^s$ weights rational just because s and the archived words are finite. Section 3.2 treats an actual irrational subclass; Section 3.4 shows why finite words alone do not imply our ultracliff-free condition.

### 3.2 A self-contained quantitative exponential linear-form estimate

Let $k\le\max(3,\lfloor m/(128\lceil\log_2m\rceil)\rfloor)$ distinct rational scores $s_j$ lie in $[-100m,100m]$ with common denominator $D\le m$. Let integer coefficients satisfy $|C_j|\le2^{p+m+3}$, not all zero. Discard zero coefficients, shift by a nonzero coefficient's exponent $s_0$, and rename it $a_0=0,C_0\ne0$; then $a_j=r_j/D$, $r_j$ distinct nonzero integers for $j\ge1$, $|a_j|\le200m$. (k=1 is immediate.) Define
$$
 G=|C_0|D\prod_{j=1}^{k-1}|r_j|,\qquad U=512m^2,\qquad
 R_m=\lceil\log_2m\rceil.
$$
For $m\ge2048$, $\log_2 G\le20m$: $p+m+3\le14m$, $\log_2 D\le R_m$, $|r_j|\le200m^2$, and $(k-1)(9+2R_m)\le m$ for the stated alphabet. We need an integer $\ell$ coprime to G with
$$
 16 U^k\le\ell<2^{13}m^2\,16U^k.                             \tag{9}
$$
Elementary existence, without a prime-distribution theorem: if every prime up to $L=16(h+1)^2$ divided $G\le2^h$ with $h=20m$, then $\operatorname{lcm}(1,\ldots,L)\le G^{\log_2 L}$. The central binomial coefficient of L divides this lcm: its valuation at each prime is a sum of at most $\lfloor\log_p L\rfloor$ terms of 0 or 1, by the factorial floor formula (count multiples of each prime power). It is at least $2^L/(L+1)$. But $L>h\log_2 L+\log_2(L+1)$, using $\log_2L\le4+2h$. Contradiction. Some prime $p_0\le L<2^{13}m^2$ does not divide G. Let $\ell$ be the smallest power of $p_0$ at least $16U^k$. The proof does NOT need $\ell$ itself prime.

Define the polynomial
$$
 f(x)=\frac{(Dx)^{\ell-1}\prod_{j=1}^{k-1}(Dx-r_j)^\ell}{(\ell-1)!},
 \quad N=k\ell-1,\qquad F(x)=\sum_{v=0}^{N}f^{(v)}(x).
$$
At $a_j$ the numerator has integer Taylor coefficients in $x-a_j$ because $Da_j=r_j$ is integer. All derivatives of order $v\ge\ell$ divided by $(\ell-1)!$ are multiples of $\ell$, since $v!/(\ell-1)!$ contains that factor. Lower derivatives vanish at every nonzero root. At zero the derivative of order $\ell-1$ is $D^{\ell-1}\prod_{j\ne0}(-r_j)^\ell$. Hence all $F(a_j)$ are integers and
$$
 A_0=\sum_j C_jF(a_j)\equiv
 C_0D^{\ell-1}\prod_{j\ne0}(-r_j)^\ell\not\equiv0\pmod\ell.   \tag{10}
$$
This uses coprimality, not an unjustified congruence for a composite modulus. Integration of $F'=F-f$ gives the exact identity
$$
 F(0)\sum_j C_je^{a_j}-A_0
   =\sum_j C_je^{a_j}\int_0^{a_j}e^{-x} f(x)\,dx.             \tag{11}
$$
It holds also on negative integration intervals. On them $|Dx|,|Dx-r_j|\le400m^2<U$. Using $(\ell-1)!\ge((\ell-1)/e)^{\ell-1}$ (integrate $\ln x$) and $e<3$, (9) gives $|f(x)|\le U^{k-1}4^{-(\ell-1)}$. The absolute right hand side of (11) is at most
$$
 k\,2^{14m}\,200m\,e^{400m}\,U^{k-1}4^{-(\ell-1)}<1/2.       \tag{12}
$$
Indeed the prefactor's base-two logarithm is less than $1000m$: use $e<4,R_m\le m/128,(k-1)\log_2U\le m$; $\ell\ge8192m^2$. Thus $|F(0)\sum C_j e^{a_j}|>1/2$ by (10), and in particular $F(0)\ne0$.

There is no hidden numerical estimate of $F(0)$. The numerator polynomial has coefficient L1 norm $\le U^N$ by multiplying linear factors with multiplicities. Hence $|F(0)|\le(N+1)(NU)^N$. For
$$
 E_m=17+3R_m+k(9+2R_m)
$$
we have $N\le2^{E_m}$ from (9), using $k\le m$. Therefore
$$
 \left|\sum_j C_j e^{a_j}\right|>
 2^{-[E_m+2+2^{E_m}(E_m+9+2R_m)]}.                         \tag{13}
$$
The same argument proves qualitative nonvanishing for ANY finite distinct rational exponents and integer coefficients not all zero: with fixed D, r_j and coefficients choose a prime not dividing G by the lcm argument and let its powers $\ell$ grow; the factorial bound eventually beats every fixed exponential base to power $\ell$. This is an elementary Hermite integral proof, not an unproved transcendence-measure citation. We will use the qualitative part for a much larger alphabet, WITHOUT claiming the same quantitative gap there.

### 3.3 Theorem C: actual irrational softmax, arbitrary real-to-rounded decoder

For a coordinate with stored grid words $v_t\Delta$ ($v_t$ integer, $|v_t|\le2^p$), its normalized grid-unit output is $Y=\sum_t v_te^{s_t}/\sum_t e^{s_t}$. For a nearby half-integer $a+1/2$, clearing the positive denominator gives
$$
 2\sum_t e^{s_t}(Y-a-1/2)=\sum_{j=0}^{k-1}C_je^{s_j},
 \qquad C_j=\sum_{t:s_t=s_j}(2v_t-2a-1).                     \tag{14}
$$
Nearest boundaries have $|a|\le2^p+1$, so $|C_j|\le2^{p+m+3}$. If all coefficients vanish the tie is EXACT. Otherwise (13) after shifting the exponents applies. Divide by $2\sum_t e^{s_t-s_0}<2^{401m+1}$. The strict boundary distance is greater than $2^{-G_m}$ with
$$
 G_m=E_m+3+401m+2^{E_m}(E_m+9+2R_m).                        \tag{15}
$$
For $m\ge2048$, $R_m\le m/128$ (check dyadic intervals). If k is at most 3 then $E_m\le44+9R_m\le m/10$; otherwise $k\le m/(128R_m)$ and $9+2R_m\le3R_m$ give $E_m\le17+6m/128\le m/10$. Thus $E_m+9+2R_m\le m$, $G_m<2^{E_m+3}m$, and $\log_2 G_m<E_m+3+R_m<m/8-2$. In particular $G_m<\lambda=2^{\lfloor m/8\rfloor}$. Every strict boundary distance exceeds the ultrafine scale and exact ties are simulated correctly. Therefore $\Gamma_\lambda=0$ identically and (7) proves full arbitrary nonadditive R-Arb / R-ReLU closure on this actual exponential-softmax subclass at the thresholds of (8). We did not assume a margin: it was derived for all stored-word combinations under the declared score condition.

In particular two score levels 0 and 1 give irrational normalized weights, three levels are allowed, and a growing $m/\log m$-scale alphabet is allowed. The rational difference-score alphabet and common denominator can vary with the query/head and key bank; common score shifts cancel from normalized weights. Such scores are compatible with $d_k=2m$ and finite grid keys, for example on the subsequence $m=2v^2$ where $\sqrt{2m}=2v$, integer-coordinate keys and queries scaled by $2v$. This does not imply that every real dot-product score has a small rational denominator or that its number of distinct levels is small.

### 3.4 Finite-word real exponential softmax DOES permit super-ultrafine cliffs

Again take $m=2v^2\ge18$ and set $N=2^{\lfloor m/4\rfloor}$. By qualitative nonvanishing from (10)–(12), all $2^N$ subset sums of $e^{j\Delta}$ for $0\le j<N$ are distinct. They lie in $[0,2N]$ since $j\Delta<1/2,e^{1/2}<2$. Two consecutive sums differ by
$$
 0<P(e^\Delta)=\sum_{j=0}^{N-1}c_j e^{j\Delta}\le
 \frac{2N}{2^N-1},\qquad c_j\in\{-1,0,1\}.                 \tag{16}
$$
No efficient search for this pair is asserted. Its coefficients are fixed public ternary words, not stored superprecise values. In b=2N-row blocks use one equal-score pair for each j as in (2). Score $j\Delta$ is exactly realized by integer key j and grid query coefficient $\sqrt{2m}\Delta$ on this subsequence. Scores are less than one. Replace the binomial signs in the target block by the ternary vector from (16). Every affected row still copies the same target bit from the earliest row. Other blocks can implement the same many-cell S and gate since $n=T/(2N)\gg2m+2$. The exact positive target displacement in physical units is at most $\Delta 2^{2-N}<\Delta\,2^{-\lambda}$, nonzero by (16), while the rounded OR/carry witness is unchanged. All keys, grid values (indeed the correction coefficients are just -1,0,1), and scores respect the original word budget. Thus ordinary finite-word real softmax does NOT give a universal nonzero gap at our scale; polynomial-grid and even many vastly finer coefficient approximations fail on this witness. This is a designated-query construction, and its source is a high-outdegree copy hub, NOT a positive fraction of eligible target groups after conflict coloring.

A strictly record-local variant demonstrates that mere ultracliff mass need not convey useful information. Put j-score pairs in a fixed bank, baseline 0 and $\Delta$, and replace the first member by $c_j\Delta$ according to (16). Pad with other equal-score pairs. The unrounded coordinate is exactly a half-grid baseline plus a fixed positive ultracliff displacement on every orientation, with no payload copy. Thus pointwise minimum-separation assumptions are not automatic even without hubs. An irrelevant coordinate need not assist decoding, which is why (7) also requires prediction mismatch in the necessary branch. By contrast a fixed-point normalized common denominator of $O(p+m)$ bits and grid values yields a strict boundary difference of at least $\Delta/(2Q_{qh})$ if nonzero; it cannot create such offsets and is already covered by Theorem B.

## 4. Matched compatibility against Phase 15 A & A' — exactly which separation is proved

Use the physical sparse/rounded-copy interface, same resources and original deterministic rounding at both stages, and the **explicit common additional condition**: for every legal input/query, each unrounded decode coordinate is either exactly a half-grid tie or has strict distance larger than $\Delta\,2^{-2^{\lfloor m/8\rfloor}}$. Alternatively use uniform-input/query strict-cliff mass at most 1/32. This is one sufficient ultracliff-free subclass of (7) with arbitrary full-word Boolean decoding; it imposes neither integer alignment nor bounded-cut decoding. Theorem A itself requires no such condition. Theorems B/C supply separate arithmetic sufficient classes.

The Phase 15 positive copy heads have target score gap $>11m$ and bit words. Their unrounded coordinate differs from its intended copied bit by less than $T e^{-11m}<\Delta/4$ at $m\ge16$ (use $e>2$, $4T^5<2^{11m}$). Any half-blended grid values are also on the grid and bounded by one. Thus the strict boundary distances are at least $\Delta/4$, so the positive constructions lie in the same ultracliff-free subclass, including on directory overflow seeds. Unused heads can be prescribed position copies as well. The argument is not a claim that their unrounded outputs are integer-aligned. Nor do we infer their O(m)-scale hypercube scores with normalization by $\sqrt{2m}$ belong to the small rational alphabet of Theorem C.

| Resource or condition | Acyclic lower (Theorem A in disclosed ultracliff-free subclass) | Phase 15 A/A' recurrent positive |
|---|---|---|
| Both stages | nearest $\Delta=T^{-4}$ at p bits, actual real sums | same, prescribed rounded bit copies |
| Keys/score cap | shared bank $d_k=2m,A=100m,p=10m+32$ | same |
| Heads/width | Phase 20 ceilings $F,H\le8m^7,d_v\le5m^5$ | A $C+2m$ prefill, $2C+2m$ decode; A' $\le3m$ prefill, $O(mC)$ decode for polylog C, $O(m)$ both on indexed balanced prefix, same value ceiling |
| Writer/readout | arbitrary nonlinear, arbitrary Boolean decoder, unrestricted rank | explicit six-layer compaction, bounded-depth readout (a subclass) |
| Ultracliff mass | pointwise zero in subclass, or $\le1/32$ mean | zero by copy gap |
| Full context | $C=T,J=1$, fails by (7)–(8) | A $C=\Theta(m^6)$ and A' polylog C, full context error $\le1/64$ |
| Balanced C | same acyclic law on promised prefix | A' $C=2^{\lfloor m/2\rfloor}$, indexed prefix $[0,T-mC-2b_{\rm page})$, error $\le1/64$ only there; average full-context error adds omitted fraction |
| Key dependence | position even fixed M; own-record at $M\ge m^2$; general content at $F\le4m,M=m^3$ | position/own-record positive are subclasses of general content at the matching resource ceilings (A' $O(m)$ prefill) |
| Common threshold | $m=2048$ or $16384$ by resource regime | positive from m=96; compare at larger threshold |

The prefix eligibility loss is included in the Phase 20 mass bound used in (7); the omitted fraction is below 1/8 at these thresholds. There is no full-context per-input guarantee for the omitted balanced tail. This is a genuine broader **restricted both-stage-rounded matched separation**, removing both bounded-cut and integer-alignment requirements in the declared common subclass. For the full real exponential and arbitrary rounding class without this output condition, (16) precludes inferring the condition merely from the legal word budget. For fixed-point weights or rational common-denominator variants the lower wall is unconditional in that weight model by Theorem B; one cannot claim the exact Phase 15 real exponential positive is automatically the same arithmetic variant without a separate proof of its copying guarantees. The ultracliff-free comparison above already uses the real exponential positive exactly as written.

One can also verify a concrete matched quantized-weight variant without changing key geometry: round each nonnegative normalized weight to nearest $2^{-f}$ with $f=8m$ (well within p as an extra fixed-point representation), for all prescribed copy heads, perform exact products and sums then the same final $\Delta$ rounding. This adds at most $T2^{-f-1}$ to any observation of values in $[0,1]$ and hence changes the point-copy error to at most $T e^{-11m}+T2^{-8m-1}<\Delta/2$ for $m\ge16$. All bit reads still recover exactly. Prefill and decode can use this same arithmetic on both recurrent positives and acyclic competitors with the same functional prefill interface. The denominator of every final head is now $2^f$, so Theorem B gives unconditional full-word lower capacity in this matched arithmetic subclass, with no ultracliff hypothesis. This is not a theorem for arbitrary finite-precision normalization or separately rounded multiply-accumulate operations.

## 5. Exact remaining frontier

The new result is a deterministic necessity law for the full real reconstructible marked model, not a theorem assuming away the difficult cases. Any successful model must lose considerable target prediction information under a rank-preserving integer auxiliary receiver of precision $O(2^{m/8})$ even when exact ties are reconstructed. In physical units that lost information must be sensitive to strict half-grid offsets on the doubly-exponentially-in-m scale in (5). On actual bounded-common-denominator fixed-point/rational weights and on the stated irrational small rational-score alphabet, we have proved complete arbitrary-carry closure, with explicit thresholds. For general exponential weights a legal finite-word bank can create much smaller strict offsets; no universal gap follows from words alone. The designated-query stress tests and finite rank-one screens do not show a successful low-width all-query lookup in the original architecture. The exact unresolved problem is to control *useful* strict ultracliffs simultaneously across random permutation queries rather than to assume numerical separation, ignore ties, or use only polynomial-band Fourier tests. The unrestricted multi-denominator, general dense causal prefill and omniscient allocation frontiers also remain open. No paper or previous research file is modified.
