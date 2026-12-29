# Addressing Order, Phase 18 — coordinate-replacement entropy and joint checkpoint fibers

**Regime and verdict: PARTIAL JOINT LAW + EXACT BARRIER ISOLATED.** Let $T=2^m$, $m\ge16$, $M=m^2,m^3$ or fixed M, independent permutations on $[T]$, shared or axis-specific binary payloads, $C=T,J=1$, $L_{\mathrm{prefill}}=L_{\mathrm{dec}}=1$, $d_k=2m,A=100m,p=10m+32$, common nearest fixed-point grid $\Delta=T^{-4}$ within p bits (representable magnitudes $\le2^{p-1}\Delta\le T^{10}$), strict surplus $d_v=O(\mathrm{polylog}\,T)$ with $d_vp/(Mm)\to\infty$, $H_{\mathrm{pre}},H_{\mathrm{dec}}=O(\mathrm{polylog}\,T)$, randomized per-input $\varepsilon<1/10$. Public position-only uniform causal weights $1/t$ (r=1) or public global semiseparable factorization $w_{t,s,h}=a_{t,h}^{\top}b_s$ for $s\le t$, lattice rank $r=O(\mathrm{polylog}\,T)$ stacking all heads with finite increment bit budget (1) below. Rounded OR exact unrounded prefill. Arbitrary joint label-and-payload raw values $V_s^{(0)}(A_s,z_s,R)$ on the stated grid, arbitrary nonlinear writers, arbitrary position dependence. Decode is exact unrounded, parallel heads with payload-independent archive keys or one head with payload-dependent archive keys, affine or constant-depth signed/residual ReLU final head; position-only archived keys included, **$r_d=T$ unrestricted**. Theorem A (§2–4) gives an unconditional *parameterized* width law for every such raw map in terms of its coarsest coordinate-wise common replacement signatures (defined below). In particular it excludes polylog width if the average signature entropy per axis is $<(1-2\varepsilon-\eta)m$ for any fixed $\eta>0$, at growing M or with position-only archived keys. This permits genuinely joint nonlinear use of coarse features of ALL labels AND payloads, arbitrary position-dependent maps of those features, not the label-independent model of Phase 17. With unconstrained signatures of entropy m the bound is vacuous; no blanket unconditional width wall is claimed. For matched Phase 15-sized caps $r\le m^2,p_b\le10m+32,H_{\mathrm{pre}}\le3m^6,H_{\mathrm{dec}}\le5m^6,d_v\le5m^5,D\le5,k_\ell\le m^{30}$ and average signature entropy $\le m/4$, explicit conservative nonvacuity is $m\ge16384$ ($T_0=2^{16384}$, enormous). Theorem B (§5) is a genuinely unrestricted joint label/payload checkpoint-marginal coupling and quantitative augmentation information bound for the actual finite-word running state; it does NOT restore uniform permutations after conditioning. Theorem C (§5.1) excludes sparse joint label exceptions to a label-independent baseline, even at maximal replacement entropy, by a sparse global mark plus an independent complementary-pair table (same explicit threshold for its example). §6 gives an exact long-cycle obstruction to bounded conditional block forcing even for position-independent two-axis raw values, and the exact loss from exposing unordered block compositions. No growing-axis acyclic escape, general removal of the remaining checkpoint forcing barrier, or unconditional matched chunk-size separation is established. Old fixed-M content-key parallel exact-real escape still stands; no claim for arbitrary rounded decode.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first screen

The architecture is the typed model of Phases 15–17, not a stock equal-head-width, RoPE or normalization implementation. All heads query the stipulated common total key/value bank. Auxiliary mathematical blocks below are a hard-distribution/analysis device only: the actual acyclic chunk remains the whole T positions, and no suffix padding or extra inference operation is used.

| Attempt | Exact status |
|---|---|
| State as a streaming dictionary of all query labels and payloads | A uniform integer-grid sum has only polylog bits at each cut, but the consecutive rounded prefix path can recover every raw bit, as in Phase 17 §1.1. Neither observation proves or disproves retrieval. |
| Joint prefix hash/counters, per-bucket membership, arbitrary local compaction | A small state can aggregate joint signatures, but one public position head cannot gather an arbitrary label bucket merely because the prefix has accumulated its count. No complete growing-axis directory was obtained by these mechanisms. Theorem A attacks arbitrary nonlinear writes in a substantial coarsening regime, not just a particular hash implementation. |
| Row-permuting complete records within an unordered block | For position-independent uniform raw values the increment is preserved, but so are **all requested label/payload answers**: a pair $(A_s,z_s)$ moves together. There is no desired-bit flip to feed the pivotal argument. |
| Independently reassigning labels or reassigning payloads within a block | Generally changes the increment for joint maps. E.g. take two records with first label-bit 0 and 1, payload bits 0 and 1, and raw scalar $a z$. Exchanging only their payloads changes the increment from 1 to 0. |
| Reveal full unordered block compositions | Residual orders are uniform within each block for position-independent maps, but the target block is then known from any axis-label query. §6 quantifies the ensuing loss of query entropy. This is not the desired full-rank lemma. |
| Condition only on block sums and invoke the same transposition forcing constant | False in general, even on position-independent grid-valued raw maps: §6.2 gives a conditional fiber with two global cycle modes and size-biased forcing cost G rather than $Mb+1$. |
| Fixed M with content archive keys, many exact-real heads | Phase 8 §1.1 already escapes via record-local rational annihilation, ignoring prefill, with $H=1+\lceil m/(2M)\rceil(2^{2M}-1)^2$ for $m\ge\max(16,2M)$. At $m\ge\max(96,2^{4M})$ this is within the displayed head ceiling. Not a position-only key or rounded-decode result. |

A particularly informative escape to seek would be a one-pass running-state transducer that performs online transposition of M arbitrary permutations into a common positional dictionary at polylog state, one archived row per position and one frozen decode read. The raw input surplus allows storing whole local records, but it does not itself realize the destination routing for their many independent labels. No such construction is established here. We do not interpret these unsuccessful tests as an unrestricted lower bound.

## 2. A coordinate-wise replacement entropy invariant

Fix the public seed R. For each axis j define the equivalence relation on [T]:
$$
 u\sim_{j,R} v\quad\Longleftrightarrow\quad
 V_s^{(0)}(a_1,\ldots,u,\ldots,a_M,z,R)
 =V_s^{(0)}(a_1,\ldots,v,\ldots,a_M,z,R)
$$
for **every** position s, every tuple of the other labels, and both shared-payload signs z. For axis-specific payload tasks define the restriction with all payload channels taking the shared sign; correctness on that restriction is necessary. Let $\sigma_{j,R}$ be the quotient label (use the least element as canonical representative). This is an equivalence relation by equality of finite tables. Replacing coordinates one at a time by their canonical representatives proves that every raw map factors as
$$
 V_s^{(0)}(A_s,z_s,R)
  =F_{s,R}(\sigma_{1,R}(A_s^1),\ldots,\sigma_{M,R}(A_s^M),z_s).
$$
No factorization of the actual interactively computed values into separable additive features is assumed. The quotient is coarsest among all position-common, coordinate-wise signatures that permit this representation: if two labels have the same such signature, their replacement can never change a raw value. Position dependence is unrestricted in $F_{s,R}$; a changing position-specific signature can be refined by the common quotient above.

Define the **coordinate-replacement entropy**
$$
 \mathsf S=\frac1M\sum_{j=1}^M\mathbb E_R
                 H_2(\sigma_{j,R}(U)\mid R), \qquad U\sim\operatorname{Unif}[T].
$$
Here $H_2$ denotes Shannon entropy in bits, including conditional entropy, not Rényi entropy. Always $0\le\mathsf S\le m$. If each signature alphabet has size at most L, then $\mathsf S\le\log_2 L$; no uniformity of signature probabilities is required. For example take the first a bits of every label, and let a raw coordinate be payload times a nonlinear parity or conjunction of arbitrary selected signature bits across ALL M axes. All free labels and the payload interact, yet $\mathsf S\le a$. This is a genuine subclass of joint dependence and not Phase 17's fixed-other-axes reduction. One could also retain entire labels on a subset of axes and coarse signatures on others; the average entropy charge naturally accounts for this.

This entropy is NOT the entropy of a raw output. Joint functions with one output bit may have maximal coordinate-replacement entropy. At M≥2, the function
$$
 f(A,z)=z\ \mathbin{\mathrm{XOR}}\
  \mathbf1\{(\sum_j A^{(j)}\bmod T)<T/2\}
$$
(on labels numbered 0 to T−1 and bit payload z) has uniform bound one bit on output entropy but every coordinate quotient is the identity. Distinct cyclic translates of the half-circle interval are distinct; for any two distinct coordinate labels choose the other coordinates' sum to put one translated argument inside and the other outside. Thus $\mathsf S=m$ even for this balanced, genuinely joint one-bit raw map. This demonstrates the exact limit of the following entropy parameter: it cannot be replaced by the raw alphabet size or the rank of the state.

### 2.1 Exact conditional residual permutations

Let $\Sigma=(\sigma_{j,R}(A_t^{(j)}))_{t,j}$ be the full signature string. Expose it, along with R. For every axis j and quotient cell c, the positions with signature c are now known, and the original labels belonging to this cell are assigned to them by an independent uniform bijection. This follows by counting the product of factorials of cell sizes in the signature fiber of a uniform permutation. The conditional choices are independent across cells and axes. This is an exact conditional distribution, not uniform full permutations after conditioning.

Given this $\Sigma$, every raw prefill value is independent of residual labels; it still depends arbitrarily on the complete local signature tuple, payload and position. Partition time into b-row blocks of common power-of-two length b, $b\mid T$, $G=T/b$. For uniform raw values on the stated grid each exact block increment of $S_t=\sum_{s\le t}V_s^{(0)}$ has at most $B_0=d_v(p+\log_2 b+2)$ bits of possible values. For global lattice semiseparable weights with $r$ coordinates of $b_s$, each integer coordinate on its public common lattice unit bounded by $2^{p_b}$, use
$$
 B_0=r d_v(p+p_b+\log_2 b+2),                                   \tag{1}
$$
counting the integer products and sums. This is an exact bound, including all head statistics, not an assumption that rounded observations make a real-valued state finite.

Fix $\tau\in(0,\min(1/4,1-2\varepsilon))$ and require $b\ge32B_0/\tau^2$, $b\le T/4$, $G\ge2^{16}$. Use Phase 17 Lemma 1 conditionally on R and $\Sigma$: sample the actual increment mark of each block under its independent fair shared payloads, then draw a complementary pair within that increment fiber. Both endpoints have the correct marginal distribution, the same increment, and the average fraction of equal bits is at most
$$
 \delta_b=\sqrt{2 B_0\ln2/b}\le\tau/4.                            \tag{2}
$$
Independent fair block orientations choose the actual pair endpoint. The actual input law remains the original one for every seed and every label configuration. The augmented seed Z comprises R, $\Sigma$, increment marks and the two alternative payload strings in each block; conditional on R and $\Sigma$ the latter variables are independent of residual labels. In particular the exact residual cell bijection law survives exposing the entire augmented seed. All earlier block increments are then fixed independently of orientation; archive rows within one block depend only on its own label tuple, its orientation, and Z, even with arbitrary nonlinear causal writers and arbitrary finite gains. This is an exact enlarged block-local representation, no approximate mask freezing.

For an independent uniform query, the target row is uniform regardless of signatures: each row has one label per axis. Flipping its block orientation preserves the original marginal input law, while its desired payload changes with probability at least $1-\tau/4$. Hence the probability of a prediction flip exceeds $1-2\varepsilon-\tau/4$. This reasoning uses independent orientation coins, not fictitious independent original signs after a payload mark.

## 3. Residual-cell forcing and sampled leverage (full decode rank)

We state the precise modifications to Phase 17 §§3–4. Fix Z, q, residual label array, and the target time block $g_*$. For parallel heads with payload-independent archived keys, the first-layer unnormalized numerator statistics, one group of $k_1$ per head plus a constant, lie in h=$H_{\mathrm{dec}}k_1+1$ affine statistics of the independent block orientations. Head denominators can depend on the entire residual label bank but are fixed when orientations vary; exact maximum-volume normalization below optimizes over all directions rather than freezing them to public constants. For one head with payload-dependent keys use h=$k_1+1$ and the numerator with biases cleared plus the positive denominator. Positive homogeneity through signed, residual ReLU stages gives affine directions in the same h statistics. For each time block g define its half-contrast $v_{q,g}(A_g)$ of the summed local statistics between the two alternative orientations. It depends only on its residual block tuple and Z. No dimension restriction is imposed on the receiving stochastic matrix.

Put $l=D-1$, $k_{\rm tot}=\sum_{\nu=1}^l k_\nu$, and
$$
 J_\nu=\lceil16l k_\nu/\tau\rceil^2,\quad
 P_*=\prod_{\nu=1}^l J_\nu,\quad L_0=\lceil64(k_{\rm tot}+1)/\tau\rceil^2.
$$
An affine final output can be expressed using a width-two hidden layer. Use Phase 10's nested bin restrictions and reference patterns applied to orientation signs, all still independent after Z and residual labels are fixed. A stage's earlier reference masks never see actual signs in the retained subsequent bin; conditional independence is exact. The sum of resampling losses is at most $\sum k_\nu/\sqrt{J_\nu}\le\tau/16$. The clipped discrete small-ball bound of Phase 9 applied to the final retained independent coins bounds total bad-profile flip by $4(k_{\rm tot}+1)/\sqrt{L_0}\le\tau/16$. No conditioning on actual masks agreeing. Thus on probability at least $1-2\varepsilon-\tau/4-\tau/8$ there is a useful direction of target contrast magnitude 1 with retained clipped nuisance energy at most $L_0$. This step concerns only the *final* ReLU readout, not the arbitrary writers.

**Lemma 2 (residual-cell block forcing).** Under the conditional law given Z but BEFORE conditioning on a realized label bank or key marks, a sum X of [0,1]-valued block-local functions of residual labels and independent local flags has a bounded size-biased coupling $X^s\le X+c$, $c=Mb+1$.

Choose a block proportional to its mean term and sample its full tuple and flag from the locally size-biased distribution. To force a specified label at a position, swap it into that position within its exact signature cell. Force each axis's b positions sequentially, skipping already correct entries. Every desired label belongs to that cell. Previously forced positions cannot be disturbed because the desired labels are distinct. The untouched assignments in each cell were uniform before the swap; each resulting conditional permutation has exactly the same number of preimages (the number of still-unfixed positions in that cell). Iteration gives the correct uniform fiber on all forced positions. Other cells and axes remain independent, and only the selected block flag is changed. At most Mb other rows, hence at most Mb other blocks, can change. This proves the coupling by the elementary size-bias identity (weight by the chosen term and sum). In particular the self-contained moment argument of Phase 17 Lemma 2 gives $\Pr(X\le\mu/2)\le e^{-\mu/(8c)}$, with $\mu=\mathbb EX$. Note the bound would be false for arbitrary checkpoint-conditioned permutations, as §6.2 proves.

Use this lower tail on the local clipped sums for each fixed q and a direction, suppressing the block whose labels contain q. The independent final bin flags have mean $1/P_*$. The conditional tuple possibilities are a subset of the $T^{Mb}$ full possibilities, hence rounding the auxiliary clipped squared terms down to step $1/T$ has at most $(1+4T^{Mb+2})^h$ ternary affine arrangement cells. Their log base 2 is at most $h(Mb+5)m$. Rounding the summed expectation costs at most one, not a numerical change to the actual softmax. Let
$$
 L_c=64+\lceil\log_2(16/\tau)\rceil,\quad
 D_*=8c[h(Mb+5)m+L_c],\quad U=P_*(D_*+2L_0+2),\quad Q=h^3U+h.   \tag{3}
$$
The proof of Phase 17 §3 now applies to the CONDITIONAL residual law, with its own conditional expectation $F_q(a)$ of clipped full nuisance energy. Union bound over arrangements for each q, Z costs at most $e^{-L_c}<\tau/16$. Except on that event every useful normalized direction on a good profile has $F_q(a)\le U$. No count or union bound over possible Z is used: its residual distribution is known exactly for every Z.

Take the maximum-volume h-vector basis from all finite useful directions with $F_q\le U$ plus tiny coordinate directions, independently of the actual residual labels once Z and q fixed, as in Phase 10 §4. For the scaled auxiliary coordinates $C_{q,\nu,g}=h\,b_{q,\nu}^{\top}v_{q,g}$, target largeness (some coefficient magnitude $\ge1$) fails on at most the probability already accounted for. Expected clipped nuisance energy over h coordinates per query at most $h^3U$, plus h for its target block. Summing over MT queries and averaging uniform block yields
$$
 \mathbb E \sum_{q,\nu}\min(1,|C_{q,\nu,g}|^2)\le Mb Q.            \tag{4}
$$
Both expectations can be taken conditional on Z and then averaged. The independent permutation target law within residual cells is used in the concentration step; (4) uses only one target block per query.

Mark the b keys of the time block for payload-independent archive keys (at most $b d_kp$ bits), or its two alternative key banks for one-head payload-dependent keys (at most $2b d_kp$). Conditional on that local mark W,Z,g, the auxiliary vector across query coordinates lies in a fixed linear subspace of dimension $s_0\le b d_v$ or $2b d_v+1$, respectively, by linearity in the two contrast value banks given the keys (denominator contrast in the one-head case). No local key mark for position-only keys. This is a dimension of one block's value carrier, not its receiving rank or a global key-only decoder.

Sample h-coordinate query blocks independently with probability $\rho=\tau/(16MbQ)$, conditioned on including the true query. By (4), probability loss due to another sampled large block or total sampled small-block squared energy above one is at most $\tau/16$ (union plus Markov). Surviving target has at least half the restricted squared energy. Its block trace of the orthogonal projection onto the restricted local subspace is at least 1/2, by Cauchy–Schwarz on that projection. The list of blocks with such trace has at most $2s_0$ elements. Combining every loss, the actual hit probability is at least $1-2\varepsilon-\tau/2$, in particular greater than $\theta=1-2\varepsilon-\tau>0$. The test directions and list depend on Z and local W, not on the unknown rest of the residual bank.

### 3.1 Correct entropy charge for observing the WHOLE signature string

The reference query is uniform on the full MT label pairs, independent of Z,g,W, with the same sampling rule. We do NOT act as though the true query remains uniform after observing the signatures. Represent the true query by a uniform time block g, uniform slot s in it, uniform axis j, and the corresponding label $A_{g,s}^{(j)}$. This has the same joint distribution of labels and q as the original uniform query, including conditioned on Z. The conditional entropy of its label, given axis, block, Z and W, is at least the average slot conditional entropy (revealing the slot can only reduce entropy). Thus the KL divergence to the reference law, including the same forced-inclusion sampling kernel, is at most
$$
 m-\frac{\mathbb E_g H(A_g\mid Z,g,W)}{Mb}.
$$
By subadditivity across blocks, $\mathbb E_g H(A_g\mid Z,g)\ge H(\mathcal A\mid Z)/G$. The local key mark removes no more than its bit count. Further,
$$
 \begin{split}
 H(\mathcal A\mid Z)
 &=H(\mathcal A\mid R,\Sigma)\\
 &=M\log_2 T!-H(\Sigma\mid R)\\
 &\ge M\log_2 T!-MT\mathsf S.
 \end{split}
$$
The first equality holds because the alternative payload pairs and marks are independent of residual labels **conditional on** R and $\Sigma$. The second because $\Sigma$ is a deterministic function of labels and seed. The last follows from the sum of the marginal signature entropies across all positions and axes, without assuming independent signatures along a permutation. The integral bound $\log_2 T!\ge T\log_2 T-T\log_2 e$ gives the charge
$$
 \beta=\mathsf S+\log_2 e+\kappa d_kp/M,                         \tag{5}
$$
where $\kappa=0$ for position-only archived keys, 1 for parallel payload-independent archive keys and 2 for one-head payload-dependent archived keys. In particular this does not multiply signature entropy by the whole block size b or by the total number of blocks G. This is a conditional-law proof, not an entropy transfer applied incorrectly to a tail conditioned on all label-dependent checkpoint marks.

Under the reference law the hit probability is at most $2s_0/(\rho MT)=32s_0 bQ/(\tau T)$: sample without forced inclusion, condition on the independently uniform query being included. Binary log-sum gives $\beta\ge\theta\log_2(1/P_{\rm ref})-1$. Therefore
$$
 \boxed{s_0\ge\frac{\tau T}{32 bQ}\,2^{-(\beta+1)/\theta}.        \tag{6}
$$
If the reference upper bound exceeds 1, the displayed lower bound follows trivially from that comparison; no negative-log probability premise is required. The common coarsening law is not based on a cut-rank of the decoder, a decoding margin or a raw-prompt Shannon cut. The charge measures only the label information revealed to make exact **conditional forcing** possible.

## 4. Theorem A — a joint label/payload signature-entropy law

Substituting the subspace dimension into (6), define $\kappa$ by (5) and set $R_\kappa=b d_v$ for $\kappa=0,1$, $R_2=2b d_v+1$. The exact law is
$$
 \boxed{R_\kappa\ge\frac{\tau T}{32 bQ}
  2^{-[\mathsf S+\log_2 e+\kappa d_kp/M+1]/(1-2\varepsilon-\tau)}.} \tag{7}
$$
The extra 1 is the binary log-sum constant. All Q factors are explicitly in (3). For the position-only key case use $\kappa=0$ even for a single axis. This is the promised general **parameterized** joint finite-word width law; it may be vacuous at $\mathsf S=m$. It holds for arbitrary nonlinear writers, joint use of all signature coordinates and payloads, position dependence, and exactly or rounded uniform/lattice semiseparable prefill. The final decoder remains exact unrounded affine/deep piecewise linear as stipulated.

For the proposed polylog resources, choose b a sufficiently large power of two polynomial in m to satisfy (1)–(2) and take $\tau=1/m$ for large m. The factors $b,Q,1/\tau$ are then polylog at fixed depth. At growing M=m²,m³, $d_kp/M=O(1)$; at fixed M with position-only archive keys, the $\kappa$ term is zero. If a family satisfies the desired correctness and resource ceilings, taking logs of (7) requires
$$
 \boxed{\mathsf S\ge (1-2\varepsilon-\tau)
   [m-\log_2(32bQR_\kappa/\tau)]-\kappa d_kp/M-\log_2 e-1.}       \tag{8}
$$
In these regimes this implies $\liminf_{m\to\infty}\mathsf S/m\ge1-2\varepsilon$ for fixed $\varepsilon$. More specifically $\mathsf S\le(1-2\varepsilon-\eta)m$ for any $\eta>0$ forces the necessary RHS for width to be $T^{\Omega(\eta)}/\operatorname{polylog}T$ at the proposed budgets, a contradiction. We do not claim an optimal depth/width exponent for arbitrary $d_v$ since b and Q themselves depend on the resource schedule. This improves the simple 2/3 exponent loss by choosing the pivotal and sampling error budgets explicitly. It works even when all M labels enter the raw encoder through, e.g., an m/2-bit prefix of each label and arbitrarily nonlinear joint interactions with the payload. The signature alphabet may be exponentially large in m; the theorem is not just a constant-feature statement.

As a conservative numerical example at the stated ceilings use $\tau=1/16$, $b=2^{\lceil\log_2(2^{24}m^9)\rceil}\le2^{25}m^9$. For $m\ge512$, $\log_2 b+2\le m$, $p,p_b\le11m$, $B_0\le115m^8$, hence $b\ge32B_0/\tau^2$ and $G\ge2^{16}$. With $l\le4$, $h\le6m^{36}$, $P_*\le2^{80}m^{240}$, $D_*\le2^{62}m^{61}$, $2L_0+2\le2^{26}m^{60}$ and $Q\le2^{170}m^{410}$. We have $\theta>2/3$, $d_kp/M\le24$ in the growing axes at $m\ge16$, and $\kappa d_kp/M+\log_2 e+1<51$. At $\mathsf S\le m/4$, (7) implies conservatively
$$
 2d_v+1\ge 2^{5m/8-306}/m^{428}.
$$
For $m\ge16384$, $2^{5m/8}>2^{310}m^{433}$, giving contradiction to $d_v\le5m^5$; the ratio increases thereafter. Position-only archive keys satisfy a stronger estimate even at fixed M. These huge thresholds are sufficient mathematical nonvacuity checks. The positive phase-15 directory is chunk-recurrent; this theorem does not exclude arbitrary acyclic fully label-resolving maps ($\mathsf S=m$), so it does not complete the universal matched separation.

## 5. Theorem B — arbitrary joint state, complement coupling with quantified label leakage

Now discard every restriction on the coordinate-replacement signatures. In particular raw maps are arbitrary fully joint functions of all labels and the payload on the exact common grid. They may be position-dependent. Retain only finite block increment capacity (1). We show precisely what of the joint fiber proposal survives, with an actual entropy bound for all input-dependent augmentations used below.

Draw label permutations as originally specified. Given them and seed R, the block increments of the uniform fair shared payloads are independent across blocks, since each raw map reads its own record. Apply Phase 17's complementary fiber coupling to each block **conditional on its actual labels**. Expose the mark and two endpoint strings per block. Conditional on labels and seed each endpoint bank $X^+$ and $X^-$ is individually an independent fair T-bit bank. The paired endpoints have the same exact block increment in every block. The expectation of their Hamming distance is at least $T(1-\delta_b)$ with $\delta_b=\sqrt{2B_0\ln2/b}$. Independent fair block orientations select endpoints, thus exactly reproduce the original input marginals for every seed, and flipping the target block orientation changes the desired bit with probability at least $1-\delta_b$. Earlier block states are identical for all orientations. In particular we have genuinely solved the **joint exact checkpoint preservation AND desired-bit flip** obstacle for arbitrary raw maps at finite-word state, without assuming independent original coordinates in any fiber.

It remains to account for the information about labels leaked by the augmentation. Write $P=X^+$, $E=X^-\ \mathbin{\mathrm{XOR}}\ \overline{X^+}$, $\Lambda$ the G block increments (equivalently the checkpoint sequence). The mark $(P,E,\Lambda)$ gives the entire paired augmentation. $P$ alone is independent of the label bank given R. Also $\mathbb E |E|\le T\delta_b$; for $\delta_b\le1/2$, binary entropy subadditivity and Jensen give $H(E\mid R)\le T h_2(\delta_b)$, including averaging over seed. Each increment mark has at most $B_0$ bits per block for every seed, so
$$
 \boxed{ I(\mathcal A;P,E,\Lambda\mid R)
 \le G B_0+T h_2(\delta_b).}                                    \tag{9}
$$
This follows simply by chain rule, $I(\mathcal A;P\mid R)=0$ and $I(\mathcal A;E,\Lambda\mid P,R)\le H(E,\Lambda\mid P,R)$. For $b$ sufficiently larger than polylog $B_0$, the leakage of the augmentation is $o(T)$, not $O(TmM)$ and not a full-label genie. In particular one can take a polynomially large analysis block and obtain sublinear power leakage. The original per-input correctness guarantee applies to both alternative branches throughout; the orientation signs are independent even after revealing the mark AND labels.

**But** after revealing this augmentation, the residual label distribution need not be a product of permutation fibers. The entropy charge (9) cannot simply replace the conditional forcing law. Even jointly fair marginals of the two endpoints separately do not imply the pair is label-independent. A sharp small example: in a b-row block let only its first raw value be $x$ for payload bit x when its first label-bit is 0, otherwise zero; all other raw values zero. Draw X fair; keep its first bit unchanged in the first case and complement it in the second, and complement every other bit. The two alternatives always have the same increment, both marginals fair for every label, and differ in at least b−1 positions. Yet the single correction bit reveals the label-bit exactly. This actual finite-word, position-dependent example shows why even near-perfect complementary fibers cannot be treated as an innocent public seed.

For clarity one can convert (9) to a support reduction rather than relying on entropy alone. Retain the event $|E|\le k=\lceil c_0 T\delta_b\rceil$ for $c_0>1$, with loss at most $1/c_0$ by Markov averaged over the full draw (not uniformly conditional on each P). For every fixed R and P, when $k\le T/2$, there are at most $\sum_{i\le k}\binom Ti\le 2^{T h_2(k/T)}$ correction patterns (evaluate the binomial weights at $k/T$; at k=0 use 1). The G increment marks have at most $2^{G B_0}$ possibilities. This is an explicit typical-support reduction with the independent P held fixed. A naive union bound over this joint mark still carries the factor $c=M b+1$ in the block tail. In particular the checkpoint part of the worst-case cardinality estimate alone contributes $(Mb+1)(T/b)B_0\ge MT B_0$. The correction mask may add much more. We have bounded leakage per queried label, and solved the payload-orientation coupling, but have not supplied the label-side *conditional concentration* theorem that would eliminate this product cost. A small upper bound on mutual information is not a worst-case upper bound on tail probabilities after observing the mark, nor evidence that the true mark always has that maximal entropy.

### 5.1 Theorem C — sparse joint label exceptions, including maximal replacement entropy

There is a second way to break the global checkpoint cancellation, independent of small signature entropy. Suppose the raw encoder agrees with a public label-independent grid-valued baseline $U_s(z,R)$ except on a **label-only exception set**
$$
 E(A,R)=\{s:\exists z,\ V_s^{(0)}(A_s,z,R)\ne U_s(z,R)\}.
$$
The condition uses both possible shared signs, so E cannot vary with the chosen payload. Let $\Pr_{A,R}(|E|>L)\le\delta_0$ under the original uniform permutation law. The baseline is not required to approximate a raw value at exceptional positions; the actual differences can be arbitrary. All raw maps still position-dependent if desired. We will charge *only* the exceptional rows, not G checkpoint states.

**Independent public coupling table.** Conditional on R, for every candidate E of size at most L, independently prepare a full alternative-pair bank as follows. At the exceptional positions choose fair payloads once and hold them fixed in both alternatives. On the nonexceptional positions in every block, use the baseline $U_s$ and the Phase 17 fiber lemma for the partial block increment, sampling its mark first. This is a finite possibly enormous proof table, not an implementation or memory allowance for the model. The table is independent of the free labels. Both endpoint marginals are independent fair T-bit strings for every candidate E (the same held-fixed random bits count as fair in the marginal). Actual E depends on labels only, so selecting its pre-sampled table entry and independent fair block orientations reproduces exactly the original payload law conditional on labels and R, after averaging over the table. On the bad event $|E|>L$, use a separate uniform payload draw independent of the labels, held fixed for the argument. We never assume accuracy conditional on the good event.

At a good selected E, the expected fraction of equal endpoint payload coordinates is at most $L/T+\delta_b$, since on a block with $b_g$ nonexception positions the expected number of equal bits is at most $\sqrt{2b_gB_0\ln2}$ and the sum is bounded by $G\sqrt{2bB_0\ln2}$. A bad input contributes no desired-bit-flip credit. On good inputs define a global mark $\Gamma$ containing E and the actual raw words at these exceptional positions, padded to L entries. Their payloads are the fixed table bits, not orientation-dependent. Include a bad symbol. The log support length is at most
$$
 B_E=L(m+1+p d_v)+1.                                            \tag{10}
$$
Encode each position or sentinel using m+1 bits; order the entries publicly and pad; the extra bit distinguishes bad. Given the public table and this mark, every block baseline increment is known and each exceptional raw contribution is fixed, including its lattice multipliers. Thus all entering states can be computed exactly from **one sparse mark**, with no G-fold state cost. For every candidate mark the group contrasts are local in that block's labels and orientation. At labels incompatible with that candidate mark extend arbitrarily; at compatible labels use precisely the prescribed local state/writer maps. In the parallel case choose the extension so keys are independent of orientation (actual compatible maps have that property by assumption); the one-head homogeneous case needs no such restriction.

The augmented public table is independent of labels, and the mark selection is independent of orientations. Conditional on any actual labels, seed and table, the block orientations are independent fair; flipping a target block leaves the unconditional input distribution unchanged. Consequently useful directions as in §3 occur except for the losses in the desired-bit difference and the error/pivotal budgets: the prediction-flip probability on good inputs is at least $1-2\varepsilon-\delta_0-L/T-\delta_b$. Assume $\delta_0+L/T\le\tau/4$ and $\delta_b\le\tau/4$ as in (2). No independent-permutation claim after revealing $\Gamma$.

**Union bound over sparse marks, and upper bound as well.** Conditional on the independent public table and R, all labels have their original law. For every candidate mark consider its local tuple-coefficient map under those ORIGINAL permutations. Phase 17 block forcing $c=Mb+1$ applies to every candidate independently. Use the lower-tail arrangement argument of §3 with
$$
 D_*'=8c[h(Mb+5)m+B_E+L_c],\quad
 U'=P_*(D_*'+2L_0+2).
$$
The simultaneous lower-tail failure bound still costs at most $\tau/16$ for each q because the number of marks is at most $2^{B_E}$. A maximum-volume basis chosen for each candidate mark separately need not have small expected energy under the ACTUAL selected mark. Use also the **upper** size-biased tail from Phase 17 Lemma 2: for a term sum of mean at most $V$, the probability of exceeding $2V$ is at most $e^{-V/(4c)}$. Every fixed basis direction has unconditioned expected energy at most $U'$. With
$$
 V=U'+4c[B_E+\lceil\log_2(h+1)\rceil+2m+L_c],\qquad
 Q'=2h^3 V+2h,
$$
union over all candidate marks and h basis directions gives failure $<T^{-2}$ for each q. On failure the scaled clipped energy sum is still at most hT. Thus the average selected basis nuisance energy is at most $2h^3V+h/T$, plus h for the target. Set all auxiliary vectors to zero on the bad symbol. In place of (4) we have $M b Q'$ as the unconditional expected clipped energy for a uniform group.

Use sample rate $\tau/(16 M bQ')$ and the same local trace list. After the initial good-input loss, disagreement loss, two nested-pattern losses, lower-tail loss and sampling loss, the true list hit probability is at least $1-2\varepsilon-3\tau/4>\theta$. The local mark now includes $\Gamma$ and the block's key bank(s). Subadditivity and the global permutation entropy bound as in §3.1 give its query KL charge at most
$$
 \beta'=\frac{B_E}{MT}+\log_2 e+\kappa d_kp/M.
$$
Indeed the global mark removes at most $B_E$ bits from $M\log_2T!$, then average the group entropies over G, and charge the b local keys separately. No signature-entropy assumption. For the bad mark use an empty list and zero vector/subspace. Applying the same binary log-sum to the uniform reference query yields
$$
 \boxed{R_\kappa\ge\frac{\tau T}{32b Q'}
       2^{-[B_E/(MT)+\log_2 e+\kappa d_kp/M+1]/(1-2\varepsilon-\tau)}.} \tag{11}
$$
Here the local ranks are exactly those of (7), and still no receiving-rank cap. This is a second partial full-rank joint law, not an independent-sign argument after conditioning on a label-selected table entry.

For any fixed $\eta>0$, $L\le T^{1-\eta}$, polylog resource budget and $\delta_0+L/T\le\tau/4$, we have $B_E\le T^{1-\eta}\operatorname{polylog}T$ and $Q'=O((B_E+1)\operatorname{polylog}T)$ by choosing b polylog. Thus (11) excludes polylog widths at growing axes, or position-only archive keys and fixed axes. This applies even at maximal coordinate-replacement entropy. For a concrete position-independent example on labels 0..T−1, use raw values $(z, z\mathbf1\{\sum_j A^{(j)}=0\bmod T\})$ for bit z, pad to surplus, baseline $(z,0)$. For M≥2, every coordinate quotient is the identity (fix other labels' sum to distinguish any two distinct labels), hence $\mathsf S=m$ and (7) is vacuous. Nevertheless a uniform permutation of each axis makes the local sum uniform mod T, so $\mathbb E|E|=1$ without assuming independence across rows. Take $L=256$: $\delta_0\le1/257$ by Markov. At $m\ge16$, $\delta_0+L/T<1/64=\tau/4$ for $\tau=1/16$. At the header caps use the same b as in §4, with $B_E\le2^{15}m^6$ for $m\ge512$; then $Q'\le2^{175}m^{410}$, $B_E/(MT)\le1$ and the RHS after division by b implies $2d_v+1\ge2^{m-313}/m^{428}$ for the growing-axis or position-key case. Contradiction at $m\ge16384$. This separates a sparse genuine joint-dependence class even though label signatures by themselves are useless. It does not treat a balanced high-signature map with dense exceptions (e.g., the half-circle modular predicate in §2).


## 6. Countermodels to the remaining label-conditioning shortcuts

### 6.1 Exposing unordered compositions or only one active interval

For position-independent raw values under uniform prefill, an unordered block composition of complete records determines its exact increment. Exposing all unordered compositions avoids the checkpoint size-bias issue, but it also specifies the b label sets for that block on every axis. Given the compositions and block identity g, a uniform query drawn from its labels has entropy exactly $\log_2(Mb)$: every one of its b labels per axis occurs exactly once. Against the uniform MT-query reference the divergence is therefore $\log_2(T/b)$, not a small local-key charge. Coupling order permutations within those blocks cannot hide that the true query belongs to the known block. Even worse, reordering complete records preserves its desired payload exactly, as observed in §1. This is not a valid substitute for the orientation flip. If one changes the association of payloads with labels, the exact increment need not survive.

The same label-entropy loss occurs if one fixes all labels outside a single predetermined interval of length b and samples queries inside: the known missing-label sets on each axis identify the possible query universe of size Mb. With only a single active time block the earlier/archive side bank is fixed, but the interval is itself an arbitrary acyclic prefill problem of length b with arbitrary fixed side banks; a small **entering** state does not make its internal prefix computations record-local. Its exit-state conditional mark also can depend on the entire labels/payloads. An entropy-only argument over a single active interval cannot disqualify arbitrary full-rank reads of its b archived slots (total raw record entropy fits the b value slots). We do not assert such conditioning can never be useful in a more detailed proof; it does not supply the missing forcing or pivotal estimate by itself.

### 6.2 Exact long-cycle obstruction to conditioned bounded-block forcing

Here is a genuine position-independent, finite-word, rank-one example showing why a theorem of the form "fix the actual block increments; the remaining permutations still have a size-biased block forcing coupling of cost $Mb+1$" is false.

Use two free axes, labels in $\mathbb Z/T\mathbb Z$; extra axes can be ignored by this witness. Take raw first coordinate
$$
 f(a,c)=\mathbf1\{c=a\text{ or }c=a+1\bmod T\}.
$$
Optionally include $f(a,c)z$ in a second raw coordinate, making the raw bank label-AND-payload-dependent while keeping the same first-coordinate argument. All raw coordinates are ordinary 0/1 grid words; all prefill queries are uniform, all cross-cut ranks one. Condition on the first-coordinate block increment of every b-row block being b (the maximal value). One may also condition the payload second-coordinate increments to prescribed counts; these are independent of the label event. This label event has positive probability under independent uniform permutations. In the conditioned fiber each first-axis label a must be mapped to a different second-axis label c in $\{a,a+1\}$. These define precisely two global matchings: all identity or all shift. If any a uses the shift, a+1 cannot use identity (its second-axis target is taken), so a+1 must shift, and propagation around the cycle forces every a. Otherwise every label uses identity. The first-axis permutation can be arbitrary, each of the two choices has exactly T! original pairs. Therefore conditional on these marks the two modes are equally likely. For M≥2 with ignored independent extra axes nothing changes this conditional mode probability.

Let the block-local term $f_g$ be the indicator that its first record is of shift type and let $X=\sum_{g=1}^G f_g$. On this fiber $X=0$ or G with probability one-half each. Consequently $\mu=G/2$ and its exact size-biased law is the point mass at G. In ANY coupling with that marginal, $X^s-X=G$ on the identity mode. Any transformation from the identity bank to a bank with a prescribed shift tuple must modify at least one label of EVERY row, hence every block. Whenever $G>Mb+1$ the bounded coupling of Phase 17 is impossible on this conditional fiber. Also $\Pr(X\le\mu/2)=1/2$, contradicting the proposed conditional multiplicative bound $\exp[-\mu/(8(Mb+1))]$ for sufficiently large $G/(Mb+1)$. Choose, for instance, b polynomial in m and M=m² or m³, so this ratio diverges.

The event has probability $2/T!$ for the two axes, explicitly rare; thus it does NOT refute an averaged quantitative forcing statement for the typical original hard distribution, nor furnish a lookup lower bound or escape on its own. It does decisively refute a uniform theorem over all conditioned checkpoint fibers, even with actual position-independent raw maps. The loss from conditioning is not repaired merely by block exchangeability.

### 6.3 Position dependence and general lattice rank

The coordinate-signature proof covers position-dependent raw maps of common signatures, so position independence is not necessary for that theorem. Conversely the long-cycle witness is position-independent, so that symmetry is not sufficient for conditional block forcing. The general coupling/entropy bound (9) requires only finite increment capacity, and applies to the stipulated lattice semiseparable state as well. Plain uniform prefill is its r=1 special case. Nonlattice exponential weights can have singleton exact increment fibers (Phase 17 §6); rounded state observations do not fix the latent state after suffix increments. Those are outside (1), not silent counterexamples to a lattice theorem.

## 7. Adjudication

We obtained a quantitative required label-resolution entropy of the *raw prefill representation*: in the realistic growing-axis polylog resource family, an exact common coordinate replacement coarsening must retain asymptotically at least $(1-2\varepsilon)m$ bits per axis on average to support all-query lookup. The same necessity applies at fixed M with position-only archive keys. This removes the old zero-label-independence assumption for joint maps with substantial label information and arbitrary nonlinear writes. It avoids the $c B_{\rm ckpt}$ cancellation by exact residual cell conditioning and **one** entropy charge for all revealed signatures, never by a union over checkpoints.

The sparse-exception theorem also handles maximal-signature maps when label dependence is concentrated on a sublinear number of exceptional rows under random permutations; it avoids the checkpoint multiplication by explicitly charging the exceptional words and a selected sparse mark. For fully joint arbitrary raw maps with maximal signature entropy and dense exceptions, the new unconditional near-complement coupling preserves all state increments and leaves independent orientation coins, while leaking at most (9) bits about labels. The sole remaining missing mechanism for this route is **residual-label concentration under that augmentation** (or a different proof not needing it). Neither marginal preservation nor a small average leakage supplies it, and the conditioned long-cycle example establishes an exact obstruction to uniform bounded forcing. A next effort can try to prove a typical-fiber concentration statement for a random joint map/actual checkpoint law or develop a direct label-resolution argument not based on coordinate-wise signatures. The present result is partial, not a declaration that the acyclic model cannot solve the full requested task. No experimental prediction or new study.

## 8. Targeted verification

Run python3 working/addressing_order/check_phase18.py. The standard-library certificates test exact coordinate-replacement equivalences and entropy/count bounds, residual-cell conditional multiplicities and size-biased distribution, joint block endpoint couplings and marginals, the one-bit leakage witness, complete enumeration of small cycle fibers and full-block forcing distance, preservation/nonpreservation under row swaps, the sparse exceptional mark and selected coupling table, and all conservative parameter constants. The finite checks supplement, not replace, the proofs. Only these two files are new.
