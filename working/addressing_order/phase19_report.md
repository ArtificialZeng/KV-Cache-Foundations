# Addressing Order, Phase 19 — tensor-allocation leverage and checkpoint-free joint-prefill closure

**Regime and verdict: FULL JOINT CLOSURE in the specified uniform / finite-lattice-state prefill model (not arbitrary full-rank prefill matrices).** Let $T=2^m$, $m\ge16$, $M=m^2,m^3$ or fixed M, independent permutations on $[T]$, shared or axis-specific binary payloads, $C=T,J=1$, $L_{\mathrm{prefill}}=L_{\mathrm{dec}}=1$, total shared key dimension $d_k=2m$, score cap $A=100m$, $p=10m+32$, common fixed-point grid $\Delta=T^{-4}$ inside p bits, $H_{\mathrm{pre}},H_{\mathrm{dec}}=O(\mathrm{polylog}\,T)$, $d_v=O(\mathrm{polylog}\,T)$ with strict surplus $d_vp/(Mm)\to\infty$, randomized per-input $\varepsilon<1/10$. Prefill weights are public uniform causal ($r=1$) or globally factorable lattice semiseparable ($r$ stacked state coordinates; exact finite block-increment alphabet as in Phase 18); observations can be exact or nearest-grid rounded. Raw value maps are **arbitrary joint label/payload-dependent, position-dependent finite words**, no replacement-entropy or exception restriction. Arbitrary nonlinear writers. **No decode-rank cap: $r_d=T$ unrestricted.** Theorem A solves the abstract fixed distinct-subspace scale-free dominance problem, even with arbitrary query-specific directions and locally marked subspaces. Theorem B applies it without checkpoint conditioning, label forcing, or any checkpoint union, to exact-unrounded parallel payload-independent archive keys (each p-bit, $d_kp/M=O(1)$), or single-head payload-dependent archive keys, affine and constant-depth signed ReLU/residual final heads. With position-only archive keys fixed M including M=1 is also excluded. At matched Phase 15-sized ceilings $r\le m^2,p_b\le10m+32,H_{\mathrm{pre}}\le3m^6,H_{\mathrm{dec}}\le5m^6,d_v\le5m^5,D\le5,k_\ell\le m^{30}$ the explicit sufficient nonvacuity threshold is $m\ge8192$ ($T_0=2^{8192}$, enormous and not a practical-scale claim). Abstract bound (5) and architecture bound (10) give exact resource-dependent applicability. The one-head/parallel hypotheses above are essential to the present proof: parallel payload-dependent denominators, arbitrary rounded final decode, nonlattice analog states without finite increments, and completely arbitrary dense full-cross-cut-rank **prefill** remain open. The result eliminates unrestricted dense maximal-signature joint raw maps in the stated uniform finite-word regime, but Phase 15's recurrent positive construction uses nonuniform position-copy heads, so this is a resource-matched architectural wall, NOT a proof against all acyclic prefill weights nor a uniform-weight-on-both-sides chunk-only separation.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first: what the proposed dominance invariant actually requires

### 1.1 Checkpoint transfer ratio, corrected quantifiers

If an event E has probability $\le e^{-K}$ under a reference law P, and a second law Q is at KL divergence I (nats), binary log-sum gives
$$
 I\ge Q(E)K-\ln 2,\qquad Q(E)\le (I+\ln 2)/K.
$$
This elementary rare-event transfer cannot certify small failure probability using only the worst-case Phase 18 joint augmentation charge (converted from bits to nats). For G clipped terms their mean $\mu\le G$, and the earlier forcing exponent $\mu/(8c)\le G/(8c)$, whereas the general available charge $G B_0+T h_2(\delta_b)$ can dominate even G. This is a barrier to that argument, not a theorem that actual information always equals $G B_0$ or exceeds G. E.g. label-independent raw maps have zero label leakage despite large state alphabets. There may be favorable conditional laws or smaller true divergence. Phase 18's long-cycle conditioned fiber already refutes a universal bounded conditional forcing lemma. We do not use a checkpoint-transfer theorem at all below.

Also, a uniform per-input randomized correctness guarantee does NOT imply that every fixed realization of $(A,R,P,E,\Lambda)$ has a prescribed fraction of good queries. It gives an averaged pivotal probability. Our proof derives an event of positive probability of sufficiently many good queries, and contradicts a bound on that event under the **unconditional label permutations**. This distinction is necessary.

### 1.2 Attempted scale freedoms and structured cases

Tested configurations point to the need for a row-scale-invariant allocation argument rather than an absolute contrast threshold.

* **One-dimensional spikes / intervals.** Fixed support-specific columns can perfectly match the particular allocation compatible with their supports, at arbitrarily small or large column scales. For identity spikes and b=1 only the fixed identity matching works at every row. Thus there cannot be a deterministic prohibition for EVERY label allocation. The question is capacity over random allocations.
* **Common subspace.** If enough good rows are chosen one per good group, deleting pairs with ratio $>1$ leaves a large principal submatrix of the row-normalized coefficient matrix with diagonal 1 and squared Frobenius norm at most $(1+L_0)$ times its size. For a common subspace the rank is at most its dimension. The inequality $|\operatorname{tr} B|\le\sqrt{\operatorname{rank} B}\|B\|_F$ follows by inserting the orthogonal projection onto its image in the trace and Cauchy–Schwarz. This gives the expected common-space rank obstruction.
* **Diagonal sorting / triangular elimination.** This by itself proves at most a statement on one half of the interference matrix. Even the common one-dimensional column $w(q_i)=2^{-i}$, $v_j=w$ for every j, has descending target diagonals, and for $i>j$, $|v_j(q_i)/v_j(q_j)|=2^{j-i}$ with squared tail sum $<1/3$. But all **row-relative** ratios are exactly 1, so the actual clipped noise is $G-1$. Sorting alone loses the unsuppressed half of the constraints. Adaptive rescaling is not a certificate.
* **Many distinct spaces with arbitrary coefficient magnitudes.** Polynomial/Vandermonde, exponential, dyadic/prefix, localized, generic random subspaces, and spaces with extremely ill-conditioned bases all fall under the same theorem below. Finite examples were checked using exact rational subspaces including generic integer bases and marked spikes. Approximation of real subspaces or Gaussian probability is neither necessary nor used.
* **Multihead denominator and ReLU directions.** A parallel affine head has a distinct $Z_h(q)$ in each term; interpreting their sum as a scalar row rescaling is generally false. The variable direction per query must be charged as a tensor factor. This is the essential extension of the scalar problem; it does not assume denominator concentration or a common reference activation pattern across queries.

No structured countermodel at growing T and the proposed polylog resource ceilings survives the following capacity count. A position-aligned subspace can solve an exceptionally small subset of permutations, which is consistent with the probabilistic law.

## 2. Theorem A: scale-free tensor-allocation dominance

### 2.1 Model of the abstract problem

Let $b\mid T$, $G=T/b$ equal time blocks. There are $MT$ queries $q=(j,u)$, one label u per axis j. On a random independent permutation bank, each time block has precisely b labels per axis, thus Mb target queries. Fix a set S of n time blocks, independent of the label bank. For each $g\in S$ let $\mathcal W_g$ be a finite set of at most $2^w$ marks. For every mark W let
$$
 U_g(W)\subset\mathbb R^{[M]\times[T]\times[h]}
$$
be a fixed linear subspace of dimension at most $s_0$, with no relation required among the subspaces of different groups. The family is fixed before the random permutations and can depend on independent public seed and on S. The adversary observes ALL labels, all auxiliary data, and is more powerful than an actual encoder: it chooses any mark $W_g$, any $u_g\in U_g(W_g)$, and any $a_q\in\mathbb R^h$ separately for every query. Set $v_g(q)=a_q^\top u_g(q)$.

A query with target $g_*(q)\in S$ is good if
$$
 v_{g_*}(q)\ne0,\qquad
 \sum_{g\in S\setminus\{g_*\}}\min(1,|v_g(q)/v_{g_*}(q)|^2)\le L.  \tag{1}
$$
In particular the scalar unmarked case h=1,w=0 includes precisely the user's scale-free distinct fixed subspace problem. Allowing h arbitrary will handle all actual positive denominators and activation directions later, without increasing local value-contrast dimension.

We will bound the probability of existence of choices making a fraction $\gamma$ of the $nMb$ target queries good. Use $\alpha=\gamma/2$ with $0<\gamma\le1$, and assume for simplicity $k=\lfloor\alpha n/(2MbL+1)\rfloor\ge1$ and $a=\lceil\alpha Mb\rceil$. Real L≥0 is allowed. Integer upper bounds can be substituted throughout.

### 2.2 Pruning to many blocks and many selected slots

If at least $\gamma nMb$ queries are good, at least $\alpha n$ time blocks contain at least $\alpha Mb$ good queries: otherwise the average fraction is less than $\alpha+ (1-\alpha)\alpha<2\alpha=\gamma$. Inside these rich blocks draw a directed edge $g\to g'$ if ANY good query targeting g has $|v_{g'}(q)|>|v_g(q)|$. Each good row can give at most L such groups by (1); outdegree at most MbL. Ignoring direction gives average degree at most $2MbL$. An independent set of size at least the number of rich blocks divided by $2MbL+1$ exists: take a uniform random order of vertices, retain those earlier than every neighbor; the expectation is $\sum1/(\deg+1)$, bounded below by Cauchy–Schwarz. Choose k such independent blocks I. At each choose exactly a of its good **input slots** (axis j and position s in that block). We can specify masks of slots before looking at labels in a counting union bound: there are at most $2^{Mb k}$ possible masks over I.

Every chosen target query has nonzero own contrast, and every interference from another retained group has magnitude at most its own. Therefore on these rows the clipping disappears and
$$
 \sum_{g\in I}|v_g(q)|^2\le(1+L)|v_{g_*(q)}(q)|^2.               \tag{2}
$$
No sorting of diagonal magnitudes, no control of a common row normalization, and no norm assumption on columns has been used.

### 2.3 Tensor-allocation lemma (the new invariant)

Fix I and the selected masks, and let $n_{g,j}\le b$ count chosen slots on axis j in group g, $N_j=\sum_{g\in I}n_{g,j}$, $N=ka=\sum_j N_j$. **Condition only on the unordered SET $Q_j$ of labels in those fixed selected slots, on each axis.** This condition involves no archive keys or checkpoints. Independent permutation symmetry gives uniform assignment of each Q_j to the selected slots on that axis. Hence their allocation to *groups* is uniform over a set $\mathcal F$ of size
$$
 |\mathcal F|=\prod_{j=1}^M\frac{N_j!}{\prod_{g\in I} n_{g,j}!}.   \tag{3}
$$
The factors count allocations to group capacities; order within a group is irrelevant and each allocation has the same multiplicity. Empty axes contribute one. All selected queries $Q=\bigcup_j\{j\}\times Q_j$ are distinct. The joint allocations on axes are independent for this conditional law, because conditions are separate by axis.

Fix a tuple of marks for the groups in I. For any choices $u_g$, $a_q$, form the real vector indexed by ALL possible allocations of these labels:
$$
 Y_\phi=\prod_{q\in Q} a_q^{\top}u_{\phi(q)}(q),
 \qquad \phi\in\mathcal F.
$$
This is the key scale-free device. Every coordinate is the evaluation of a multilinear functional on
$$
 \left(\bigotimes_{g\in I}u_g^{\otimes a}\right)\otimes
 \left(\bigotimes_{q\in Q}a_q\right).
$$
For each allocation order the a queries assigned to a given group by a fixed public order, and pair them with that group's tensor copies. The resulting linear functional on the tensor space is well defined; repeating $u_g$ gives the same product regardless of the order. Thus all possible Y lie in a **single fixed linear image** $\mathcal L$ of $\bigotimes_g U_g^{\otimes a}\otimes\bigotimes_q\mathbb R^h$, of dimension at most $(s_0 h)^N$. In fact one may replace each repeated-copy carrier by its symmetric tensor power (dimension at most $\binom{s_0+a-1}{a}$ by monomial expansion); the simpler bound suffices. Arbitrary query-dependent directions do not create more than the h factor per query. The space $\mathcal L$ is fixed by the selected label sets, the masks and the fixed subspaces; its definition does NOT refer to the true allocation.

If an allocation $\phi_*$ realizes (2), its coordinate is nonzero, and
$$
 \begin{split}
 \|Y\|_2^2
 &=\sum_{\phi\in\mathcal F}\prod_{q\in Q}|a_q^\top u_{\phi(q)}(q)|^2\\
 &\le\prod_{q\in Q}\sum_{g\in I}|a_q^\top u_g(q)|^2\\
 &\le(1+L)^N |Y_{\phi_*}|^2.
 \end{split}                                                    \tag{4}
$$
The first inequality includes all unconstrained assignments; the extra terms are nonnegative. Exact products can be extremely small or large but (4) is homogeneous and exact, requiring no numerical precision margin. Let $\Pi_{\mathcal L}$ be the Euclidean orthogonal projection. Cauchy–Schwarz gives $|Y_\phi|\le\|\Pi_{\mathcal L}e_\phi\|\,\|Y\|$. Each certifiable $\phi_*$ therefore has diagonal leverage at least $(1+L)^{-N}$ in the SAME subspace, although it may use entirely different vectors and directions. Since $\sum_\phi\|\Pi_{\mathcal L}e_\phi\|^2=\dim\mathcal L$, the number of certifiable allocations is at most
$$
 [s_0h(1+L)]^N.
$$
This counts allocations, not masks or inequalities of a particular model. It works for all distinct fixed real subspaces, every possible scaling and all (potentially unbounded) real coefficients. No randomness of the subspaces is needed. The conditional law (3) remains uniform; we have not conditioned on success or on the chosen marks.

For the denominator, $N_j!\ge(N_j/e)^{N_j}$ by the integral of $\ln x$, and $\prod_g n_{g,j}!\le b^{N_j}$. Convexity of $x\ln x$ (including 0) gives
$$
 |\mathcal F|\ge [N/(e M b)]^{N}\ge[\alpha k/e]^N.
$$
Union over the at most $2^{wk}$ mark tuples, then the masks and the choices of I. Integrate the conditional bound over unordered label sets. We obtain the unconditional **Theorem A**:
$$
 \boxed{
 \Pr_{\mathcal A}(\exists\ \gamma\text{-fraction good on }S)
 \le \min\!\left(1,\binom{n}{k}2^{k(Mb+w)}
      \left[\frac{e(1+L)s_0h}{\alpha k}\right]^{ka}\right).}       \tag{5}
$$
No dependence on a checkpoint alphabet, any entropy of prefill, or uniformity of labels inside conditioning on a label-dependent mark. Only actual random permutation allocations to FIXED input slots were counted. The marks themselves can be adversarially selected depending on every label and every payload.

For b=1,M=1,h=1,w=0 and fixed positive good fraction and fixed L, (5) forces $s_0=\Omega(G)$ for any fixed positive success probability, even with distinct fixed subspaces. For b>1 and growing M, polylog b,M,L,h and $s_0=b\operatorname{polylog}T$, using $k=\Theta(n/(MbL+1))$ and $\binom nk\le(en/k)^k$ gives a vanishing bound when $n=T/\operatorname{polylog}T$. The mark charge enters per selected query as $w/a\le w/(\alpha Mb)$; in particular $w=\kappa b d_kp$ yields $O(d_kp/M)$, not $b d_kp/M$. The simultaneous allocation of ALL a selected slots is important here: choosing one query per group would lose this division by b. For any fixed M, w=0 suffices; if w is large the formula can be vacuous, consistently with Phase 8 fixed-axis escapes.

This tensor-allocation proof is the new substitute for both the unsupported triangular elimination argument and the earlier need for permutation energy concentration. It is purely linear-algebraic/probabilistic, no external complexity result or numerical-rank bound used.

## 3. Exact block orientations for joint finite-word prefill

We now use Phase 18 Theorem B only for its marginal-preserving exact-increment coupling, not its entropy estimate. Divide the actual acyclic time interval into G analysis blocks of common power-of-two size b. Raw words are arbitrary functions of position, all labels and shared payload bit. Every label array may be dense maximal-signature with dense joint exceptions. For uniform prefill the exact state is the integer-grid sum of raw words. For lattice semiseparable prefill $S_t=\sum_{s\le t}b_s\otimes V_s^{(0)}$ gives all weights for each head by contraction with its public $a_{t,h}$. If each of the r coordinates of $b_s$ belongs to a common public lattice and its integer magnitude is bounded by $2^{p_b}$, each block increment has at most
$$
 B_0=r d_v(p+p_b+\log_2 b+2)
$$
bits of possible values (uniform: $d_v(p+\log_2 b+2)$ suffices). This is a bound on exact sums, not a simulated quantized running state. Other exact low-bit future sketches could be used with the same proof; arbitrary real low rank does not imply such a bound.

After drawing R and the original uniform permutations, condition temporarily on their actual labelling for the payload coupling. Draw each block's increment according to independent fair raw payload bits and sample a pair of complementary payload strings in its exact fiber using Phase 17 Lemma 1 (applied conditional on these labels). Both marginal strings are uniform conditional on the mark; after averaging over marks each endpoint bank is the original independent-fair payload bank conditional on labels and seed. The coupling follows from sequential maximal coupling of a uniform fiber to a fair cube: binary entropy curvature and Cauchy–Schwarz give mean Hamming distance at most $\sqrt{b D_F\ln2/2}$ to the cube, where $D_F$ is the fiber entropy deficit in bits; couple the two fiber draws to antipodal cube samples. Their disagreement is at least $b-\sqrt{2b B_0\ln2}$ in expectation. Block choices independently conditional on the fixed label array and seed. Choose independent fair orientations $\omega_g$ to select endpoints. The actual input law is unchanged, and **all** entering checkpoint states for every block are independent of the orientations. Nothing is asserted about how the now-fixed labels correlate with the pair of alternatives or the checkpoint marks.

For $b\ge2^{16}B_0$ the expected fraction of payload coordinates that agree between the alternatives is $<1/100$. Pick independent uniform q. A target is uniformly a record, since each axis is a permutation, and flipping its target block's orientation preserves the actual marginal law even though the block depends on q and the labels (conditional on those, the signs are uniform). It changes the desired bit with probability $>0.99$. By the per-input randomized correctness guarantee the actual predictions differ with probability
$$
 >0.99-2\varepsilon>0.79.                                        \tag{6}
$$
This also holds for the axis-specific task restricted to shared bits. Henceforth all labels, marks and alternative strings may be fixed for the pivotal/activation argument; the only random variables there are the independent fair orientation coins. In the subsequent allocation probability proof we will NOT condition on the label-dependent data. Instead we allow arbitrary adversarial choices of local value vectors and keys from them, as Theorem A explicitly permits. This is where the earlier $G B_0$ vs G obstruction disappears.

### 3.1 Actual contrast subspaces; handling all denominators and biases

The late query and decoder head parameters are functions of q and R alone, before the frozen read. Let the final ReLU/residual head have D affine layers including the output, hidden widths $k_1,\ldots,k_l$, $l=D-1$. An affine head can be realized with one width-two hidden layer, $f=[f]_+-[-f]_+$, including either fixed tie convention. This changes no predictions.

**Parallel heads, payload-independent archive keys.** At fixed labels the h-head denominator weights can vary with q and labels, but not with orientations. Write the first hidden preactivations as the linear combination of H separate unnormalized numerator vectors of length $k_1$, with each head's reciprocal denominator, plus biases. Include a constant statistic 1 and take $h=H_{\mathrm{dec}} k_1+1$. For each block g let $u_g(q)$ be its contribution to the half-difference of those numerator statistics between its two alternative value banks (last coordinate 0). Because all earlier exact prefill states agree, each archive row in g depends on its own orientation and no others. Given its b key words $W_g$, the contrast vector across every q and all h coordinates is a fixed linear image of its b value contrasts, dimension at most $s_0=b d_v$. The image is determined by R, g, position, public query/first-head coefficients and $W_g$, NEVER by the labels, alternative payload strings or checkpoints in any other way. Each value difference may be an arbitrary function of the entire joint prefix; the subspace bound is still true. The key mark budget is $w=b d_kp$ (or zero for fixed position-only keys). Later fixed-mask affine tests are affine in these statistics with exact denominator weights in their directions.

**One head, payload-dependent archive keys.** Clear the single positive denominator as in Phase 10 §2, using first-layer numerators including biases times denominator, augmented with the denominator itself, $h=k_1+1$. Every ReLU and residual map pulls through the SAME positive denominator, including all affine biases (multiply by that denominator); the sign including fixed ties is unchanged. Each block's numerator/denominator half-contrast is determined only by its two alternative key/value banks. Mark both b-key banks, $w=2b d_kp$. Given them, its vector across q/statistics is an affine function of $2b d_v$ real values, hence contained in a fixed linear space of dimension $s_0\le2b d_v+1$. Positive homogeneity covers arbitrary signed ReLUs and fixed linear skips. No claim for parallel payload-dependent heads with multiple changing denominators (nonlinear products in orientation signs).

In both classes actual first-layer statistics are an affine function of G independent orientations. For a given hidden-mask history every later preactivation and output score is an affine function of those same statistics, since each ReLU is then a fixed diagonal linear map. The directions can depend on q, the full labels, the denominator weights, and the realized masks. Theorem A allows arbitrary direction vectors $a_q\in\mathbb R^h$. We do not need a maximum-volume direction basis or any joint normalization across queries.

## 4. Conditional pivotal selectivity on a public sample of groups

Recall the two exact discrete tools from Phases 9–10. For independent fair signs and a target coefficient of magnitude a>0, an affine comparison can flip on changing that target sign only if its nuisance affine sum lies in a closed interval of radius a. Its probability is at most
$$
 4/\sqrt{\sum\min(1,|c_g/a|^2)}
$$
(cap at one). For completeness, orient coefficients of magnitude $>a$ positively: configurations in an interval of length $2a$ form an antichain, since strict inclusion changes the sum by $>2a$. Counting maximal subset chains bounds their probability by the central binomial probability $\le2/\sqrt n$. For small coefficients, variance $\sigma^2$, condition on the larger ones and use $(\sin(x/(2a))/(x/(2a)))^2\ge9/10$ on $[-a,a]$ with Fourier triangular probability density $a(1-a|t|)$ on $[-1/a,1/a]$; independence and $|\cos(c_g t)|\le e^{-(c_g t)^2/2}$ give $<3a/\sigma$. The better bound is at most $4/\sqrt{n+\sigma^2/a^2}$. Exact ties are included by the closed interval. Zero target coefficient cannot cause a flip.

For an affine threshold of independent signs assigned at random to J bins, resampling all signs in one distinguished bin changes its output with probability at most $1/\sqrt J$. Represent each sign by two independent alternatives and an independent orientation of its bin; changing the chosen bin orientation resamples it. Conditional on alternatives and assignments the threshold is affine in J orientations. Orient coefficients monotonically; the total influence is the expectation of the threshold sign times their sum, at most $\sqrt J$ by Cauchy–Schwarz. Exchangeability of bin labels gives the claimed average for the distinguished bin. Both tools work for exact real arithmetic, no Gaussian distribution assumption, no margin or tiny-coefficient deletion.

Use fixed resource ceilings (pad hidden widths with zero units if a seed would choose smaller ones). Set
$$
 J_\nu=(200 l k_\nu)^2,\quad P_*=\prod_{\nu=1}^l J_\nu,\quad
 L=(200(k_{\rm tot}+1))^2,\qquad k_{\rm tot}=\sum k_\nu.
$$
Draw independent public bins for every group at every stage, independent of R, label bank, augmentation and orientations. Retain only bin 1 at each nested stage. Let S be the deepest retained group set, so its membership flags are i.i.d. Bernoulli $1/P_*$ and its expected size is $n_0=G/P_*$. For a query q first work with target block excluded from all nuisance restrictions. The useful-direction event is the existence of an affine hidden/output direction in its h statistic dimensions having nonzero target contrast and clipped nuisance energy $\le L$ over the retained other groups. We justify the conditional probability bound without assuming anything about labels after observing the checkpoints.

At stage $\nu$, use fresh reference signs on that stage's new retained subset; take the positive target orientation and previously linearized masks to evaluate a reference mask at that layer. **All earlier reference constructions used actual signs only outside their respective retained sets.** Given their reference signs, bins and actual outside signs, the next retained orientation signs are therefore strictly independent fair. The probability of mismatch with the positive-target surrogate at layer $\nu$ is at most $k_\nu/\sqrt{J_\nu}$, by the random-bin lemma. Sum over layers: at most $1/200$. At the end condition on actual nuisance signs outside the final retained set and the fresh reference variables, NOT on actual-mask equality. If the useful-direction event fails, every candidate hidden or final direction has either zero target contrast or clipped energy above L. The discrete interval lemma thus bounds the probability any of the selected $k_{\rm tot}+1$ surrogate thresholds flips on the target orientation by $4(k_{\rm tot}+1)/\sqrt L=1/50$. If neither reference mismatch nor such a surrogate flip occurs, induction on layers shows the two actual branches have identical respective reference masks and final decision. This is an event inclusion, not conditioning on agreement. Consequently failure of the useful event together with an actual bit flip has probability at most $1/200+1/50=0.025$. By (6) the good event (existence of a direction) has averaged probability $>0.79-0.025>3/4$.

This argument only conditions on deterministic label/augmentation realizations to establish independent orientation statistics. Crucially, the label bank in the next step remains unconditionally random. Also, although useful directions may be derived with randomized references, we only need their existence; they can be chosen by the adversary allowed in Theorem A.

If the target block belongs to S, conditioning on its independent bin choices leaves all other bins i.i.d. and leaves the whole label/augmentation distribution unchanged (this membership has probability $1/P_*$ for every target). Therefore, averaging over uniform queries, public seed, labels, augmentation and bins,
$$
 \mathbb E Y > \tfrac34 n_0,\qquad
 Y=\frac{\#\{\text{good queries with target in }S\}}{Mb},\quad
 0\le Y\le n=|S|.                                                \tag{7}
$$
For such good queries the directions satisfy exactly (1) with sums over S, since the proof retained all non-target groups in S. Different queries are allowed different directions. We are not selecting query-dependent training or normalization spaces.

Since $n\sim\operatorname{Bin}(G,1/P_*)$ has variance $\le n_0$, Chebyshev and Cauchy–Schwarz imply $\mathbb E[n\mathbf1_{n>2n_0}]\le2$ and $\mathbb E[n\mathbf1_{n<n_0/2}]\le2$: for the upper tail use $n=n_0+(n-n_0)$, probability $\le1/n_0$, and Cauchy–Schwarz; for the lower tail use $n\le n_0/2$ and probability $\le4/n_0$. For $n_0\ge16$, (7) gives
$$
 \Pr\{n_0/2\le n\le2n_0,\quad Y\ge n/4\}>1/8.                  \tag{8}
$$
Indeed the contribution outside the middle band is $\le4$, within the band on the complement of the desired event at most $n_0/4$, and on the event at most $2n_0$ times its probability. For a bare affine head one can take S to be all G blocks and use the discrete interval lemma directly with a constant L (e.g. $L=200^2$); the same event with positive probability follows. No per-instance good-fraction claim was needed.

## 5. Theorem B: unconditional dense joint finite-state prefill wall

Apply Theorem A conditional ONLY on R and the independent public sample S. Its families $U_g(W)$ are fixed by §3.1 independently of label permutations. Even though actual chosen W and contrast vectors depend on label-correlated checkpoints and payload pairs, Theorem A has granted the adversary arbitrary such choices. All activation and head denominator directions can also be adversarial. For every R and S in the middle band of (8), uniform permutation labels permit the upper bound (5) with $\gamma=1/4$, $\alpha=1/8$, $a=\lceil Mb/8\rceil$, $D_*=2MbL+1$, and
$$
 k=\lfloor n/(8D_*)\rfloor,\qquad
 k\ge n/(16D_*)\ge n_0/(32D_*) \quad\text{if }n_0\ge32D_*.
$$
Since $\binom nk\le(en/k)^k$, the per-instance upper probability is at most the Nth power (N=ka≥1) of
$$
 \frac{e(1+L)s_0 h}{\alpha k}\,
 (en/k)^{1/a}\,2^{(Mb+w)/a}.                                    \tag{9}
$$
It holds uniformly for all R and S because dimensions and budgets are fixed upper bounds, even if the underlying subspaces vary with R. If this upper base were less than 1/8 for every S in the band, the event (8) would be impossible. Using $n/k\le16D_*$ and the lower bound on k yields the necessary resource law
$$
 \boxed{s_0\ \ge\
 \frac{n_0}{2048 e\,D_* h(1+L)}
 (16 eD_*)^{-1/a}\,2^{-(Mb+w)/a},
 \quad n_0=\frac{T}{bP_*}.}                                      \tag{10}
$$
Here $s_0=b d_v$, $w=0$ for position keys; $s_0=b d_v$, $w=b d_kp$ for parallel payload-independent keys; or $s_0=2b d_v+1$, $w=2b d_kp$ for the single-head homogeneous case. Note the factor 2048 is $32\cdot8\cdot8$: the pruning lower bound, good-slot fraction, and probability threshold. The strict inequalities in (8) only strengthen the displayed necessary weak inequality.

For constant D, all widths, M, H, state rank and lattice bit budgets polynomial in m, choose b a sufficiently large power of two polynomial in m satisfying $b\ge2^{16}B_0$. Then $P_*,L,D_*,h$ are polylog, $n_0$ is $T/\operatorname{polylog}T$, and $a\ge Mb/8$. For $M=m^2,m^3$ the key-charge factor is bounded below by $2^{-O(1+d_kp/M)}$, and for position-only archived keys it is bounded below at every fixed M. Thus (10) requires $s_0$ at least $T/\operatorname{polylog}T$ under the proposed resources, contradicting $s_0\le2b d_v+1=\operatorname{polylog}T$. No coarsening of joint raw label maps, no sparse exceptions, no layer writer constraints, no checkpoint forcing, no restrictions on receiving rank. The label-dependent initial state can be as complicated as the actual uniform finite-word state permits. This is the requested closure for the entire specified **uniform / finite-lattice-state** dense joint prefill, also for the balanced modular half-circle map of Phase 18, with arbitrary position dependence. The size of the raw input in the shared values is irrelevant; the proof bounds random allocation dominance, not prompt entropy.

### 5.1 Conservative explicit finite separation

Use the resource ceilings of the header and choose
$$
 b=2^{\lceil\log_2(2^{24}m^9)\rceil}\le2^{25}m^9.
$$
For $m\ge512$, $\log_2 b+2\le m$, $p,p_b\le11m$, $B_0\le115m^8$, hence $b\ge2^{16}B_0$. For $m\ge8192$, $G\ge2^{16}$. With $l\le4,h\le6m^{36}$, we have $P_*\le2^{80}m^{240}, L\le2^{22}m^{60}$. Thus
$$
 n_0\ge T/(2^{105}m^{249}),\quad D_*\le2^{49}m^{72},
 \quad k\ge T/(2^{159}m^{321}),\quad n/k\le2^{53}m^{72}.
$$
All integer floor conditions hold when $2^m>2^{159}m^{321}$, in particular at the stated m. Also $s_0\le2^{30}m^{14}$ and $1+L\le2^{23}m^{60}$. At growing axes and $m\ge16$, $d_kp/M\le24$, so $(Mb+w)/a\le8(1+2\cdot24)=392$ (position-only even at fixed M gives 8). The base (9) is bounded above by
$$
 \frac{2^{220}m^{431}}{T}\,(2^{55}m^{72})\,2^{392}
 =2^{667}m^{503}/T.
$$
At $m\ge8192$, $2^m>2^{671}m^{503}$ (check $m=8192$ by powers of two and use $(1+1/m)^{503}<2$ thereafter). Thus base $<1/16$, contradicting (8). This single displayed regime includes the previously very general Phase 15 resource ceilings; its sufficient finite threshold is astronomically large. Neither these exponents nor the failure at that threshold are claimed optimal. They do not justify an empirical prediction at 128K context.

For the user's bare abstract problem ($h=1$, fixed L, $n=G$), (5) is directly much sharper. With fixed b=1,M=1 and common or distinct spaces, constant good fraction and constant success imply $s_0=\Omega(G)$; at b polylog and M growing, $k\asymp G/(Mb(1+L))$ and the same counting law excludes all proposed polylog spaces. A random Gaussian family independent of labels also obeys (5) by conditioning on that family; no special assumption on its conditioning or coherence. Attention exponential-kernel spaces form only a particular allowed family. The proof did NOT need their additional algebraic structure or positivity.

## 6. Exact scope of closure and remaining architectural gaps

**What changed.** Phase 18 solved checkpoint-preserving near-complementary payload coupling, but could not justify label concentration in the resulting conditional fibers. Here the only use of the coupling is to obtain **block-local orientation contrasts**. All their raw origins can be forgotten; in Theorem A they can be chosen arbitrarily by an adversary with full label knowledge. The invariant is a tensor-allocation leverage budget, and the only label counting is the ordinary independent permutations on fixed selected input slots, or the union over such slots and local key words. This is why the $c B_{\mathrm{ckpt}}$ cancellation never arises. In particular no coordinate-replacement entropy law, sparse exception law, independence after the checkpoint mark, or approximate mask freezing is needed.

**What has been closed.** Uniform finite-word acyclic prefill for arbitrary dense joint raw maps, arbitrary nonlinear writes, single-head payload-dependent or parallel payload-independent archive keys in growing axes, exact unrounded single-read decode with fixed-depth ReLU/residual FFN, no receiving-rank restriction. Fixed axes with position-only archive keys are also covered. The proof includes exactly/rounded prefill and finite-lattice semiseparable states. The previous fixed-M content-key multihead annihilation remains legal and consistent: the $d_kp/M$ key-count penalty is no longer O(1) for fixed M, so (10) can be vacuous. Unlike the prior local proof based on expected effect of random labels, the abstract dominance theorem allows globally chosen vectors, even if the adversary can perform arbitrary nonlinear computations on the entire input.

**What has NOT been closed.** If the acyclic prefill coefficient matrix is an arbitrary dense full-cross-cut-rank fixed matrix, there may be no small exact increment/future-influence summary of each analysis block. Preserving all later actual observations may consume too many bits, and even rank-one exponential analog state can have singleton latent fibers (Phase 17 §6). The orientation construction would then be unjustified; the abstract dominance theorem remains true but may not apply. A general acyclic state update with no bounded exact block-fiber capacity is not included. Parallel payload-dependent keys can have several different orientation-dependent denominators and fail the affine-statistics premise; a rounded receiving quantizer and other arbitrary readout nonlinearities also require another step. No claim here about full arbitrary Transformer training or numerical performance.

**Chunk-size comparison.** The Phase 15 horizontal construction with $C=\Theta(m^6)$ solves the full context in one prefill and one parallel decode, same resource ceilings and even rounded finite words. Our acyclic impossibility at uniform/lattice finite-state prefill is unconditional on label dependence and exact decoder rank, contrasting with that positive construction in the stated parameter scale. However Phase 15 uses **nonuniform position-copy prefill queries**; it does not prove a recurrent uniform-weight escape. Nor do we here prove all possible acyclic nonuniform position-only prefill weights fail. Thus calling this an unrestricted matched chunk-size-only separation against all acyclic readers would still overclaim. The exact restriction (finite increment/future-sketch structure) and the earlier separate physical rounded-copy separation of Phase 16 should be retained. We have closed the specified joint uniform finite-word problem, not created a second architecture theorem by conflating different prefill interfaces.

## 7. Reproducibility

Run python3 working/addressing_order/check_phase19.py. Exact stdlib certificates verify pruning, allocation multiplicities, rational tensor maps and projection leverage, scalar and vector-direction spaces, marked coordinate spaces, triangular countermodel, independent-sample and constants. Small finite checks support the general proof; the decisive bound is the analytic tensor image dimension and leverage trace, not empirical trials. No prior files or locked studies are edited.
