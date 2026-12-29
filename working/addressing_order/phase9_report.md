# Addressing Order, Phase 9 — discrete random restrictions break the exponential ReLU facet barrier

**Regime and verdict: POLYNOMIAL-IN-k RELU LAW PROVED, for both Tier R+ (all outer coefficients nonnegative) and Tier R± (arbitrary signed outer coefficients), both Core 1 (every fixed stochastic real W, M=1) and Core 2 (actual content-dependent shared keys, including arbitrary payload-dependent keys).** Let $T=2^m$, integer $m\ge16$, $T_0=2^{16}$ for validity of every main inequality, $M=m^2,m^3$ or the explicitly quantified general $M\ge1$, $L_{\rm prefill}=0$, $L_{\rm dec}=H=1$, $d_k=2m$, $A=100m$, $p=10m+32$, $d_v=O(\mathrm{polylog}\,T)$ with $d_vp/(Mm)\to\infty$, and any $k\ge1$ including $k=4d_v=O(\mathrm{polylog}\,T)$. The $M$ label axes are actual independent permutations of $[T]$; per-input error $\varepsilon<1/10$ is required. Values are arbitrary position-dependent real vectors, including the ordinary polynomial range $|V|\le T^{D_0}$, $D_0=10$; keys are p-bit words, queries and all ReLU/readout coefficients may be real. Softmax and the ReLU output are exact, with no rounding, margin, Gaussian, numerical-rank or noise assumption. All parameters of the FFN may depend on the public query and independent seed, not the input. Theorem A gives $d_v+1\ge T2^{-3d_kp/M}/(384Q)$ with explicit $Q=O(k^6M^2m+k^7)$ for arbitrary payload-dependent keys; Theorem B gives $d_v\ge T/(192Q)$ for every fixed W at $M=1$, and $d_v\ge T2^{-3d_kp/(2M)}/(192Q)$ for payload-independent keys. This excludes every polylog-width two-layer ReLU, positive or signed, at $M=m^2,m^3$, with no exponential facet penalty, and uses the genuine shared-bit distribution (also a legal restriction of the arbitrary axis-specific per-input task). Theorem C further proves a fixed-axis wall $d_v+1\ge T^{29/32-165/(4M)}/(384Q)$ for payload-independent keys at every fixed $M\ge46$ (and in particular at $M=48$); the unrestricted payload-dependent fixed-small-M threshold remains open. For transparency, conservative sufficient *nontrivial separation* thresholds against $d_v\le m^4,k\le4m^4$ are $m\ge512$ for both growing-axis regimes and fixed W, $m\ge65536$ for fixed $46\le M\le m^3$, and $m\ge2048$ for fixed $64\le M\le m^3$ in the geometric law. These are enormous asymptotic witness lengths, not a practical 128K claim; validity itself starts at $m=16$. The previous affine escapes for $M\le11$ and qualified $M=12,13$ remain legal for either ReLU tier. No new escape above those ranges, sharp fixed-M capacity, arbitrary-depth FFN theorem, or arbitrary-decoder theorem is claimed.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample first: why neither the facet count nor the line-crossing shortcut settles the problem

The requested FFN has score
$$
F_q(O)=\sum_{r=1}^k a_{q,r}\,[g_{q,r}^\top O-\theta_{q,r}]_+-b_q,
\qquad [x]_+=\max(x,0).
$$
Tier R+ has $a_{q,r}\ge0$; Tier R± has no sign restriction. The output is a binary threshold of $F_q$, with any fixed tie convention. The inner computation is not replaced by a Boolean combination of its hidden activation bits.

### 1.1 Scalar radix extraction and sawtooth tests

The exact-real loophole of Phase 8 does not automatically produce a shallow FFN. On a scalar line a sum of $k$ hinges is affine between at most $k$ knots, regardless of the signs of its coefficients. Each open interval has at most one nonconstant threshold crossing; exact zeros, including a constant-zero interval or an isolated knot at zero, must be counted separately under a fixed tie convention. On an ordered finite sample its predicted signs therefore have at most $3k+2$ constant runs (at most two runs inside each open interval and one per knot). A scalar radix mixture containing all $2^n$ binary strings in increasing binary order has alternating least-significant bits. A classifier constant on $R$ runs can be correct on at most $(2^n+R)/2$ of these strings. Thus a single such read with a k-ReLU scalar decoder has error at least
$$
\frac12-\frac{3k+2}{2^{n+1}}.
$$
This calibration includes arbitrarily fine radix codes, bounded rescalings, exact threshold ties, soft-thresholding, trimmed piecewise-linear scores, and any signed sawtooth made of these $k$ hinges. It is not a reduction of arbitrary multidimensional ReLU to this scalar example.

For Tier R+ the nonpositive region is convex (and the strict sublevel set is also convex), so each line meets it in an interval, possibly empty, a singleton, or a full line. A boundary segment may lie inside the level set; it is not literally true that every such boundary intersection consists of at most two points. More fundamentally, a line-crossing bound alone cannot be used with the discrete nuisance distribution. For example, take any subset of the vertices of a hypercube and its convex hull: every omitted vertex lies outside the hull, since all cube vertices are extreme. In particular a convex set can encode parity on the cube, although every line meets the set in an interval. This is not a small-width network construction, but rules out the bare convexity argument. An arbitrary discrete Rademacher mixture need not have a continuous density along the target direction.

### 1.2 Cancellation and all active sets: actual pivotal countermodels

A hidden-gate-only pivotal argument fails even for Tier R+. For independent signs $z_i,z_t$, put $Z=\sum_{t\ne i}z_t$, take $B>T$, $0<\delta<1$, and consider two always-positive preactivations
$$
B+Z+\delta z_i,\qquad B-Z+\delta z_i.
$$
With both outer coefficients positive one, subtract $2B$. The score is exactly $2\delta z_i$. Neither hidden activation bit ever changes, and each hidden direction individually has arbitrarily large clipped energy relative to the small target coefficient. Their **sum** cancels the nuisance. This can be implemented with a uniform fixed read, two channels, local bounded values after multiplying by T to undo averaging, and an affine hidden bias. It is a single designated-bit calibration, not a solution of all permutation queries.

A genuinely changing activation-pattern calibration is $|z_1|+\delta z_i-1$ with $z_1\in\{-1,1\}$: realize the absolute value by two positive ReLUs, and the linear term using a shifted always-positive ReLU. The output equals the target sign although the effective affine direction depends on the nuisance sign. More generally the positive classifier $\sum_{r=1}^k[x_r]_+>1$ has $2^k-1$ distinct relatively open boundary facets (one for each nonempty positive-coordinate support). Independent sign inputs visit all $2^k$ hidden patterns. The previous exponential facet expansion is a valid representation, and cannot in general be replaced by polynomially many *fixed affine tests*. But its representational cost need not be the probabilistic cost of a **bit retrieval** proof.

Signed-ReLU magnitude differences, for example $|Z+\delta z_i|-|Z-\delta z_i|$, do not generally eliminate nuisance signs: for $|Z|>\delta$ that expression is $2\delta z_i\operatorname{sgn}(Z)$. Thus ordinary trimming or cancellation is not a certified escape on arbitrary labels/payloads. We do not assume Gaussianity of this nuisance or rely on failure of particular estimators as proof.

### 1.3 Existing small-axis escapes remain

The earlier signed-spherical single-read affine constructions for $M\le11$ remain available: any affine score $L(O)$ is $[L(O)]_+-[-L(O)]_+$, a width-two signed FFN. A scalar affine sign test $L(O)>0$ is also representable by $[L(O)]_+>0$ with the zero-on-negative-side tie convention, or by a shifted positive hinge on the finite legal input set with a suitable threshold. Hence Tier R+ does not give a new obstacle to those direct escapes. The qualified subset randomization from Phase 5 at $M=12,13$ likewise persists. No general fixed-M escape beyond them was established. Theorems below exclude the entire proposed growing-axis escape (and exclude every fixed W even at a single axis), not just these estimator families.

## 2. Two discrete tools

### 2.1 Closed-interval clipped small-ball estimate

For independent uniform signs $z_t$ and any finite real coefficients $c_t$, $a>0$, set $E(a)=\sum_t\min(1,(c_t/a)^2)$. Then
$$
\sup_x\Pr\left(\left|\sum_t c_tz_t-x\right|\le a\right)
\le \min(1,4/\sqrt{E(a)}).                                      \tag{1}
$$
This is the Phase 7 small-ball lemma, repeated here to make the discrete inputs and exact ties explicit. Condition on the small coefficients, and orient the $n$ coefficients of magnitude $>a$ positively. Configurations in a closed interval of length $2a$ form an antichain of subsets: strict inclusion changes the sum by more than $2a$. A uniformly random maximal subset chain meets an antichain at most once, so its uniform measure is at most the central binomial probability, $\le2/\sqrt n$. The latter follows, for even $n=2j$, from $4^{-j}\binom{2j}{j}\le1/\sqrt{j+1}$ by the ratio $(2j+1)/(2j+2)$, with the odd case bounded by the previous even case. For the coefficients of magnitude $\le a$, condition on the large signs; write their sum-of-squares as $\sigma^2$. The test function $f(v)=(\sin(v/(2a))/(v/(2a)))^2$ exceeds $9/10$ on $[-a,a]$ by $\sin x/x\ge1-x^2/6$. Its Fourier representation is the triangular probability density $a(1-a|t|)$ on $[-1/a,1/a]$, obtained by convolving the uniform density on $[-1/(2a),1/(2a)]$ with itself. For $|u|\le1$, $|\cos u|\le e^{-u^2/2}$ by differentiating $\log\cos u$. Independence bounds the interval probability by $(10/9)a\int e^{-\sigma^2 t^2/2}\,dt<3a/\sigma$ (integrate over the full real line). Taking the better bound gives $\sqrt{4+9}/\sqrt{n+\sigma^2/a^2}<4/\sqrt{E(a)}$, with missing components ignored. All estimates are for the discrete distribution including exact coincidences. QED.

### 2.2 Random-bin resampling stability of a single affine threshold

**Lemma 1.** Let $f:\{-1,1\}^n\to\{-1,1\}$ be any affine threshold, including a fixed tie convention. Independently assign each sign to one of $J\ge1$ bins uniformly. Resample all signs in bin 1 independently, leaving the other signs unchanged, to obtain $z'$. Then
$$
\Pr(f(z)\ne f(z'))\le J^{-1/2}.                                 \tag{2}
$$

**Proof.** For any affine threshold on $J$ independent signs $\xi_b$, orient each coordinate by the sign of its coefficient (choose either orientation for zero). The result is coordinatewise monotone. If $I_b=\Pr(f(\xi)\ne f(\xi^{\oplus b}))$, conditioning on coordinates other than $b$ gives $I_b=\mathbb E[f(\xi)\xi_b]$ in the oriented variables. Therefore $\sum_b I_b\le\sqrt{J}$ by Cauchy–Schwarz. This includes exact threshold ties.

To simulate the resampling experiment, choose two independent fair signs $u_t,v_t$ for each original coordinate, its independent bin $b(t)$, and an independent fair orientation $\xi_b$ for every bin. The current sign is $(u_t+v_t)/2+(u_t-v_t)\xi_{b(t)}/2$. Reversing $\xi_1$ gives the resampled sign. Conditional on the bin assignment and the two alternatives, the function of $\xi$ is still one affine threshold. By exchangeability of bin labels, the average influence of bin 1 over the random assignments and alternatives equals the expected average influence over all bins, at most $1/\sqrt J$. The original/resampled pair has precisely the desired law: conditional on the bins and orientations, each affected coordinate uses an independent pair of fair signs, and each unaffected coordinate uses one fair sign. QED.

In particular, for $k$ affine hidden tests and $J=(100k)^2$, the probability that **any** hidden activation changes under this resampling is at most $1/100$. No Gaussian invariance or small individual coefficient hypothesis is required. This is the mechanism that permits a reference activation pattern chosen independently of the unresampled signs.

## 3. Random restriction makes one active facet safe without an exponential union bound

Fix the public seed and query $q=(j,u)$, fix the entire label array $\mathcal A=(A_t)_t$, and let $i$ be its unique target position. On the shared-payload restriction write independent fair signs $z_t$. For content-dependent keys, denote the exact score of row t at either payload sign by $s_q^\pm(t,A_t)$. Set the positive softmax denominator
$$
Z=\sum_t e^{s_q^{z_t}(t,A_t)}>0
$$
and let $N_r=\sum_t e^{s_q^{z_t}(t,A_t)}(g_{q,r}^\top V_t^{z_t}(A_t)-\theta_{q,r})$. Positive homogeneity of ReLU gives the exactly equivalent sign test
$$
G(z)=\sum_{r=1}^k a_{q,r}[N_r(z)]_+-b_q Z(z).                     \tag{3}
$$
All $N_r,Z$ are affine in $z$ with full labels fixed. The denominator is NOT conditioned on or approximated; it is included as one of the affine statistics. Let $h=k+1$ and define the local contrast vector $v_{q,t}(a)\in\mathbb R^h$ whose first $k$ coordinates are
$$
\tfrac12\{e^{s_q^+}(g_{q,r}^\top V_t^+-\theta_{q,r})
          -e^{s_q^-}(g_{q,r}^\top V_t^--\theta_{q,r})\},
$$
and last coordinate is $(e^{s_q^+}-e^{s_q^-})/2$. For fixed W instead let $N_r=g_{q,r}^\top O-\theta_{q,r}$ and $Z=1$, so $v_{q,t,r}=W_{u,t}g_{q,r}^\top D_t(a)$ with $D_t=(V_t^+-V_t^-)/2$, and the last contrast is zero. No restriction on values or W rank is imposed.

If the active pattern is $P\subseteq[k]$, the score (3) is the affine function with nuisance coefficients $d_P^\top v_{q,t}(A_t)$, for
$$
d_P=(a_{q,1}\mathbf1[1\in P],\ldots,a_{q,k}\mathbf1[k\in P],-b_q).
$$
The possible directions of hidden tests are $e_1,\ldots,e_k$. All these directions are predetermined as a set; the actual one selected by the hidden pattern is not predetermined.

Put
$$
J=(100k)^2,\qquad \rho_0=1/J,\qquad L_0=(100h)^2.
$$
Independently assign nuisance positions to J bins, and write $S$ for bin 1. The target is excluded regardless of its bin (equivalently assign an independent bin to every row, then delete i from S). Define the sampled clipped energy of a normalized direction $a_0\in\mathbb R^h$ by
$$
X_S(a_0;\mathcal A)=\sum_{t\in S,\,t\ne i}
               \min(1,|a_0^\top v_{q,t}(A_t)|^2).
$$
Call a profile $(R,q,\mathcal A,S)$ **good** if one of $d=e_r$ or $d=d_P$ has $d^\top v_{q,i}\ne0$ and, after normalization $a_0=d/|d^\top v_{q,i}|$, has $X_S(a_0)\le L_0$.

**Lemma 2 (pivotal selectivity on a random restriction).** The probability of a good profile exceeds $3/4$, under uniform q, actual independent permutations, and independent seed and bins.

**Proof.** For the same nuisance signs, consider the two predictions at target signs $+1,-1$. Correctness of both implies they differ. Their average probability of differing is at least $1-2\varepsilon>4/5$.

On a bad profile, condition additionally on the nuisance signs outside S. The signs inside S remain independent fair. If the target flip changes one of the hidden activation tests, its crossing interval for the nuisance affine sum has radius $|e_r^\top v_{q,i}|$; when the radius is zero no crossing is possible. Otherwise (1), the bad-profile condition, and a union over only the given k hidden tests bound the probability by $4k/\sqrt{L_0}$. This conditioning has not selected a hidden pattern.

Separately, hold the target positive, resample signs *inside S*, and use the hidden pattern $P_*$ of this independent reference assignment. By Lemma 1 and a union bound, the probability (averaged over S and all signs) that the original positive-target pattern differs from $P_*$ is at most $k/\sqrt J=1/100$. On the event with neither hidden-target crossing nor reference mismatch, both original target branches have this same pattern. Their final score comparison is then an affine comparison in direction $d_{P_*}$. Crucially, after conditioning on $\mathcal A,S$, the outside signs and the independent reference signs, $P_*$ is fixed **and the original signs in S are still independent fair**. We do not condition on the event that the actual pattern equals the reference. Instead the event of a final flip with matching patterns is a subset of the event that this fixed reference-direction affine comparison flips, without that matching condition. On a bad profile (1) bounds the latter probability by $4/\sqrt{L_0}$, or zero when its target coefficient vanishes.

Thus
$$
\Pr(\text{output flips and profile bad})
\le\frac{4(k+1)}{\sqrt{L_0}}+\frac{k}{\sqrt J}
=\frac1{20}.
$$
Subtract this from $>4/5$ to prove the claim. This proof works for arbitrary signed outer coefficients, not only convex scores. It explicitly allows a nuisance-dependent final direction and never conditions an anticoncentration inequality on that direction's actual activation event. QED.

The remaining issue is to make the direction normalization local and fixed before the input arrives. A deterministic maximum-volume basis will replace all the possible ReLU directions by only $h$ auxiliary contrast coordinates. First we need a uniform concentration result on the actual permutations, not merely independent rows.

## 4. A multiplicative permutation tail, with no loss of \(\sqrt{T}\)

The following strengthens the additive-deficit device of Phase 8 for nonnegative clipped sums. It is useful here because the random restriction is very sparse.

**Lemma 3 (bounded size-biased forcing on permutations).** Let $A_1,\ldots,A_T$ be the row tuples of $M$ independent uniform permutations of $[T]$, and $B_t$ independent Bernoulli flags, independent of all permutations. For arbitrary functions $f_t(A_t,B_t)\in[0,1]$, let $X=\sum_t f_t$, $\mu=\mathbb E X$. If $\mu>0$, then
$$
\Pr(X\le\mu/2)\le \exp[-\mu/(8(M+1))].                         \tag{4}
$$

**Proof.** Write $\mu_t=\mathbb E f_t$. Select position t with probability $\mu_t/\mu$, ignoring zero-mean terms. Independently of the original array, draw a local tuple and flag $(a,b)$ with its original probability mass multiplied by $f_t(a,b)/\mu_t$. In each axis transpose the desired label $a^{(j)}$ into position t, swapping with the unique row currently holding that label. Set flag $B_t=b$, leaving all other flags unchanged. For any fixed forced label, the resulting uniform permutation is uniform conditional on that label at t: each resulting permutation has exactly T equally likely original preimages, one for each possible swap partner, including no swap. Independence of the axes and of the other flags gives exactly the distribution of the full array conditional on the desired local tuple and flag. Thus the modified sum $X^s$ has the **size-biased distribution**: for any bounded function $g$, $\mu\mathbb E g(X^s)=\mathbb E[Xg(X)]$, by the selection weights and the local bias. The coupling alters at most $M+1$ rows, so $X^s\le X+C$, $C=M+1$.

For $\lambda<0$ let $f(\lambda)=\log\mathbb E e^{\lambda X}$. The size-bias identity gives $f'(\lambda)=\mu\mathbb E e^{\lambda X^s}/\mathbb E e^{\lambda X}\ge\mu e^{\lambda C}$, using the coupled bound. Integrating from $\lambda$ to zero and $f(0)=0$ yields $f(\lambda)\le(\mu/C)(e^{\lambda C}-1)$. Exponential Markov with $\lambda=-1/C$ gives the lower tail at $\mu/2$ at most $\exp[-(\mu/C)(1/2-e^{-1})]\le e^{-\mu/(8C)}$ since $e>8/3$. QED. No posterior independence assumption, negative-association theorem, or restriction to label-independent coefficients is used.

**Lemma 4 (uniform sampled energy).** For fixed seed and query, put
$$
F(a_0)=\mathbb E_{\mathcal A}\sum_{t:A_t^{(j)}\ne u}
                    \min(1,|a_0^\top v_{q,t}(A_t)|^2),
\quad
D_*=8(M+1)[h(M+5)m+64].
$$
With probability at least $1-1/64$ over the label array and random bins, simultaneously for **every** $a_0\in\mathbb R^h$,
$$
\rho_0 F(a_0)\le D_*+2 X_S(a_0;\mathcal A)+2.                   \tag{5}
$$
The direction may be chosen after observing the array and the sample.

**Proof.** Round each clipped squared term down to a multiple of $1/T$ solely for this concentration proof, not in the model. The resulting bounded scalar functions over the at most $T^{M+1}$ possible position/tuple pairs are constant on the arrangement of at most $N=2T^{M+2}$ hyperplanes $a_0^\top v_{q,t}(a)=\pm\sqrt{\ell/T}$, $1\le\ell\le T$. All ties are included. The number of sign patterns of N affine hyperplanes in dimension h is at most $\sum_{j=0}^h2^j\binom Nj\le(1+2N)^h$: adding a hyperplane introduces at most twice the number of patterns on the new hyperplane, in dimension at most $h-1$, giving the stated induction. Degeneracies cannot increase it. The final bound follows from $\binom Nj\le N^j$ and the binomial expansion. Hence the number of distinct rounded local arrays is at most $\exp(h(M+5)m)$, since $T\ge2$ and $\ln T\le m$.

Multiply each such rounded term by the local off-target indicator and the independent bin-1 flag. The resulting sum $X'$ is exactly in the scope of Lemma 3; its mean $\mu'$ satisfies $\rho_0 F-1\le\mu'\le\rho_0 F$. If $\mu'\ge D_*$, the probability that $X'\le\mu'/2$ is at most $e^{-D_*/(8(M+1))}$. A union bound over the rounded arrays costs at most $e^{-64}<1/64$. On the simultaneous event, either $\mu'<D_*$ and $\rho_0 F<D_*+1$, or $X_S\ge X'>\mu'/2\ge(\rho_0 F-1)/2$. Both imply (5). This quantization controls only auxiliary clipped energies; it makes no approximation to keys, exact affine comparisons, ReLU scores, or actual errors. QED.

## 5. Deterministic directions, local subspaces and sampled routing lists

Set the explicit resource polynomial
$$
U=J(D_*+2L_0+2),\qquad Q=h^3U+h.                                  \tag{6}
$$
On the simultaneous event (5), every good profile admits one of its normalized directions with $F(a_0)\le U$. For each fixed seed and public query form the finite set of all normalized directions arising from the predetermined hidden tests or active-pattern directions on all possible label arrays (omit zero target coefficients), retaining only those with $F\le U$. Add $h$ vectors $\eta e_\ell$ with $\eta=[T(1+\max_{t,a,\ell}|v_{q,t,\ell}(a)|)]^{-1}$; each has $F\le1/T\le U$. This set spans $\mathbb R^h$. Select h vectors $b_{q,1},\ldots,b_{q,h}$ of maximal absolute determinant in this finite set, breaking ties in a fixed order. The vectors depend only on the seed, query and local encoder/reader specifications, not the realized labels or signs. No efficient construction of this auxiliary mathematical basis is required.

Every vector in the finite set has basis coordinates of magnitude at most one by the determinant replacement formula. Consequently for the auxiliary local contrasts
$$
C_{q,\ell,t}(a)=h\, b_{q,\ell}^\top v_{q,t}(a),\quad \ell\in[h],
$$
some target coordinate has magnitude $\ge1$ on every good profile where (5) holds: the useful normalized direction has target inner product of absolute value 1, so at least one of its h basis terms is at least $1/h$. Moreover
$$
\sum_{\ell=1}^h\mathbb E_{\mathcal A}\sum_{t:A_t^{(j)}\ne u}
        \min(1,|C_{q,\ell,t}(A_t)|^2)\le h^3 U
$$
since $\min(1,h^2 x^2)\le h^2\min(1,x^2)$. We now forget the restriction S; the auxiliary target-large event is an event only of a row's local tuple and the public query. Averaging over the restriction and applying Lemmas 2 and 4 shows that this event has probability $>3/4-1/64$.

Equivalently take a uniform row t, its uniform independent-axis marginal $a$, and an independent uniform axis J' with target query $q_0=(J',a^{(J')})$. This is exactly the law of a uniformly queried target row in independent permutations. Summing the last energy inequality over all MT queries, adding at most h per on-target axis, and dividing by T gives
$$
\mathbb E\sum_{q\in[M]\times[T]}\sum_{\ell=1}^h
                  \min(1,|C_{q,\ell,t}(a)|^2)\le M Q.            \tag{7}
$$
All auxiliary contrast coordinates for this row lie in a fixed linear subspace **conditional only on the local key mark**, not on the full key array. For arbitrary payload-dependent keys take $\kappa=(K_t^+(a),K_t^-(a))$. The vector over all queries and h basis coordinates is a fixed linear map of $(V_t^+(a),V_t^-(a),1)$, since the scores at both counterfactual keys then are known. This includes the denominator contrast and bias contributions in (3). So the subspace rank is at most $2d_v+1$. If keys are payload-independent, $K^+=K^-$, the bias and denominator contrasts cancel, and the rank is at most $d_v$ given the single key word. For fixed W the rank is at most $d_v$ with **no key mark**, because every coordinate is a fixed linear functional of $D_t(a)$.

Independently sample each complete query block with probability $\rho_1=1/(32 M Q)$, conditional on inclusion of $q_0$. Let $B$ be the selected query set. Given the actual local tuple, union-bound the event that any other sampled block has a coordinate of absolute value $\ge1$; also use Markov on the total squared energy of the sampled small blocks outside the target. The sum of both failure probabilities is at most $\rho_1\sum_{q,\ell}\min(1,|C_{q,\ell,t}(a)|^2)$: each large block is charged by at least one clipped unit, and the small-block contribution uses disjoint remaining terms. By (7) the average loss is at most $1/32$.

On the remaining good event, the target block has squared norm at least one, all other blocks have total squared norm at most one. For the coordinate-restricted subspace and its orthogonal projection $P_B$, Cauchy–Schwarz gives $|v_j|^2\le(P_B)_{jj}\|v\|^2$ for every vector in that subspace. Sum this over the target block: its projection trace is at least $1/2$. The list of blocks with trace at least $1/2$ depends only on row, seed, local mark and sample, and has size at most twice the subspace rank. It hits the target with probability
$$
>3/4-1/64-1/32=45/64>2/3.                                        \tag{8}
$$

This is a derived **sampled block-leverage list**, not a list-decoder hypothesis about what the FFN actually does. All of the hidden activation dependence has already been paid for by the random restriction, rather than a union over the $2^k$ final directions.

## 6. The polynomial ReLU law

Let $\beta=H(\kappa\mid R,t)/M$ in bits. Since the uniform local axis labels are independent, their mutual informations with the mark sum to at most its entropy. Thus $I(q_0;\kappa\mid R,t)\le\beta$. Compare with a reference law drawing an independent uniform query given the row, seed and mark, then using exactly the same conditional block-sampling kernel. KL divergence of true versus reference is at most $\beta$. Under the reference law the list-hit probability is at most $2r/(\rho_1 MT)=64r Q/T$ where r is the subspace rank bound: take the independent unrestricted block sample first, then condition on the uniform query being included, an event of probability $\rho_1$. The unconditional list has size at most $2r$ for every sample. Binary log-sum and true hit $>2/3$ give
$$
\beta\ge (2/3)\log_2(1/P_{\rm ref})-1,
$$
where the entropy cost of the binary hit event is at most one bit (if the stated bound on reference probability exceeds one the resulting inequality remains valid). Consequently
$$
r\ge\frac{T}{64 Q}2^{-3(\beta+1)/2}
  \ge\frac{T}{192 Q}2^{-3\beta/2}.                              \tag{9}
$$

**Theorem A (payload-dependent content keys, both ReLU tiers).** For every algorithm of the exact model in Paragraph 1,
$$
\boxed{\displaystyle d_v+1\ge\frac{T}{384Q}2^{-3d_kp/M}.}          \tag{10}
$$
Indeed $r=2d_v+1\le2(d_v+1)$ and the counterfactual key pair has entropy at most $2d_kp$, so $\beta\le2d_kp/M$. No variance bound after conditioning on realized keys is assumed; the only entropy argument concerns one row whose axis labels were independent before conditioning. All random seeds can be included in R. Every step uses exact discrete nuisance signs and arbitrary real value words; payload dependence is accounted for by (3). This proves the claimed end-to-end law for both convex and signed two-layer ReLU readers.

**Theorem B (fixed W and payload-independent keys).** For fixed W at M=1, $r=d_v$, $\beta=0$. Hence
$$
\boxed{\displaystyle d_v\ge T/(192Q)\qquad (M=1,\ \text{every fixed W}).} \tag{11}
$$
This is stronger in width scaling than the requested polynomial-power bound. For content-dependent keys that ignore the payload, $r=d_v$ and $\beta\le d_kp/M$, whence
$$
\boxed{\displaystyle d_v\ge\frac{T}{192Q}2^{-3d_kp/(2M)}.}         \tag{12}
$$
No bounded-score assumption was needed for (10)–(12), and the W case would even permit a fixed signed real linear mixture. In all cases the law applies to the actual query-dependent outer/inner ReLU coefficients; it does not claim that they are shared across queries.

With $h=k+1$, $J=10^4k^2$, $L_0=10^4h^2$, $D_*=8(M+1)[h(M+5)m+64]$, (6) is explicitly polynomial:
$$
Q=O(k^6M^2m+k^7).
$$
In particular at $M=m^2$ or $m^3$, $d_k=2m,p=10m+32$, the exponent $3d_kp/M$ is bounded (tends to 60 or 0 respectively). For any fixed powers of m bounding k and $d_v$, the width bound is asymptotically linear up to a polynomial in m, not merely a power $T^\alpha$. For fixed W the same reasoning gives $\Omega(T/(k^6m+k^7))$. There is no $2^k$ term, even when $k=4d_v$. This is not a sharp optimum width formula.

## 7. Geometric improvement for fixed axis counts

**Theorem C (payload-independent content keys, bounded scores, both tiers).** For every $\delta>0$,
$$
d_v+1\ge\frac{T e^{-4\delta}}{384Q}
 (1+2A/\delta)^{-3d_k/(2M)}.                                   \tag{13}
$$

**Proof.** On payload-independent keys all hidden coefficients are $e^{s_q} g_{q,r}^\top D_t(a)$ and the last contrast coordinate is zero. Therefore every normalized auxiliary coordinate constructed in §5 has the form $C_{q,\ell,t}(a)= e^{s_q} L_{q,\ell}(D_t(a))$ for a fixed linear functional $L_{q,\ell}$, regardless of signed cancellation among hidden units. This common multiplicative factor is essential. For fixed seed quotient the key space by the common kernel of the legal query linear forms and use norm $\max_q|\langle q,x\rangle|/\sqrt{d_k}$. The eligible key words lie in its radius-A ball. A maximal strictly $\delta$-separated subset is a $\delta$-cover, and its disjoint open radius-$\delta/2$ balls lie in the radius-$(A+\delta/2)$ ball. Volume in dimension at most $d_k$ bounds the number of representatives by $(1+2A/\delta)^{d_k}$. Use the representative as mark. Its scores $\tilde s_q$ obey $|\tilde s_q-s_q|\le\delta$ for every public query.

Replace only the **auxiliary contrast** by $\widetilde C=e^\delta e^{\tilde s_q}L_{q,\ell}(D_t(a))$. Its magnitude lies between the original magnitude and $e^{2\delta}$ times it, including exact zeros. Thus the target-large event survives and clipped energy (7) increases by at most $e^{4\delta}$. Sample with $\rho_1=1/(32 M e^{4\delta}Q)$; the same block-leverage proof uses rank at most $d_v$ and the cover entropy. The conservative bound (13) follows from (9). Actual ReLU output signs or activation patterns were never approximated. QED.

Taking $\delta=m/64$, $A=100m$, $d_k=2m$, we have $1+2A/\delta=12801$ and $12801^4<2^{55}$, so $\log_2(12801)<55/4$. Also $e^{-m/16}>T^{-3/32}$ since $\ln2>2/3$. Hence
$$
\boxed{\displaystyle d_v+1\ge\frac{T^{29/32-165/(4M)}}{384Q}.}     \tag{14}
$$
The exponent is positive already at fixed $M=46$ (at least $7/736$); at $M=48$ it is $3/64$, at $M=64$ it is $67/256>1/4$. All these imply polynomial width for any polylog k. This extends the Phase 7 fixed-axis wall to the actual magnitude-using ReLU reader, including signed ReLU and arbitrary position-dependent values. The modest cutoff improvement is just the tighter exact logarithm inequality, not a sharp geometric capacity result.

For arbitrary payload-dependent keys the two counterfactual exponential terms in each local contrast can cancel arbitrarily accurately. Relative approximation of each separately does not imply relative approximation of their difference. Theorem A uses exact key-pair words and fully covers growing $M$, but its entropy factor can be vacuous at fixed M. The coarse-cover argument of (13) cannot be asserted for this subclass. The fixed-axis region between existing direct/subset escapes and the sufficient geometric obstruction is not resolved, nor is the fixed-axis wall with arbitrary payload-dependent keys.

### 7.1 Explicit finite thresholds and architectural scope

For a conservative certificate, suppose $m\ge16$, $1\le M\le m^3$, $1\le k\le4m^4$. Then $h\le5m^4$, $J\le160000m^8$, $L_0\le250000m^8$, $D_*\le176m^{11}$ (use $M+1\le2m^3,M+5\le2m^3$ and $h(M+5)m+64\le11m^8$). Since $2L_0+2\le123m^{11}$, $U<2^{26}m^{19}$ and $Q<2^{34}m^{31}$; therefore $384Q<2^{43}m^{31}$. With $M=m^2,m^3$, for $m\ge96$, $3d_kp/M\le62$ and (10) gives $d_v+1>2^{m-105}/m^{31}$. At $m=512$ this exceeds $m^4+1$ and increases relative to $m^4+1$ thereafter (use $m^{35}+m^{31}\le2m^{35}$ and logarithmic derivative, $\ln2>1/2$). The fixed-W case follows with the still stronger bound (11) and $M=1$. At $M\ge46$, the geometric estimate gives $d_v+1>T^{7/736}/(2^{43}m^{31})$, sufficient at $m=65536$ and thereafter for $d_v\le m^4$. At $M\ge64$, use exponent $>1/4$ and $m\ge2048$. The supplied exact integer certificates check these conservative endpoint inequalities and monotonicity. These huge numbers are disclosed precisely to distinguish applicability from practical separation, not to advertise a finite 128K guarantee.

For comparison, a separate per-axis key bank with $d_k=2m$, matched score cap and one signed value coordinate answers each axis by an affine sign. The construction in Phase 7 §5 uses a length-$2m$ binary linear code of minimum distance $>2m/16$ (random generator plus union bound) to make the target score gap $>11m$, hence target weight $>1/2$ for every permutation. Phase 9's two-layer ReLU theorem shows that the single shared record-local bank cannot repair this growing-axis loss merely by increasing the FFN to polylogarithmic width. This is a one-read shared versus axis-selected separate-bank comparison; it is not a matched-multiple-read impossibility, as Phase 8's exact-real arbitrary-router counterexample already demonstrates. It is not a result about an arbitrary contextual prefill or a claim that a stocked LLM instantiates the ideal comparator.

## 8. Verdict and audit boundary

| Scope | Phase 9 proved outcome |
|---|---|
| Fixed W, arbitrary local values, signed or convex polylog-width ReLU | (11): $\Omega(T/(k^6m+k^7))$ value width, no rank or precision drop |
| Actual payload-dependent shared keys, both tiers | (10): near-linear width up to polylogarithmic factors at $M=m^2,m^3$ |
| Actual payload-independent keys, both tiers | (12), (13), (14): same growing-axis exclusion; polynomial width even for fixed $M\ge46$ |
| Fixed-small-M exact capacity, general payload-sensitive keys | Unresolved; earlier affine escapes remain, coarse-cover cancellation obstruction remains |
| Arbitrary nonlinear decoding or arbitrary-depth nonlinear networks | Not asserted; exact-real observation and adaptive escape of Phase 8 are not contradicted |

The new mechanism is **random-bin resampling of hidden affine gates, independent reference activation pattern, discrete small-ball on a random restriction, multiplicative permutation concentration via size-biased forcing, and sampled local subspace leverage**. The first step charges only k hidden tests and one reference-selected affine direction, not the $2^k$ possible active sets. The reference pattern is independent of the original restricted signs; the proof bounds a larger event without conditioning on actual-pattern equality. The multiplicative tail avoids a $\sqrt T$ loss in normalization and is proved directly for actual permutations. No CPW, Wang lower-bound reduction, Gaussian surface-area estimate, numerical rank or noise floor is used. This is a proved bound for the specified shallow ReLU architecture, not a priority claim that no related random-restriction or size-bias techniques exist in the literature. Exact arithmetic certificates test the discrete couplings, pivotal examples, concentration constants and finite thresholds; the general theorem rests on the proofs above, not on enumeration.
