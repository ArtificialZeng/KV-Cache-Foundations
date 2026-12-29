# Addressing Order, Phase 23 — shift-TV, flat-passband characters, and modular tensor capacity

**Regime and verdict: PARTIAL + EXACT OBSTRUCTION (the tiny-target-phase trap is closed; full integer-lattice R-Arb and full rounded R-ReLU remain open).** Let $T=2^m,m\ge16$, $1\le M\le m^3$ (in particular $M=m^2,m^3$ and fixed M), independent permutation axes, shared or axis-specific binary payloads, $d_k=2m,A=100m,p=10m+32,\Delta=T^{-4}$, $H=H_{\rm dec},H_{\rm pre},d_v=O(\operatorname{polylog}T)$, strict surplus $d_vp/(Mm)\to\infty$, randomized per-input $\varepsilon<1/10$, unrestricted $r_d=T$, payload-independent archived keys (position-only or content-dependent label keys, common bank). Base is $L_{\rm prefill}=0,L_{\rm dec}=1$; the causal lift is $C=T,J=1,L_{\rm prefill}=L_{\rm dec}=1$ with Phase 19/20's exact lattice-state and colored hybrid sparse/rounded-copy/state-probe prefill, arbitrary joint finite-word raw maps and arbitrary nonlinear writers. R-Arb means arbitrary Boolean function of the legal rounded vector, R-ReLU its constant-depth polylog-width signed/residual subclass. We distinguish **integer-aligned outputs** (or a proved functional integer-affine contrast representation after rounding) from general real-to-deterministic-nearest-grid outputs. Theorem A (§2) proves, from large shift-TV alone in the integer lattice, a uniform constant target phase and $O(pd)$ nuisance torus energy, $d=Hd_v$, eliminating the exponential target-phase weakness of naive Parseval. Theorems B/C (§3) give a torus capacity wall for common real carrier spaces and for arbitrary distinct marked spaces admitting bounded-wrap characters, with a genuine unbounded-wrap rank obstruction. Theorem D (§4–5) proves a new width wall for **arbitrary Boolean readout of all residues modulo Q**, including all within-residue carries and composite/prime-power moduli, not merely additive binary features. It covers $Q\le T^{1/2-\eta}$ for fixed $\eta>0$ under the specified polylog and key-mark ceilings. At Phase 15/20 ceilings, explicit examples for $Q\le m^4$ are $m\ge2048$ (position keys/composite Q or own-record keys/prime-power Q), $m\ge65536$ (own-record/composite), $m\ge32768$ (general content keys, $F\le4m,M=m^3$, prime-power), and $m\ge2^{22}$ for the latter with composite Q. For prime powers $Q\le T^{1/4}$ use $m\ge4096$ (position/own-record) or $65536$ (stated general content ceiling). Bounded-wrap Theorem C for wrap bound at most 4 has $m\ge8192$ or $32768$ respectively. Each $T_0=2^{m_0}$; these are conservative, enormous thresholds, not physical-context conclusions. §1 gives exact designated-query carry-window witnesses with NO modular-annihilator or Euclidean selectivity certificate, including $Q=\Theta(\sqrt T)$ with randomized per-input success. §3.3 gives physical finite-word superpolynomially small real shifts across a rounding boundary, so finite-band real Fourier transfer is not automatic. Full integer-word arbitrary Boolean/relu readout with unrestricted carries, general real-to-rounded readout, payload-dependent multiple denominators outside earlier scopes, and general dense nonuniform prefill remain open; no unrestricted both-stage matched separation or new all-query escape is claimed.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first: carries with no exact modular annihilator

### 1.1 Normalization and the precise statistical problem

In grid units write the integer-aligned orientation cube as
$$
 S_q(x)=c_q+\sum_{g=1}^{n} x_g d_{qg}\in\mathbb Z^d,\qquad x_g=(1+\omega_g)/2.
$$
Here $d_{qg}=2v_{qg}/\Delta$ in the question's signed-sum notation (or $2v_{qg}$ if v is already in grid units); the constant absorbs the negative endpoint. The integer **increment** convention allows half-integer signed contrasts as well. For target group i, if the coupled endpoints disagree on the target, its bit is $x_i$ or its complement. An arbitrary decoder of S has success at most
$$
 \frac{1+\operatorname{TV}(\mu,\mu+d_{qi})}{2},\qquad
 \mu=\operatorname{Law}\left(\sum_{g\ne i}x_g d_{qg}\right).       \tag{1}
$$
Equality for the optimal decoder follows by choosing the greater of the two conditional probabilities at each output; the priors are equal. For arbitrary real followed by nearest-grid rounding, use the two **pushforward** laws instead. Integer alignment makes rounding immaterial; we do not substitute unrounded real TV for rounded TV.

Two phase conventions must not be mixed. For increments $d_g$, the nuisance squared Fourier magnitudes contain $\cos^2(\pi\langle\xi,d_g\rangle)$ and the target factor is $\sin^2(\pi\langle\xi,d_i\rangle)$. In the signed v convention these are cosines and sines of $2\pi\langle\xi,v_g\rangle$. Thus closeness of nuisance phases is to $\mathbb Z$ for the **increments**, or to half-integers for the signed v. Closeness of $\langle\xi,v_g\rangle$ to ordinary integers is not implied by cosine squared: an exact half-integer also has squared cosine one.

### 1.2 Deterministic carry window, exact counterexample to subgroup isolation

Use $T=2^m,m\ge16$, and modulus $Q=T/4$ (a power of two). Fix one public label query, with actual target i recognized record-locally. Choose integer increments for its binary payload:
$$
 d_i=Q/2,\qquad
 d_g=Qc_g+\ell_g\quad(g\ne i),\quad c_g\ge1,\quad \ell_g\in\{0,1\}.
$$
Choose $k=\lfloor Q/8\rfloor$ nuisance rows with $\ell_g=1$ and all others $\ell_g=0$; it is enough to designate $k+1$ candidate rows publicly and discard the target if present (using $k$ or $k+1$ small terms has the same strict bounds). Include at least one nuisance of each type with $c_g=1$ (indeed all c can be one in this witness). Thus nuisance increments include Q and Q+1 and have gcd 1. The total S has remainder
$$
 S\bmod Q=(Q/2)x_i+\sum_{g\ne i}\ell_g x_g,
$$
which is below Q and determines the target bit exactly. The two conditional nuisance-sum translates have disjoint supports; TV is one. The torus character at $\xi=1/Q$ has target sine one, nuisance energy at most $(k+1)\sin^2(\pi/Q)\le (k+1)\pi^2/Q^2$. Yet **no exact character** annihilates every nuisance increment without annihilating the target: annihilation of both Q and Q+1 forces the character to be trivial. Every real scalar direction has clipped squared interference $T-1$. This defeats a putative dichotomy “Euclidean selectivity or exact modular isolator.” If the signed contrast itself must be an integer (rather than its doubled increment), multiply every increment by two and use modulus $2Q$: then signed contrasts are integral, both TV and the character calculation are unchanged, and annihilation of the nuisance increments still annihilates the target shift.

This is physical with a single uniform head and two coordinates, not just an abstract subset sum. Let the unrounded coordinates in grid units be
$$
 x=S,\qquad y=S/Q-(Q-1)/(2Q).
$$
Raw local words multiply each S contribution by T (and $T/Q$ respectively), with the known offset at one row. Since $2Q\mid T$, every raw word lies on the common grid. Choose $c_g=1$ so all magnitudes including the offset are within $O(T^2\Delta)$, far inside p bits and the ordinary range. The rounded y equals $\lfloor S/Q\rfloor$ with no ties; hence an affine classifier on the rounded pair compares $R(x)-Q R(y)$ to $Q/2-1/2$. The unrounded pair is collinear. Even the **rounded integer-affine pair** in this no-overflow example has nuisance vectors $(Q,1)$ and $(Q+1,1)$, determinant $-1$, generating $\mathbb Z^2$; its target vector $(Q/2,0)$ is in their span. Therefore no additive residue character on the entire rounded pair isolates the target. This is strictly beyond the exact additive isolation of Phase 22. Padding unused value coordinates to surplus width has no effect.

For the pure **integer-aligned** R-Arb test, one can simply output $2S$ on the grid and decode the corresponding residue window; signed contrasts are then integers. An aligned two-coordinate affine R-ReLU variant can additionally store the exact high-part sum $2\sum_{g\ne i} c_gx_g$ as its second output (rather than obtain it by rounding a fractional quotient). Its subtraction exposes the low part directly; this variant DOES have a real selective direction on the two-coordinate carrier, unlike the unrounded collinear pair above. It is a useful distinction between the integer and real-to-rounded settings. The encoding is specialized to the one public label query, not an all-label inverse lookup. No input-dependent choice of query, no outside oracle, no position fixed for the target.

### 1.3 A square-root-scale carry window, with per-input randomized success

Take the power of two $Q=2^{\lceil m/2\rceil+5}$; $2Q\mid T$ for $m\ge16$ and $Q\ge32\sqrt T$. For a single designated query, use $d_i=Q/2$ and all nuisance $d_g=Qc_g+1$ with $c_g\in\{1,2\}$, both represented (one may use a public position parity, since T is large). Thus every nuisance is nonzero modulo Q and gcd 1. Choose the public integer offset $s_0=Q/4-\lfloor(T-1)/2\rfloor$. In each nuisance record use its bit xor an independent public fair mask, and use the target bit without a mask. For every fixed input, the nuisance low sum L has binomial $(T-1,1/2)$ law. If $|L-\lfloor(T-1)/2\rfloor|<Q/8$, the remainder of $s_0+S$ lies in $(Q/8,3Q/8)$ or $(5Q/8,7Q/8)$ according to the target. Otherwise fail safely. Chebyshev gives error at most
$$
 \frac{(T-1)/4}{(Q/8-1/2)^2}\le\frac{64 T}{Q^2}\le1/16.
$$
The same two-coordinate physical floor construction as §1.2 (now with s0 included) implements this at constant depth, even affine. It works with negative S because the exact floor identity holds for every integer. Uniform weights, grid values, polynomial magnitude; record-local masks and label test. On uniform independent orientations it implies TV at least $7/8$. At $\xi=1/Q$ the target phase is $1/2$, and the nuisance energy $\le T\pi^2/Q^2$ is tiny, despite **every nuisance residue being nonzero**. This is why exact-zero pruning of a Fourier character cannot in general eliminate its $Q^2$ cost when Q itself grows: around the square-root scale, a large target can be hidden among T individually nonzero but collectively small phases. This is a barrier to a proof mechanism, not a demonstrated all-query capacity threshold.

The entire small-word R-Arb/full R-ReLU question cannot be settled by declaring such residues irrelevant. Nor does a working one-query radix construction establish a multi-axis lookup. In a single common rounded transcript, the elementary entropy argument in Phase 22 §1.4 still requires at least $T(1-h_2(\varepsilon))$ bits for shared payloads and $MT(1-h_2(\varepsilon))$ for independent axis payloads. The new wall below instead treats unrestricted distinct full-rank responses.

## 2. Theorem A — large shift-TV implies a LARGE target phase

Naive Parseval of the difference gives only a product bound. We prove the missing improvement without assuming Gaussian inputs, inverse Littlewood–Offord estimates, or a noise margin. The proof works for ANY probability measure on a finite abelian group before specialization to subset sums.

### 2.1 An elementary flat-passband kernel

Write $\|t\|_{\mathbb R/\mathbb Z}$ for circle distance. For $0<\tau\le1/8$, take the continuous periodic trapezoid $\phi_\tau(t)$ equal to 1 for $\|t\|\le\tau$, equal to 0 for $\|t\|\ge3\tau$, and linear in between. It lies in [0,1], has integral $4\tau$, derivative L1 norm 2, and its distributional second derivative has total variation $2/\tau$ (four slope jumps of size $1/(2\tau)$). Its Fourier coefficients k_j are absolutely summable by twice integrating by parts at the corners. The ordinary Fourier series equals the function: the Fejér means are convolution with the nonnegative kernel $F_N=N^{-1}|\sum_{j=0}^{N-1}e^{2\pi ijt}|^2$, of integral 1 by geometric-sum orthogonality; off any fixed neighborhood of 0 its mass tends to zero by the geometric-sum bound. Uniform continuity therefore gives uniform convergence of the means, and absolute summability makes them converge to the ordinary series too. This supplies the needed Fourier identity without a black box.

Crucially the derivative of this **signed** convolution has small L1 norm. For $g(t)=(1-e^{2\pi it})\phi_\tau(t)$, on the support $|1-e^{2\pi it}|\le6\pi\tau<24\tau$, whence $\|g\|_1\le96\tau^2$. By product differentiation including the slope jumps,
$$
 \|g''\|_{\rm TV}\le64(4\tau)+2\cdot8\cdot2+24\tau(2/\tau)\le112
$$
using $3<\pi<4$. Consequently its Fourier coefficients satisfy $|\hat g_j|\le\min(96\tau^2,4/j^2)$ for $j\ne0$ and the first bound for j=0. With $J=\lceil1/\tau\rceil$, sum the first bound over $|j|\le J$ (at most $192\tau+288\tau^2\le228\tau$), and sum the second over the remainder (at most $8/J\le8\tau$). Since $\hat g_j=k_j-k_{j-1}$,
$$
 \sum_j |k_j-k_{j-1}|\le236\tau<256\tau.                        \tag{2}
$$
These constants are deliberately weak. The flat interval at value ONE, not just a smooth low-pass filter near 1, is the essential device. We use signed measures only inside the proof, never dithering or changing the architecture.

### 2.2 Exact finite-group translation argument

Let $\mathcal G$ be a finite product of cyclic groups, size N, with shift a and probability $\mu$. For each character $\xi$, write $\hat\mu(\xi)=\sum_x\mu(x)e^{2\pi i\langle\xi,x\rangle}$. Finite Parseval in this normalization is $\sum_x|f(x)|^2=N^{-1}\sum_\xi|\hat f(\xi)|^2$ by the geometric sums $\sum_\xi e^{2\pi i\langle\xi,x-y\rangle}=N\,\mathbf1[x=y]$.

Assume $\operatorname{TV}(\mu,\mu+a)\ge\delta>0$ ($\delta\le1$). Set $\tau=\delta/512$. On the group form the signed real measure $K=\sum_j k_j\,\delta_{ja}$ (coincident shifts add). Its Fourier multiplier is $\phi_\tau(\langle\xi,a\rangle)$; symmetry of the coefficients removes sign convention issues. Equation (2) shows $\|K-K(\cdot-a)\|_1<256\tau=\delta/2$. If every frequency with $\|\langle\xi,a\rangle\|>\tau$ satisfied $|\hat\mu(\xi)|\le\delta/(4\sqrt N)$, the **exact flat passband** and Parseval/Cauchy–Schwarz imply
$$
 \|\mu-\mu*K\|_1\le
 \left(\sum_\xi |\hat\mu(\xi)|^2|1-\phi_\tau(\langle\xi,a\rangle)|^2\right)^{1/2}
 \le \delta/4.
$$
Convolution of $\mu$ with $K-K(\cdot-a)$ has L1 norm at most that of the latter because $\|\mu\|_1=1$. Triangle inequality gives
$$
 2\delta\le\|\mu-\mu(\cdot-a)\|_1
 \le 2(\delta/4)+\delta/2=\delta,
$$
impossible. Thus **Theorem A** gives a character satisfying simultaneously
$$
 \boxed{\quad
 \|\langle\xi,a\rangle\|_{\mathbb R/\mathbb Z}>\delta/512,\qquad
 |\hat\mu(\xi)|>\delta/(4\sqrt N).\quad}                         \tag{3}
$$
No target phase loss depending on the dimension, number of bits, or support size. This is a deterministic finite-group statement for any measure, with exact constants.

### 2.3 Specialization to bounded integer subset sums

Use (1), with $n\le T$ and $|d_{g,r}|\le 2^{p+1}$ (the question's signed integer contrasts are a special case, and legal aligned words also give this bound for the binary increments). Embed the relevant support and its shift in $(\mathbb Z/P)^d$ with $P=2^{p+m+4}$; no wrap collisions since each coordinate union has length less than P. TV is unchanged. Independence gives
$$
 |\hat\mu(\xi)|^2=\prod_{g\ne i}\cos^2(\pi\langle\xi,d_g\rangle).
$$
By $1-x\le e^{-x}$ and $\sin(\pi t)\ge2t$ for $0\le t\le1/2$,
$$
 \boxed{\quad
 |\sin(\pi\langle\xi,d_i\rangle)|>\delta/256,\qquad
 \sum_{g\ne i}\sin^2(\pi\langle\xi,d_g\rangle)
 <\ln(16P^d/\delta^2).\quad}                                   \tag{4}
$$
In particular the sum of squared distances of increment phases to integers is at most one quarter of this log. The bound is $O(d(p+m)+\log1/\delta)$; in the stipulated p scale this is $O(pd+\log1/\delta)$. This closes the proposed **tiny target phase trap** unconditionally in the integer lattice. A mere statement that the target sine is nonzero at a good Fourier ordinate would not suffice for this conclusion. Conversely if the target sine is at least t and the noise sine-squared sum is at most 1/2, the product of the squared cosines is at least $1-\sum\sin^2\ge1/2$ (multiply factors by induction); taking a character expectation in the translation difference gives TV at least $t/\sqrt2$. For general larger energy this sufficiency need not hold; even one zero cosine destroys a chosen product.

For the architectural reduction with payload-independent keys, the unnormalized group numerator differences belong to fixed marked real spaces of dimension $s_0$, and the fixed positive query/head denominators divide their corresponding coordinate blocks. Thus any character phase is a real query-dependent direction on the actual numerator carrier. Equation (4) is not by itself Euclidean dominance of that direction; integers may be arbitrarily large and cancel only on the circle.

## 3. What torus characters do and do not give for allocation

### 3.1 Theorem B — common-carrier torus capacity without exact residues

First take a single common coefficient collection $w_g\in\mathbb Z^s$, $g=1,\ldots,n$, entries bounded by B. Suppose a set I of target indices each has a (possibly different real) character with target sine at least $t>0$ and total nuisance sine-squared energy at most L. Retain each group independently at rate $\rho=1/[8(1+L)]$. Conditional on its target retained, the retained nuisance energy has mean at most $1/8$, so with probability at least $3/4$ it is at most $1/2$. On that event the converse estimate after (4) applied to the retained subset sum gives target TV at least $t/\sqrt2$. Thus its Bayes error is at most $(1-t/\sqrt2)/2$; no assumption of actual modular isolation. Binary entropy curvature gives mutual information with the retained observation at least
$$
 1-h_2((1-t/\sqrt2)/2)\ \ge\ t^2/(4\ln2)> t^2/4.
$$
This follows from $H(X|S)\le h_2(e_{\rm Bayes})$ by the error-bit argument and twice differentiating binary entropy, or its integrated curvature bound. For independent retained bits, $\sum_{i\in J} I(X_i;S_J)\le H(S_J)$: conditional entropy subadditivity and $H(X_J)=|J|$ prove it. The sum S_J has at most $(2nB+1)^s$ possible integer words. Average over retention J. This yields the necessary **Theorem B**
$$
 \boxed{|I|\le 64(1+L)s\log_2(2nB+1)/t^2.}                    \tag{5}
$$
In particular polylogarithmic nuisance energy and integer dimension in a common bounded collection cannot give a separate almost-isolating torus character for all T targets. This is not the assumption that every query has only one possible Fourier frequency.

It also settles the **common real carrier** variant of the abstract torus problem. Fix a realization of all augmented data. Stack each group's actual normalized integer increment over all queries/heads/coordinates into one integer vector. If these stacked vectors lie in a common real subspace of dimension s, choose s coordinate projections injective on it (a nonzero basis minor); their projected coefficient vectors w_g are integer and bounded by the same B. Every query-coordinate block, and every proposed character, pulls back to a real linear direction on the w_g, reduced modulo integers if necessary. No rational basis is needed. Apply (5), selecting one witnessing query per distinct targeted group. A positive fraction of good queries across n groups entails that fraction of distinct groups because each group carries exactly Mb true queries. The same statement holds if all unnormalized carriers share a common real space, with a single orientation-independent normalization applied rowwise across all groups (even if denominators depend on the whole label array). Thus it covers common spaces or a low-dimensional common span, **not** arbitrary distinct spaces whose sum can have dimension n times the local dimension. It is a common-carrier theorem, not a general rank cap imposed on the architecture.

### 3.2 Bounded-wrap Theorem C for arbitrary distinct marked spaces

Here is a precise extension that treats the nonlinearity of the torus locally. Suppose a certificate from (3) has a real representative with
$$
 \theta_{qg}=\langle\xi_q,d_{qg}\rangle=a_q^\top u_g(q),
 \qquad |\theta_{qg}|\le W \quad\text{for all g},               \tag{6}
$$
for integer W≥1. This is an additional **wrap-budget** hypothesis, not implied by finite p or by Theorem A. Integer changes of the representative are allowed whenever (6) holds. Use the real polynomial
$$
 F_W(z)=\prod_{j=-W}^W(z-j),\qquad r=2W+1.
$$
For $|z|\le W$, choosing the nearest integer yields
$$
 |F_W(z)|\le(2W)^{2W}\|z\|_{\mathbb R/\mathbb Z}.
$$
If $\|z\|\ge\tau$ all other factors (except the chosen nearest one) have magnitude at least $1/2$, so $|F_W(z)|\ge\tau\,2^{-2W}$. For target phase distance at least $\tau$, nuisance phase-distance energy at most $L$, these imply **unclipped real** dominance after lifting:
$$
 \sum_{g\ne i}|F_W(\theta_{qg})/F_W(\theta_{qi})|^2
 \le L'=(4W)^{4W} L/\tau^2.                                   \tag{7}
$$
Put $u'_g(q)=\bigoplus_{\ell=1}^r u_g(q)^{\otimes\ell}$ (constant term of $F_W$ is zero). For each proposed key mark, these lie in a fixed real linear image of the corresponding tensor powers of the original local space, dimension at most $s'_0=r s_0^r$, and the direction dimension is $h'=r h^r$. This follows by applying coordinate evaluation to each tensor copy, with the actual vector repeated; no new mark is needed. The lifted direction uses the polynomial coefficients times $a_q^{\otimes\ell}$, common across groups. Theorem A supplied a character; (6) allows only finitely many roots to be needed for its lift. No rounding, rationality or numerical truncation of the integer parts is used.

For the architectural probability reduction use precisely the eligible experiment of §4.1 below (each target bit differs with probability $>.99$, per-input error after eligibility $\le(8/5)\varepsilon$). The shifted TV averaged with the target-disagreement indicator exceeds .67 by (1); hence the fraction of such queries with TV≥1/4 is greater than .42 in expectation. Take $\tau=1/2048$, $L=L_*=d(p+m+4)+8$ from (3)–(4), enlarging the allowed distance-energy. If (6) is available with this certificate on all but at most 1/8 of queries on average (before orientations), lifted good fraction exceeds $.42-1/8=.295$. Thus with probability $>.295-1/8>1/8$ at least 1/8 of queries are good. This is an average hypothesis over the eligible experiment, not a uniform conditional law after a label-dependent mark.

Use Phase 19 tensor-allocation count on unclipped dominance, without graph pruning: $\alpha=1/16$, $a=\lceil Mb/16\rceil$, $k=\lfloor n/16\rfloor$ groups with at least a good selected slots each. Condition only on unordered label sets in the fixed masks; there are $\ge(k/(16e))^{ka}$ equally likely allocations. Tensor products of all selected entries lie in a fixed real image of dimension at most $(s'_0h')^{ka}$. Their squared norm is bounded by $(1+L')^{ka}$ times the true allocation coordinate squared using (7). Summing projection leverage and union-counting groups, masks, and marks as in Phase 19 gives probability at most
$$
 \binom nk 2^{k(Mb+w)}
 [16e(1+L')s'_0h'/k]^{ka}.
$$
With $n\ge n_{\min}\ge32$, $k\ge n_{\min}/32,\ n/k\le32$, the necessary width law is
$$
 \boxed{s'_0h'\ge
 \frac{n_{\min}}{4096e(1+L')}(32e)^{-1/a}2^{-(Mb+w)/a}.}         \tag{8}
$$
For polylog resources, $w/(Mb)=O(1)$ or $o(m)$, it excludes the wrap-budget class whenever $W=o(m/\log m)$, since $\log(s'_0h'(1+L'))=O(W\log m+W\log(W+1))=o(m)$ whereas $n_{\min}=T/\operatorname{polylog}T$. Distinct spaces, marked local banks, arbitrary query directions, checkpoint-free coupling and unrestricted receiving rank are all allowed. This applies to arbitrary Boolean readout, not only ReLU, because the reduction is from (1). **It is not an unconditional integer-lattice capacity law**: (3) bounds wrapped energy, NOT the real magnitude in (6).

### 3.3 Exact obstructions to removing the wrap budget or replacing real rounding by lattice characters

**Rank explosion, even finite integer arrays.** Let P=T+1 odd, rows $q=1,\ldots,T$ and local rank-one space spanned by the array q. Its choices $v_a(q)=a q$ for $a=1,\ldots,T/2$ are integers bounded by $T^2$. The same frequency $1/P$ gives transformed vectors $\sin(2\pi a q/P)$. These $T/2$ vectors are mutually orthogonal of squared norm $P/2$: include row 0 (zero), use the cosine product formula, and sum roots of unity; $a\pm b$ is nonzero modulo P except the equal-index difference. This yields rank $T/2$ from local dimension 1. Thus no fixed polynomial-in-(local dimension, log T) linear carrier for the **whole** periodic transform can exist, even with bounded integer words. A sine expansion must pay something for wrap number or exploit the special isolation certificates, rather than blindly invoking the Phase 21 finite-degree lift. Orthogonality is not an all-query torus-dominance assignment: the individual sine vectors here are not sparse isolated target vectors.

For real (not necessarily grid-aligned) increments, permitting arbitrarily high continuous frequencies is itself not a certificate of rounded accuracy. A simple abstract example has $d_g=2^{-Lg}$ with $L\ge4$ (same common coefficient collection for all queries). For any wanted target i take $\xi=2^{Li-1}$: earlier phases are integers, target phase $1/2$, later squared distances sum at most $\frac14\sum_{r\ge1}2^{-2Lr}$; tiny nuisance energy for EVERY target. Yet all subset sums lie below $1/4$ when scaled in grid units, so nearest-integer output is identically zero and all rounded shift-TVs vanish. This uses exponentially small reals and exponentially high frequencies; it is a countermodel to an unqualified real **character criterion**, NOT a physical finite-word lookup escape or an integer-lattice witness. Its frequencies are not allowed to silently stand in for ordinary integer-lattice frequencies in Theorem A.

**Physical finite-word real-to-rounding obstruction.** Arbitrarily fine effective scales can also arise within the allowed causal architecture without storing exponentially tiny words. Use $m+1$ affected rows with keys j in one coordinate, $j=0,\ldots,m$, and an identical-score partner for each. Complete the bank by pairs with zero score. Store raw or archived baseline values $0,\Delta$ in every equal-score pair. In one of each affected pair add $z\Delta(-1)^{m-j}\binom mj$ where z is a single source bit copied during acyclic prefill to these public later rows (certified point-copy, arbitrary writer); this is a polylog affected cluster. Take actual query coefficient $\Delta$ in that coordinate, so per-j score increment $\alpha=\Delta/\sqrt{2m}>0$. All keys, q and values are finite grid or integer words under p, score bound trivial, binomial coefficients ≤T. The exact output is
$$
 \Delta/2+z\Delta\,(e^\alpha-1)^m/Z.
$$
This follows from the ordinary binomial identity; the baseline mean is exactly $\Delta/2$ because scores in each pair agree. Since $Z\ge T$ and $0<e^\alpha-1\le2\Delta$, the displacement in grid units is positive and $\le(2\Delta)^m/T=T^{-4m}$. Nearest-grid output is exactly the bit regardless of how small this shift is. For every fixed C, all continuous frequencies $|\xi|\le T^C$ in grid units see difference in characteristic means at most $4\pi T^{C-4m}$, by $|e^{iu}-e^{iv}|\le|u-v|$. Here integer-aligned full-word data would have permitted a band of polynomial size in T; rounded real data may require genuinely much higher frequencies. This is an actual finite-word **one-bit** and causal-copy witness, not an all-axis construction. In the b=1 record-local single-row grid model, a nonzero individual value contrast has a polynomial floor after positive attention; we do not assert this superpolynomial cluster cancellation there. The causal architecture being studied does allow it.

One can see the general analytic difficulty directly. For one real scalar X in grid units, away from half-grid ties,
$$
 e^{2\pi i \xi R(X)}
 =e^{2\pi i\xi X}\,g_\xi(X),\quad
 g_\xi(t)=e^{-2\pi i\xi t}\quad(-1/2<t<1/2),
$$
periodically extended. Its kth Fourier coefficient is $\sin(\pi(\xi+k))/[\pi(\xi+k)]$ (continuous extension at zero). Fejér summation converges at continuity points by the approximate identity argument in §2, so for a fixed finite-support, tie-free X the rounded characteristic mean is the limit of the sums of those coefficients times $E e^{2\pi i(\xi+k)X}$ with Fejér weights. In multiple dimensions use their product. At ties the Fejér limit is the average of the two boundary values, not necessarily the prescribed tie choice; exact tie mass must be accounted for. Generic coefficients have only $1/|k|$ decay, not absolute summability, and the preceding physical example refutes a uniform bounded-band transfer. The rounded laws themselves always permit finite Fourier analysis on their finite output alphabet, but their characteristic functions do not factor as the product of cosines of unrounded group contrasts. No lattice inverse theorem has been transferred by ignoring this alias/tie issue.

## 4. Theorem D — arbitrary Boolean decode modulo composite or prime-power Q

We next use the discreteness of a **bounded modulus**, not bounded wrap number. This removes the binary-additivity hypothesis of Phase 22 for complete residue words. It treats all carries within those words.

### 4.1 Exact models, hard distribution, and marked carriers

For some common integer $Q\ge2$, the decoder is an arbitrary Boolean function of all the integer-aligned observation coordinates modulo Q, with any public query parameters. Coordinates may also use smaller moduli dividing Q (these features are functions of the complete Q-residue vector). The Q-residue word includes every bit of the residue, arbitrary digit extraction, arbitrary carries, arbitrary nonlinear functions and arbitrary residue-window tests. There is NO assumption that those bits themselves are additive. It also covers full R-Arb/R-ReLU if, on the fixed orientation cubes, each coordinate's attained aligned words lie in an interval of length strictly less than Q (or otherwise reduction is injective there and all observations are captured by the residue). It does not say that the full p-bit range is representable by a sub-polynomial modulus. If selected high-bit residue features rely on exact divisibility of all increments, division can be included as a query-coordinate scaling, as in Phase 22; low-bit carries into higher words are not presumed additive.

For actual physical attention use payload-independent keys and exact integer increments of the aligned observation on the orientation cube. Its query/head normalization $1/(\Delta Z_{qh})$ may depend arbitrarily on the labels but is fixed over orientations. The unnormalized group numerator contrast vector over all q and head/coordinate r is $u_g$, in its marked local real subspace with
$$
 s_0=R_*d_v,\quad h=Hd_v=d,\quad
 w=0\ (\text{position-only}),\quad
 w=b d_kp\ (\text{own-record content keys}),\quad
 w=R_*d_kp\ (\text{general content keys}).
$$
This is also a functional theorem for rounded observations known exactly, on all allowed orientations, to have such an integer-affine form with that carrier (e.g., Phase 22 §1.4's rounded physical integer kernel). We do not assume general nearest-grid rounding preserves addition. The modular theorem is about arbitrary nonlinear processing of residue words of an additive integer carrier, not arbitrary processing of a nonadditive rounded word. Arbitrary real archive values are allowed if the required integer increments are actually established. Integer baseline may have any residue; it changes neither conditional TV nor coefficients. Payload-dependent denominators require a separate proof of a functional residue-affine representation and are not covered just by finite p.

For base set b=1, n=T, $R_*=1$, $n_{\min}=T$. For the causal lift use Phase 20 §2 exactly: F public raw references or exact lattice state-probe endpoints including self. Form contiguous b-record analysis blocks **before** conflict coloring. For states with public lattice coefficient bit bound $p_b$ and rank r choose $b\mid T$ a power of two with $b\ge2^{16}B_0$, $B_0=r d_v(p+p_b+\log_2b+2)$ the exact increment-alphabet bound. In pure copy b=1. Conditional on the full labels, sample two endpoint payload strings in each increment fiber using the Phase 17/18 complementary coupling; their two marginal laws are uniform in that fiber and expected disagreement fraction exceeds .99. This follows by coupling each fiber law to a uniform cube using sequential maximal couplings, binary entropy curvature and Cauchy–Schwarz, costing at most $\sqrt{bD_F\ln2/2}$ mismatches, then using complementary cube draws and averaging $D_F\le B_0$ in expectation. Orient the pairs by independent fair bits. All completed selected increments are preserved for either orientation.

Each group's conservative influence set contains all writers referencing a raw record or a state endpoint in that block. Total incidence ≤TF; delete groups larger than $8bF$, greedily color with $q_0=8bF(F-1)+1$, restrict to a promised prefix of at least 7/8 of complete groups and discard classes smaller than $T/(8bq_0)$. At least 5/8 of groups remain eligible. Choose seed weighted by eligible fraction, then class proportional to its group count, as in Phase 20. Conditional ON this public selection and outside raw records, the label axes in the class are independent uniform residual bijections, on their respective missing label sets. Within the class influence clusters are disjoint, and exact increment preservation means any state endpoint depends on at most one selected orientation. Thus arbitrary nonlinear writers give two alternative archive values per affected row, at most
$$
 R_*=8bF,\qquad n\ge n_{\min}=T/(8bq_0)
$$
groups in the selected class. This is not a low-rank-weights assumption; it is Phase 20's exact functional interface (bounded sparse raw references plus bounded state endpoints). Arbitrary dense full-cross-cut-rank prefill remains outside it.

After the label-dependent coupling all orientations are strictly independent fair. Flipping the target orientation preserves the marginal input law; eligibility weights the seed only by positions and preserves label distribution as above. Each branch has average error in the eligible experiment at most $(8/5)\varepsilon$, and the probability of coupled endpoints differing on the target exceeds .99. Therefore from (1), with $\delta_q$ the residue-shift TV conditional on labels and augmentation,
$$
 \mathbb E[\delta_q\,\mathbf1_{\text{target endpoints differ}}]
 > .99-2(8/5)\varepsilon>.67 .
$$
In particular the mean fraction of queries whose endpoints differ and $\delta_q\ge1/4$ is greater than .42. For the axis-specific task the shared-bit restriction suffices. For the uniform-query average version the same proof uses its overall error bound. No uniform correctness conditional on the augmentation is assumed, and in allocation counting we will NOT condition on the label-dependent endpoint strings or increments.

### 4.2 Fourier pruning on residue words — arbitrary carries inside Q

Work on the group $(\mathbb Z/Q)^d$. For a good target (as just defined), its two residue laws are translates by $d_{qi}$ even if the integer lift is much larger than Q. Parseval yields
$$
 \sum_\xi 4\sin^2(\pi\langle\xi,d_{qi}\rangle)
              \prod_{g\ne i}\cos^2(\pi\langle\xi,d_{qg}\rangle)\ge4\delta_q^2.
$$
Indeed L1 squared of the probability difference is $4\delta_q^2$ and is at most group size times squared L2 norm, which is the displayed sum. Hence there is a character $\ell_q/Q$, $\ell_q\in\{0,\ldots,Q-1\}^d$, with
$$
 \ell_q^\top d_{qi}\not\equiv0\pmod Q,\qquad
 \sum_{g\ne i}\sin^2(\pi\ell_q^\top d_{qg}/Q)
 \le \ln(16 Q^d).
$$
The second follows by bounding the product by the exponential of minus the energy and $\delta_q\ge1/4$. Any nonzero residue costs at least $4/Q^2$ in this sum (concavity of sine and distance at least $1/Q$ to the nearest integer). Therefore at most
$$
 K_0=Q^2(d\lceil\log_2Q\rceil+4)                               \tag{9}
$$
nuisance groups have nonzero residue under this character. We intentionally loosen the natural factor 1/4 and replace ln by log2. No claim about the individual bits of the Q-residue observation is needed; arbitrary Boolean Bayes decoding led to the shift-TV directly. Theorem A could additionally impose constant target phase, but for this discrete pruning nonzero suffices.

Let $K$ be the number of distinct prime factors of Q. A nonzero target residue must have a prime-power factor $P_*^{\,r_*}\mid Q$ for which its integer coefficient has valuation $e_q<r_*$. Later divide by $P_*^{e_q}$, not by Q, to obtain an integer target entry nonzero in the field $\mathbb F_{P_*}$. We do not pretend Z/Q is a field, or that products of nonzero residues modulo a composite Q cannot vanish. This is why the common-prime selection below is necessary.

### 4.3 Random retention eliminates modular interference, not orientation information

Choose group-retention flags independently of labels, alternative data and orientations, at rate $\rho=1/(16K_0)$. For every good query choose its witness in §4.2 before retention; existence is enough and one can use the first in a fixed character order. Conditional on its target retained, all its ≤K0 bad nuisance groups are absent with probability at least $1-K_0\rho=15/16$ by the union bound. Thus the retained target has exact modular isolation on the retained groups, not merely small torus energy. This is a proof-side restriction of the **allocation** columns; we do not claim the decoder retains its original accuracy after dropping those actual inputs.

Let $n'$ be the retained count, $n_0=n\rho$, $Y$ the number of isolated good retained queries divided by Mb. Then $0\le Y\le n'$ and $\mathbb E[Y/n_0]>(15/16)(.42)=.39375$. Conditional on the public class, $n'$ is binomial, even though the choice of witnesses can depend on all data. For the band $n'\in[n_0/2,2n_0]$, Chebyshev gives outside probability ≤4/$n_0$, Cauchy–Schwarz gives
$$
 \mathbb E[(n'/n_0)\mathbf1_{\rm outside}]\le4/n_0+2/n_0=6/n_0.
$$
Thus for $n_{0,\min}=n_{\min}/(16K_0)\ge128$, the event of being in the band and $Y\ge n'/16$ has probability at least
$$
 \bigl(.39375-6/128-1/16\bigr)/2>1/8.                          \tag{10}
$$
This avoids a second $Q^2$ loss that would occur by applying a graph-pruning count to the original n groups and then paying for their sparse choice. Retained flags are independent of the label bank, so after fixing them the residual permutation law for allocation is still the original one on the fixed slots of the class. No conditioning on favorable character selection or retained success.

### 4.4 Integer tensor allocation, now over any chosen prime

On the event in (10), assign one prime divisor of Q to each isolated good query as in §4.2. Some COMMON prime has at least $1/(16K)$ of retained target slots good for it. Put $\alpha=1/(32K)$, $a=\lceil\alpha M b\rceil$, $k=\lfloor\alpha n'\rfloor$. At least $\alpha n'$ groups have a or more such good slots; choose k groups and exactly a slots in each. For $n_{0,\min}\ge128K$, $k\ge n_{0,\min}/(128K)$ and $n'/k\le64K$.

For each selected query q of that prime P*, define the integer contrast over each retained group
$$
 c_g(q)=\ell_q^\top d_{qg}/P_*^{e_q}.
$$
It is integer: the target was divided by precisely its P*-valuation, while all other retained groups are divisible by Q. The target is nonzero modulo P*, all others zero modulo P*. These $c_g$ are one common real direction per q on the same u_g carrier, absorbing the denominator, grid and prime-power scaling. Thus no extra local dimension or integer-basis assumption is imposed.

Fix the prime, groups, masks (a slots each) and proposed key marks, and condition only on the unordered per-axis selected label sets. If $N_j$ slots are chosen in axis j and $n_{gj}$ in each group g, the number of uniformly distributed group allocations is
$$
 |\mathcal F|=\prod_j N_j!/\prod_g n_{gj}!
 \ge(ka/(e M b))^{ka}.
$$
As in Phase 22, the integer vector of coordinate products
$$
 Y_\phi=\prod_{q\ {\rm selected}} c_{\phi(q)}(q)
$$
lies in a fixed real linear image of dimension at most $(s_0h)^{ka}$ obtained by tensor evaluation (a copies of each local subspace and one direction space per query). At the actual allocation its entry is a product of nonzero field elements, hence nonzero modulo the COMMON prime P*. Every other allocation has at least one zero factor modulo P*. Every certifiable allocation yields an integer vector in the image with its own distinct nonzero coordinate modulo P*. A square minor formed by these vectors and their indicated coordinates is diagonal with nonzero diagonal modulo P*, hence has nonzero integer determinant and full real rank. Thus the number of certifiable allocations is at most the image dimension. The field argument is exact even when the original numerator spaces contain irrational coordinates or the denominator weights depend on all labels.

Union over K choices of prime, group subsets, masks and mark tuples; this time use the sharper mask count $\binom{Mb}{a}^k$ rather than $2^{kMb}$ (important when K grows). We obtain
$$
 \Pr(\text{event in (10)}\mid n',\text{public class/flags/outside})
 \le K\binom{n'}k\binom{Mb}{a}^k 2^{wk}
         [e M b\,s_0h/(ka)]^{ka}.                              \tag{11}
$$
The expression bounds **existence** of the requisite good profile; the event can depend on the actual labels and augmentation, which are not conditioned on. Using $\binom nk\le(en/k)^k$, $\binom{Mb}a\le(eMb/a)^a$, the per-slot upper base apart from the outside factor K is at most
$$
 e^2(Mb/a)^2 \frac{s_0h}{k}(en'/k)^{1/a}2^{w/a}
 \le 2^{21}K^3\frac{s_0h}{n_{0,\min}}(256K)^{1/a}2^{w/a}.
$$
If this were below $1/(16K)$, (11) would be below 1/8 for every fixed public selection in the band, contradicting (10). We have proved the necessary **Theorem D**:
$$
 \boxed{\displaystyle
 s_0\ge\frac{n_{0,\min}}{2^{25}K^4 h}
        (256K)^{-1/a}2^{-w/a},\quad
 n_{0,\min}=\frac{n_{\min}}{16K_0},\
 a=\left\lceil\frac{Mb}{32K}\right\rceil.}                      \tag{12}
$$
No Euclidean selectivity, exact linearity of LSBs, locality of labels after checkpoint conditioning, or direct-sum assumption on axes. The alphabet is the integer observation **modulo Q**; arbitrary Boolean use of all its bits is allowed.

### 4.5 Scaling and honest limitation

For prime powers K=1 even when Q grows. For arbitrary composite $Q\le T^c$ with fixed c, $K=o(m)$: the product of K distinct primes is at least $K!$, whose last $\lfloor K/2\rfloor$ factors are at least $K/2$; for $K\ge\eta m$ any fixed $\eta>0$ this eventually contradicts $\log_2 Q\le cm$. Therefore, if $Q\le T^{1/2-\eta}$ and all other resources polylog with $w/(Mb)=O(1)$ (including w=0 at fixed M), then
$$
 n_{0,\min}\ge T^{2\eta}/\operatorname{polylog}T,\quad
 2^{w/a}\le 2^{32K w/(Mb)}=T^{o(1)},\quad
 (256K)^{1/a}\le256K.
$$
The RHS of (12) is $T^{2\eta-o(1)}$ and contradicts polylog width. Thus the law goes beyond a constant or polylog modulus, and includes arbitrary Boolean processing of up to almost $m/2$ low binary bits per coordinate (or similarly sized prime/composite residues). Distinct queries may use different divisors of a common Q; only that common Q costs (9). The same proof with a public upper bound on Q and a common candidate set of primes works for variable Q, but K must then charge the size of that prime set.

The square-root-scale carry witness §1.3 shows the exact-zero pruning mechanism's failure at the boundary: every nuisance residue is nonzero even at large TV. It is not a lower bound on possible proof techniques. One cannot deduce full-word R-Arb from small residues: for example a target shift by a multiple of Q is invisible modulo Q, even if its full-word shift-TV is one. Taking the full p-bit alphabet as Q makes $K_0\gg T$, so (12) has no nonvacuity. Nor does applying to each low chunk separately handle a Boolean function of the whole word with carries into high chunks. The flat-passband theorem solves the target-phase loss but not this exact-zero conversion at large moduli.

## 5. Explicit constants and causal compatibility

Use the same Phase 20/22 ceilings $F,H\le8m^7,d_v\le5m^5,r_{\rm state}\le m^2,p_b\le p$, $M\le m^3$. At $m\ge512$ take $b=2^{\lceil\log_2(2^{24}m^9)\rceil}\le2^{25}m^9$ for smooth states, b=1 for pure sparse; then $p,p_b\le11m,\ \log_2b+2\le m,\ B_0\le115m^8$ so exact complementary coupling applies. In all covered classes,
$$
 R_*\le2^{31}m^{16},\ q_0\le2^{35}m^{23},\
 n_{\min}\ge T/(2^{63}m^{32}),\quad s_0\le2^{35}m^{21},\
 h=d\le2^6m^{12}.
$$
For the content-key mark ratios, own-record keys at $M=m^2,m^3$ have $w/(Mb)\le24$; general payload-independent keys with $F\le4m,M=m^3$ have $w/(Mb)\le8F d_kp/M\le768$. Larger general content key charges are not silently removed. Fixed M position keys need no entropy mark; arbitrary fixed-M content keys are not excluded, consistent with earlier positives.

**Modular theorem, Q≤m⁴.** For $m\ge512$, $\lceil\log_2Q\rceil\le4\log_2m+1\le m$. Thus $K_0\le2^7m^{21}$, $n_{0,\min}\ge T/(2^{74}m^{53})$. The quantity which must be at least one for a successful algorithm with the assumed ceilings, as required by (12), is bounded above by
$$
 \frac{2^{148}m^{91}}{T}\,2^{w/a},
$$
using $K\le4\log_2m\le m$, $(256K)^{1/a}\le256K$, and $256=2^8$. For position keys at arbitrary composite Q this is strictly below one at $m\ge2048$. For own-record content and prime-power Q, $w/a\le32\cdot24=768$, also below one at m≥2048. For general content and prime-power Q use $w/a\le32\cdot768=24576$, below one at m≥32768. For composites with own-record keys add at most $3072\log_2 m$ to the exponent, and with general content add at most $98304\log_2 m$; conservative sufficient m are respectively 65536 and $2^{22}$. These are verified by integer endpoint powers, and monotonicity follows from $(1+1/m)^j<2$ for each corresponding polynomial exponent j at and above its endpoint (use the geometric-series upper bound on binomial coefficients). All endpoints satisfy $n_{0,\min}\ge128K$ and the block floor conditions.

**Prime-power Q≤T^{1/4}.** Here K=1 and $K_0\le2^7m^{13}T^{1/2}$, $n_{0,\min}\ge T^{1/2}/(2^{74}m^{45})$. The analogous upper bound is $2^{148}m^{78}2^{w/a}/T^{1/2}$. Thus m≥4096 suffices for position keys and own-record growing-axis keys, and m≥65536 for general content in the F,M regime above, exceeding the floor constraints. These explicit examples do not replace the exact resource condition (12) at other Q. For example the asymptotic $Q\le T^{1/2-\eta}$ law follows with $T^{2\eta}$ in the denominator for any fixed $\eta>0$ and subexponential mark factor, not a practical finite threshold independent of $\eta$.

**Bounded-wrap theorem.** For $W\le4$ use $r\le9$, $L_*\le2^{10}m^{13}$ at m≥512, so $L'\le2^{96}m^{13}$ and $1+L'\le2^{97}m^{13}$. Also $s'_0\le2^{319}m^{189},\ h'\le2^{58}m^{108}$. The per-slot upper base of the allocation bound for (8), BEFORE the key factor, is at most $2^{555}m^{342}/T$. For own-record content keys $(Mb+w)/a\le16(1+24)=400$ (also covers position), whereas general content gives ≤$16(1+768)=12304$. Thus the base is below $1/16$ at m≥8192 or respectively 32768. Again the wrap restriction is central; these inequalities do not prove that Theorem A always supplies a W≤4 witness. The exact formula (8) supplies the applicability condition for any W, including $W=o(m/\log m)$ with the stated other asymptotic assumptions.

**Lifting/Phase 15 comparison.** Both (8) and (12) concern the exact **rounded** prefill interface of Phase 20, and for (12) the rounded decode may be full rank and across any polylog number of heads with payload-independent keys. Phase 15's positive reads of bit or half-bit fields round exactly and can be decoded from residues after the public bit/half-bit scale is accounted for. The corresponding comparator must also possess the functional integer-increment property on those scaled words; one cannot simply reduce the unscaled bit-grid index modulo a small power of two (often it is then identically zero). On a promised balanced prefix use the same $[0,T-mC-2b_{\rm page})$ promise, not full-context worst-case. These results enlarge the rigor of the restricted class: arbitrary bounded-modulus Boolean logic can include carries, not just Phase 22's binary additive features. They do NOT provide an unrestricted apples-to-apples full R-ReLU/R-Arb separation, since an acyclic rounded reader is not obliged to factor through a small-modulus additive observation or exhibit a bounded-wrap character. Exact-real decoding with payload-dependent denominators and unrestricted dense nonuniform prefill remain outside the present analysis.

## 6. Exact remaining mathematical problem

| Model / candidate invariant | Status in Phase 23 |
|---|---|
| Large lattice shift-TV with constant target phase and log-support nuisance energy | PROVED unconditionally by flat-passband Theorem A; no tiny-target-phase retreat. |
| Common real carrier with integer stacked increments | Theorem B: too few isolated groups, even for approximate torus phases. |
| Arbitrary distinct marked carrier spaces, torus characters of bounded unwrapped magnitude | Theorem C via exact integer-root polynomial lift; near-linear-type wall in the sublog wrap regime. |
| Arbitrary Boolean of integer-affine Q-residue words, including arbitrary carries across the residue bits | Theorem D; composite and prime-power, full rank, $Q<T^{1/2-\eta}$ at the stated caps. |
| Large Q / all p-bit integer observations | Open. Square-root carry window is an exact barrier to zero-residue pruning, not an all-query escape. |
| Periodic map on distinct subspaces with unrestricted wraps | Real carrier rank can explode already from dimension one. No general dominance countermodel for typical random permutations or general capacity proof has been established. |
| General real-to-rounded observations | Exact alias/tie obstruction; physical finite-word copy cancellation gives superpolynomially small displacements. Full R-ReLU/R-Arb remain open. |

The clean next target is the **allocation capacity of approximate torus characters on distinct fixed subspaces with polynomially bounded INTEGER increments**, without an unwrapped magnitude bound, including carry windows with $\Theta(\sqrt T)$ or larger modulus. Theorem A now supplies a genuine constant-phase certificate, so the remaining issue is geometric/arithmetic allocation, not a Fourier target-phase loss. One must not infer that all large-TV behavior is a small finite-modulus character, that the characters span a small linear carrier, or that all-coordinate nonlinear carries have been reduced to binary additive features. No claim of an unrestricted closure, practical nonvacuity, or external priority. The companion checker uses exact integers/rationals and finite character orthogonality certificates; these tests check identities and explicit constants, not the universal proof by enumeration.
