# Addressing Order, Phase 7 — pivotal selectivity and the shared-key width law

**Regime and verdict: UNCONDITIONAL SHARED-KV LAW PROVED for Tier A (ordinary fixed affine unembedding) and Tier B (arbitrary Boolean combination of $k$ affine comparisons); EXACT BARRIER ISOLATED for the general polylog-width two-layer ReLU FFN.** Take $T=2^m$, integer $m\ge16$, $M=m^2,m^3$ or the explicitly quantified general $M$, $d_k=2m$, $d_v=O(\mathrm{polylog}\,T)$ with $d_vp/(Mm)\to\infty$, $p=10m+32$, $A=100m$, $D_0=10$ or **unrestricted real values**, $k=1$ for Tier A and $k\ge1$ for Tier B, and per-input error $\varepsilon<1/10$. The actual model has record-local arbitrary position-dependent, content- and payload-dependent p-bit keys and arbitrary real values; one exact real softmax read, fixed query-dependent affine comparisons of its unrounded output, no prefill interactions, noise, or numerical-rank assumption. For independent uniform permutations the theorem holds at every $T\ge T_0=2^{16}$ satisfying $T-1\ge256kM$; for iid labels in $[2T]$ conditional on the selected query occurring uniquely, the corresponding theorem has no $256kM$ restriction. We use independent fair shared payload bits, which also give a valid restriction of the arbitrary axis-specific **per-input** task (not a claim about a guarantee restricted to iid independent payloads in every axis). The new permutation lower bound is $d_v+1\ge T\,2^{-3d_kp/M}/[384k(800k^2+1)]$, valid even for unbounded values and without the score bound. Thus $M=m^2,m^3$ defeats every polylog-value-width Tier A and polylog-$k$ comparison Tier B in the asymptotic surplus regime; sufficiently large $M=\Theta(m)$ already forces polynomial width. Section 5 gives explicit finite numerical thresholds, including the much smaller threshold for validity than for *nontrivial separation* at the large constants of the theorem. With keys independent of the shared payload but still arbitrarily label-dependent, bounded logits further give a constant-axis sufficient wall at $M\ge48$. A permutation-dependent genie threshold is covered in that payload-independent case only, not for general payload-dependent keys. For $k$-unit ReLU followed by affine threshold we obtain the same law with $k$ replaced by $k+2^k$ (nontrivial for e.g. $k=o(m)$, not all polylogarithmic widths); no ReLU escape or full polylog-ReLU lower bound is asserted. For a fixed finite $M\le11$ the earlier signed spherical linear-head escapes remain legal, and $M=12,13$ retain their qualified randomized subset escapes. No unrestricted nonlinear-decoder or multi-read claim.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample first: compensation, sign replicas and finite readout complexity

The exact softmax denominator is positive, so each affine comparison is a sign of an additive sum of **record-local** scores after clearing the denominator. This is the crucial distinction from a quantized/arbitrary nonlinear reader: it admits real anticoncentration without assuming a noise floor. Large value magnitudes are not a defense against such a comparison law.

### 1.1 Unbounded scalar compensation still faces a bounded-score obstruction

We first test the positive value-compensation family, which solved the low-dimensional polynomial-logit Regime II in Phase 2 using extended exponents. Here we permit arbitrary positive real multipliers $w_a$, scalar keys $k_a$ and scalar queries $q_u$ (absorb the attention scale into these). All labels $a\in[T]$ occur once. The unknown votes in the real affine numerator are $w_a e^{q_u k_a}z_a$, with independent fair signs $z_a$. Arbitrary query-specific known offsets are allowed. Assume $|q_u k_a|\le A$.

Put $p_a(q)=w_a^2 e^{2q k_a}/\sum_b w_b^2e^{2q k_b}$. If a query's target coefficient is zero it cannot recover its independent bit. Otherwise, when the sum of nuisance squared coefficients is at least 64 times the target squared coefficient, the sign classifier has average error at least $7/48$: writing the symmetric nuisance as $Z$, one has $\mathbb E Z^4\le3(\mathbb E Z^2)^2$. Cauchy–Schwarz gives $\Pr(|Z|>2|c|)\ge(15/16)^2/3$, where $c$ is the target coefficient. A threshold distinguishes both target signs only when $Z$ is in an interval of length $2|c|$; either the interval excludes zero and has mass at most $1/2$, or it is contained in $[-2|c|,2|c|]$. Thus average error $<1/10$ implies at least $11T/35$ labels have $p_a(q_a)>1/65$.

The curve $p(q)$ has limited total variation. Write $\bar k(q)=\sum_a p_a(q)k_a$. Direct differentiation gives $p_a'=2(k_a-\bar k)p_a$ and $\bar k'=2\operatorname{Var}_{p(q)}k$. On the interval joining the smallest and largest queries,
$$
\sum_a\sup_q p_a(q)
\le1+\tfrac12\int\sum_a |p'_a(q)|\,dq
\le1+\sqrt{\Delta q\,\Delta\bar k/2}
\le1+\sqrt{2A}.
$$
The first bound integrates positive variations and uses $\sum_a p'_a=0$. The second is Cauchy–Schwarz and the variance formula; the last uses $\Delta q\,\Delta\bar k\le\Delta q\,\Delta k\le4A$, by subtracting the four endpoint products each bounded by $A$ in absolute value. Convex interpolation of q preserves that score bound. It follows that
$$
T<\frac{65\cdot35}{11}(1+\sqrt{2A}).                 \tag{1}
$$
This rules out scalar per-axis positive compensation at $A=100m$ for large $T$, even with arbitrarily huge positive value multipliers, and already at $m=16$ (use $\sqrt{3200}<57$). It is a family test, not a general vector-key/decoder lower bound. If $w_a$ includes a labeled sign, its square is used in the variance and the same obstruction applies. Phase 2's unrestricted-logit construction does not contradict (1).

### 1.2 Other first-pass escapes and limits

* Phase 5's signed spherical replicas use exactly an affine sign after the read, and hence remain legal for fixed $M\le11$ under the present exact unrounded rules. Public random omission yields the earlier qualified 12/13 results, not growing axes. Raw input bits fit inside a single shared value in our lower-bound regime; there is no attempt to use a prompt entropy cut.
* Infinite precision scalar positional/radix packing into a weighted sum is possible, but extracting arbitrary digits needs a nonmonotone decoder. A Boolean combination of $k$ scalar thresholds has at most $k$ breakpoints; a shallow scalar ReLU sum has at most $k$ hinge breakpoints and at most $k+1$ additional sign changes in the open pieces. An arbitrary deep bit-extracting decoder cannot be assumed equivalent to such a reader.
* Query-specific exact denominators do not invalidate a sign test: positivity allows clearing them. It is necessary, however, to include both payload-conditional keys in the difference of the numerators. A key may store an XOR checksum of all payload labels so that toggling one independently varied axis bit exposes that axis's entire label. Therefore a proof paying the information of just one independently chosen-axis key derivative is unsafe. We instead take shared independent payload signs (a legal restriction also of the axis-specific problem).
* An unrestricted ReLU reader is not just a Boolean function of its hidden activation bits. Within a region it uses the magnitudes. We test this exactly in §7 rather than treating it as $k$ thresholds by definition.

No growing-axis escape at small value width under Tier A or the $k$-comparison Tier B was found. The following theorem explains why, including signed/negative values, arbitrary unbounded precision values and arbitrarily delicate cancellations.

## 2. A self-contained clipped anticoncentration lemma

For independent fair Rademacher variables $z_i$, real nuisance coefficients $b_i$, and scale $a>0$, set
$$
E(a)=\sum_i\min(1,|b_i/a|^2).
$$
Then for every center $x$,
$$
\Pr\left(\left|\sum_i b_i z_i-x\right|\le a\right)
\le \min(1,4/\sqrt{E(a)}) .                           \tag{2}
$$
If $E(a)=0$ interpret the bound as one. Closed intervals are allowed, so exact ties are included.

**Proof.** Split the terms into $n$ coefficients with $|b_i|>a$ and the remaining coefficients with sum of squares $\sigma^2$. Condition on the latter signs and orient the large coefficients positively. Among the large-term sign configurations in an interval of length $2a$, no two can be strictly comparable in the subset partial order; a strict inclusion changes the sum by more than $2a$. The random maximal-chain counting proof of the antichain bound is elementary: for an antichain $\mathcal F$, a chain from a uniform permutation intersects at most one element, giving $\sum_{B\in\mathcal F}1/\binom n{|B|}\le1$. Hence its uniform measure is at most the central binomial probability, at most $2/\sqrt n$ for $n>0$. For instance the even probabilities $P_h=4^{-h}\binom{2h}h$ satisfy $P_{h+1}/P_h=(2h+1)/(2h+2)\le\sqrt{(h+1)/(h+2)}$, yielding $P_h\le1/\sqrt{h+1}$; the odd case is no larger.

For the small terms condition on the large signs. The function $f(v)=(\sin(v/(2a))/(v/(2a)))^2$ (value one at zero) satisfies $f(v)\ge(23/24)^2>9/10$ for $|v|\le a$ by the sine Taylor bound. It is the Fourier transform of the triangle density $a(1-a|t|)$ on $[-1/a,1/a]$, obtained by convolving the uniform density on $[-1/(2a),1/(2a)]$ with itself. For $|u|\le1$, $|\cos u|\le e^{-u^2/2}$ by differentiating $\log\cos u$. Independence gives
$$
\Pr(|Z-x|\le a)\le \tfrac{10}{9}a\int_{-1/a}^{1/a}|\prod_i\cos(b_it)|\,dt
\le\tfrac{10}{9}a\sqrt{2\pi}/\sigma<3a/\sigma.
$$
Now $E(a)=n+\sigma^2/a^2$. The better of the two bounds is at most $\sqrt{2^2+3^2}/\sqrt{E(a)}<4/\sqrt{E(a)}$, with missing components ignored. QED.

This is a simple interval-scale Littlewood–Offord/concentration argument; no external anticoncentration theorem is needed. It bounds all coefficients including tiny ones through their squared contribution, not by dropping them.

## 3. Pivotal selectivity: one fixed threshold scale per query and unit

Let $\mathcal Q=[M]\times[T]$ for permutations, $q=(j,u)$, and $A_t=(a_t^{(1)},\ldots,a_t^{(M)})$ be the whole row label vector. Denote the target row by $i(q)$ and the common payload sign by $z_t\in\{-1,1\}$. Include all independent randomness in a seed $R$. For each of the $k$ affine comparisons of query $q$ fix its vector $g_{q,r}$ and bias $\theta_{q,r}$. The final reader is any Boolean function of these $k$ bits, with any fixed tie conventions.

For each possible *local* label tuple $a$, form both counterfactual record encodings with signs $+1,-1$ (for original multi-payload inputs set all payloads to this same sign):
$$
K_t^\pm(a),\quad V_t^\pm(a),\quad
s_q^\pm(t,a)=\langle q(q,R),K_t^\pm(a)\rangle/\sqrt{d_k}.
$$
After clearing the true strictly positive softmax denominator, comparison $r$ at query $q$ is a threshold of an affine function of the independent $z_t$; the coefficient on sign $z_t$ is exactly
$$
c_{q,r,t}(a)=\frac12\left[
e^{s_q^+(t,a)}(g_{q,r}^\top V_t^+(a)-\theta_{q,r})
-e^{s_q^-(t,a)}(g_{q,r}^\top V_t^-(a)-\theta_{q,r})
\right].
\tag{3}
$$
The constant term is the sum of the corresponding half-sums. All labels can be fixed while taking either sign; **keys and values may both change**, as (3) accounts for. No conditioning on the realized key array is being performed. Unbounded value coefficients and exact cancellations are fully retained.

### 3.1 From correct bit answers to a large local contrast

For any query/profile, flipping its target payload can change an individual affine comparison only with probability at most that of its nuisance sum lying in an interval of radius $|c_{q,r,i}|$ under the independent other signs. If that coefficient is zero the comparison cannot change. For nonzero coefficients (2) bounds the probability by 4 divided by the square root of the clipped nuisance energy at that coefficient.

Call a profile good if for at least one unit $r$ the target coefficient is nonzero and the clipped nuisance energy at its scale is no more than
$$
L=400k^2 .
$$
Otherwise a union bound over $k$ comparisons bounds the probability the final Boolean reader flips by at most $1/5$. On all profiles it is at most one. Since two independent-target-sign cases both need correct answers, the average flip probability over labels, seed, query and nuisance signs is at least $1-2\varepsilon>4/5$ (union bound on original error and error at flipped input). Therefore the good-profile probability exceeds $3/4$. This argument allows arbitrary Boolean postprocessing of the comparison bits.

### 3.2 Choose the normalization **before** drawing the actual labels

For every fixed seed, query and unit, define the random variable
$$
X_{q,r}(a_0)=\sum_{t:a_t^{(j)}\ne u}\min(1,|c_{q,r,t}(A_t)/a_0|^2)
$$
on the uniform independent-permutation input distribution, for positive scale $a_0$. Put $H=800k^2=2L$. Its expectation is continuous and nonincreasing in scale and tends to zero at infinity. If its limit at zero is greater than $H$, choose a positive fixed $\tau_{q,r}$ with expectation exactly $H$. Otherwise take the smallest nonzero coefficient magnitude among all possible local inputs and positions for this query/unit (if all zero, take 1). The domain is finite at a fixed seed even if values are arbitrary reals. In either case
$$
\mathbb E X_{q,r}(\tau_{q,r})\le H.                    \tag{4}
$$
In the second case any nonzero target coefficient is at least $\tau_{q,r}$.

Here is the probability control for the first case, **without pretending distinct records are independent after observing keys**. Each summand is a bounded function $[0,1]$ of a single row's full label tuple. The one-row marginals are independent uniform across axes. For two distinct rows their joint distribution has density at most
$$
\Lambda=(T/(T-1))^M
$$
relative to two independent uniform label tuples: in each axis the two labels are distinct by permutation, and axes are independent. If the total mean is $\mu$, the diagonal second-moment terms sum to at most $\mu$ and cross terms sum to at most $\Lambda\mu^2$. Hence
$$
\operatorname{Var}X_{q,r}\le\mu+(\Lambda-1)\mu^2.
\tag{5}
$$
Under $T-1\ge256kM$, $\Lambda-1\le e^{M/(T-1)}-1\le1/(128k)$, using $e^x-1\le2x$ for $0\le x\le1/2$. In the first threshold case $\mu=H$, Chebyshev gives
$$
\Pr[X_{q,r}(\tau_{q,r})\le L]\le4/H+4(\Lambda-1).
$$
Union over first-case units costs at most $1/(200k)+1/32$. If a good profile avoids these exceptional events, its good unit's target magnitude must be at least its normalized scale: otherwise nonincreasing $X$ would give $X(\tau)\le X(|c_i|)\le L$, contradiction. The second threshold case already has that property by construction. Set
$$
b_{q,r,t}(a)=c_{q,r,t}(a)/\tau_{q,r}.
$$
We conclude, averaged over seed, actual labels and uniformly chosen query,
$$
\Pr\left(\exists r:\ |b_{q,r,i(q)}(A_{i(q)})|\ge1\right)
>\tfrac34-\tfrac1{200}-\tfrac1{32}.                  \tag{6}
$$
This is a property of the **target record's local coefficients**, not an attention-mass assumption. Since a uniform query has uniform target row and every row has exactly one label per axis, the law of this target coefficient array is precisely that of a uniform row $t$, its uniform independent-axis marginal $a$, and query $q=(J,a^{(J)})$ for independent uniform axis $J$. In addition (4), summed over queries and units, yields for the same uniform row and marginal
$$
\mathbb E\sum_{q\in\mathcal Q}\sum_{r=1}^k
     \min(1,|b_{q,r,t}(a)|^2)\le Mk(H+1).             \tag{7}
$$
Indeed the off-target term sums to at most $MTkH/T$, and precisely $Mk$ target components can contribute at most one each. These are averages on the actual marginal of one row; neither statement conditions the other rows on that row's key.

## 4. Local key-pair subspaces and sampled block leverage

Here is the lifting step. It controls arbitrary position-dependent values and both payload-dependent keys while avoiding any permutation-posterior independence assumption.

For a uniform row $t$ with its uniform marginal tuple $a$, define the local mark
$$
\kappa=(K_t^+(a),K_t^-(a)).
$$
Given $R,t,\kappa$, the full vector of normalized coefficients $b_{q,r,t}(a)$ over all queries and all comparison units lies in a fixed **linear subspace** $\mathcal V(R,t,\kappa)\subset\mathbb R^{MTk}$ of dimension at most $2d_v+1$. Indeed the first and second terms of (3) are each a known diagonal multiplier of a matrix with $d_v$ columns acting on $V_t^+$ and $V_t^-$ respectively. The two bias terms combine into a single fixed vector; adjoining that vector increases the dimension by at most one. Divide row-by-row by the predetermined $2\tau$ as appropriate. The difference of two arbitrarily huge, nearly cancelling terms is still in this subspace. This is the reason no approximation of scores or values is needed.

### 4.1 Sample whole query blocks, not individual comparison units

Let $q_0=(J,a^{(J)})$ be the uniform-axis actual target for the uniform row. Independently sample each query with probability
$$
\rho=\frac1{32Mk(H+1)},
$$
**conditional on $q_0$ being sampled**. Denote the sampled subset by $S$; keep all $k$ coefficient coordinates for each selected query. Conditional on $q_0$, every other query is still included independently with probability $\rho$. Consider the coordinate-restricted subspace $\mathcal V_S$, with orthogonal projection $P_S$ in the Euclidean coordinate space of selected query blocks.

Call a block large if any normalized coordinate has absolute value at least one. Apart from $q_0$, exclude the event that any large block is selected, and the event that the total squared energy of the selected small coordinates outside $q_0$ exceeds one. Given the actual local tuple, union bound for large blocks plus Markov for small squared entries bounds the probability of these two excluded events by
$$
\rho\sum_{q,r}\min(1,|b_{q,r,t}(a)|^2).
$$
A large block is charged by at least one of its large-coordinate clipped terms, and each small squared entry is a separate remaining clipped term. There is no overlap cost that requires charging either twice. By (7) the average probability excluded is at most $1/32$.

On the remaining event, if the target has a large coordinate as in (6), the restricted vector $b_S$ has target-block squared norm at least one and all other blocks have total squared norm at most one. Therefore at least half the squared norm is in the target block. For any nonzero vector $v\in\mathcal V_S$, Cauchy–Schwarz gives
$$
|v_\ell|^2\le (P_S)_{\ell\ell}\|v\|^2
$$
because $v=P_Sv$. Summing this inequality over a block shows that the target's block leverage (sum of the diagonal entries of $P_S$ in that block) is at least $1/2$. Consequently define the following list, which depends only on $R,t,\kappa,S$:
$$
\mathcal L(R,t,\kappa,S)=\{q\in S:\operatorname{tr}_{q} P_S\ge1/2\}.
$$
Since $\operatorname{tr}P_S\le 2d_v+1$, this list has size at most $4d_v+2$. From (6) and the sampling loss,
$$
\Pr(q_0\in\mathcal L)>\tfrac34-\tfrac1{200}-\tfrac1{32}-\tfrac1{32}>\tfrac23.
\tag{8}
$$
This *derived* list concerns subspace leverage in a random query projection; it is **not** a hypothesis that an attention reader uses a key-only list decoder. The values were necessary in deriving large-coefficient selectivity. Sampling whole query blocks avoids a loss of $1/k$ in this success probability, even when only one of the $k$ units is useful.

### 4.2 Routing entropy of the local counterfactual mark

Conditional on public seed and uniform row index, the $M$ axis labels of that row are independent uniform on $[T]$. Consequently, with $J$ independent uniform,
$$
I(q_0;\kappa\mid R,t)
=\frac1M\sum_j I(a^{(j)};\kappa\mid R,t)
\le\frac{H(\kappa\mid R,t)}M\le\frac{2d_kp}{M}.
\tag{9}
$$
The inequality uses independence **before** conditioning on the mark: sum of conditional individual entropies dominates conditional joint entropy. The mark can couple the entire tuple and the two payload alternatives arbitrarily. We never draw a permutation conditional on a complete key array.

For clarity let $\beta=H(\kappa\mid R,t)/M$. Compare the actual joint law $\mathsf P$ of $(R,t,\kappa,q_0,S)$ with reference $\mathsf Q$ where $(R,t,\kappa)$ has exactly its actual marginal but $q_0$ is drawn uniformly and independently from $\mathcal Q$. Under both laws sample $S$ by the same kernel conditional on $q_0$ (force its inclusion, independent Bernoulli others). Their relative entropy in bits is at most $\beta$ by (9) and the unchanged sampling kernel.

Under the reference law the probability of the event $F=\{q_0\in\mathcal L\}$ is at most $(4d_v+2)/(\rho MT)$. To see this, first draw $S$ by unconditional independent Bernoulli sampling and $q_0$ uniformly independent of it and of the mark; condition on $q_0\in S$ (probability $\rho$). Since $\mathcal L\subset S$, the numerator event has conditional-before-selection probability $\mathbb E|\mathcal L|/(MT)$. This calculation does not assume $S$ itself is independent of the target in the actual experiment.

Grouping the relative entropy into $F$ and $F^c$ by Jensen/log-sum gives
$$
\beta\ge \mathsf P(F)\log_2(1/\mathsf Q(F))-h_2(\mathsf P(F))
\ge \tfrac23\log_2(1/\mathsf Q(F))-1.
$$
Hence $\mathsf Q(F)\ge2^{-3(\beta+1)/2}$. The case where the reference upper bound exceeds one is harmless, as then the desired lower bound is automatic. Using (8), the definition of $\rho$, and $2^{3/2}<3$, we get the sharper mark-sensitive form
$$
\boxed{\ d_v+1\ge
\frac{T}{384 k(800k^2+1)},2^{-3\beta/2}\ }
\tag{10}
$$
and in particular for the physical p-bit shared keys,
$$
\boxed{\ d_v+1\ge
\frac{T}{384 k(800k^2+1)},2^{-3d_kp/M}.\ }
\tag{11}
$$
This proves the claimed unconditional single-read law for Tier A and the comparison Tier B. It is not a two-sided characterization at every parameter. It does not force raw label routing by attention mass; its necessary object is a selected subspace's ability to support large, selectively interfering *payload contrast* coordinates. No bounded-value assumption, finite value-word count, or score margin was used in (2)–(11).

### 4.3 Fixed weights and unrestricted position dependence

In the fixed-matrix variant with exact **unrounded** mixture, (3) reduces to $c_{q,r,t}=W_{q,t}g_{q,r}^\top D_t(a)$, with the position-dependent centered value difference $D_t=(V^+-V^-)/2$. The local vector of contrasts lies in a fixed subspace of rank at most $d_v$ at each position. The mark can be empty ($\beta=0$), even for arbitrary signed real matrices (for the physical case use stochastic $W$). The rest of the proof applies verbatim; for one permutation axis it needs only $T-1\ge256k$. Thus $d_v+1\ge T/[384k(800k^2+1)]$ is necessary for arbitrary Boolean combinations of $k$ unrounded affine comparisons. For $k=1$ Phase 6's specialized threshold proof gave a different explicit constant; here the point is extension to **polylogarithmic many comparisons**, not numerical optimization of the affine case.

This does not settle Phase 6's arbitrary nonlinear post-rounding decoder. A comparison of a linear combination of multiply rounded coordinates need not be an affine comparison of the exact sum. The exact unrounded model was specified in Phase 7 and is essential at (3).

## 5. Explicit regimes, thresholds, and per-layer control

With $d_k=2m$, $p=10m+32$, we have $d_kp=20m^2+64m$. In particular:

* $M=m^2$: $2^{-3d_kp/M}=2^{-60-192/m}$ is an asymptotically positive constant. For $k$ polynomial in $m$, (11) forces exponential rather than polylogarithmic value width.
* $M=m^3$: $3d_kp/M=60/m+192/m^2$ tends to zero, giving $\Omega(T/k^3)$.
* The sufficient axis count is actually $O(m)$, not $\Omega(m^2)$. E.g. $M\ge6d_kp/m=120m+384$ gives $d_v+1\ge T^{1/2}/[384k(800k^2+1)]$, subject to the pairwise-density condition. More generally $M=(60+\delta)m$ with fixed $\delta>0$ (round to integers) gives polynomial exponent approaching $\delta/(60+\delta)$ for polylog $k$. These are sufficient constants from the proof, not an exact optimal axis threshold. For unrestricted fixed $M$, (11) can be vacuous.

Here are transparent finite thresholds distinguishing **the applicability of the theorem** from a **numerically nontrivial separation at prescribed widths**. All inequalities are exact. For $k=1$, the sufficient $T-1\ge256kM$ condition holds at $m\ge17$ for $M=m^2$, and at $m\ge22$ for $M=m^3$. For example, with $d_v\le m^4$ (compatible with value surplus for both axis counts) and $k\le m^a$, the following are sufficient exponent thresholds for (11) to contradict those width budgets. Use $384\cdot801<2^{19}$, and for $m\ge96,M=m^2$ use $3d_kp/M\le62$; for $m\ge32,M=m^3$ use $3d_kp/M<3$.

| Max comparison count | $M=m^2$: certified from $m$ | $M=m^3$: certified from $m$ |
|---|---:|---:|
| $1$ | 109 | 44 |
| $m$ | 131 | 65 |
| $m^2$ | 154 | 87 |
| $m^4$ | 204 | 136 |

Each table entry follows by checking $2^m-1\ge256m^{a+2}$ or $256m^{a+3}$ and $2^{m-C}>m^{3a}(m^4+1)$ for $C=81$ or $22$ respectively; the ratios improve for subsequent integer $m$ as $2>((m+1)/m)^{3a+4}$ above the listed bases. The general formula (11) can be evaluated directly at any smaller $m$; the table uses further conservative simplifications. These are **nonphysical context sizes** for explicit separation against these wide polylog budgets, not hidden thresholds or claims about 128K checkpoints. The unconditional inequality itself holds at the earlier validity threshold. For any fixed surplus polylog value and comparison width the asymptotic contradiction is exact, without needing large dynamic range or restrictively low bandwidth.

**Full per-layer KV control, one requested channel.** For each axis store keys specializing in that axis in an independent per-layer/channel cache. A binary linear code from $m$ bits to $2m$ signs with distance $>2m/16$ exists: for a random binary matrix, union over nonzero inputs bounds bad-code probability by $2^{-m}\sum_{i\le 2m/16}\binom{2m}{i}<1$ using the generating function with $z=1/16$, $16^{2m/16}=2^{2m/4}$, and $(17/16)^8<2$. The matched query scales its desired label's sign code by $\lfloor48\sqrt{2m}\rfloor$, giving max absolute logit $\le96m<100m$, and mismatch score gap $> (95/2)(2m/8)>11m$ for $m\ge16$ (the floor reduces scale by at most $1/\sqrt{2m}$). With value $2y_t^{(j)}-1$ of width one, the unrelated relative mass is $<T e^{-11m}<1$. Thus a single read of the **axis-selected** per-layer cache answers the bit with a sign head, all labels and payloads, and ordinary integer key/query words. The $L=M$ Full-KV baseline can keep these separate axis-indexed caches and pass the designated result to its output. The separation proved here is for a **one-read shared frozen interface** versus access to the relevant one of the separate caches. It is not a lower bound against $M$ adaptive shared-cache reads: Phase 3 and Phase 4 already have growing-read/shared-prefill escapes. Nor is it a claim that the projection matrices of an installed checkpoint necessarily realize this ideal local encoder.

## 6. Extensions: independent labels and bounded-logit covering

### 6.1 Independent-label unique-query model

Let the label universe be $[2T]$ per axis. Start with independent uniform labels in every record/axis, pick a uniform target row and axis, query that row's label, and condition on no other row matching the selected label in that axis. Equivalently, for a given $(j,u)$ draw the target row uniformly, fix its $j$-label to $u$, and draw all other $j$-labels independently uniform from $[2T]\setminus\{u\}$; every other label remains independent uniform. The original task must answer such unique-match inputs; repeated nonqueried labels are allowed in this variant. The target's own tuple is distributed as a uniform row tuple conditional on its chosen axis-label, and this distribution is unaffected by uniqueness because its probability $(1-1/(2T))^{T-1}$ is independent of target tuple.

Run §2–3 with this law at each query. Conditional on the target row $i$, nuisance rows are now independent, but their conditional means may vary with $i$ because the encoder is position dependent. Let $\nu_t$ denote the mean clipped coefficient at position $t$ under the off-label marginal. Then $\mu_i=\sum_{t\ne i}\nu_t$ has range of length at most one as $i$ varies. Consequently the clipped sum's variance is at most $\mu+1$, where $\mu=(1-1/T)\sum_t\nu_t$. At the first-case normalization $\mu=H$, the Chebyshev bound $4/H+4/H^2$ is smaller than the bound used in §3 under the permutation density condition. Thus (6) holds without any $256kM$ restriction. To translate nuisance energy to the *unconditional uniform local marginal*, use
$$
\sum_t\mathbb E_{a\text{ uniform}}[\mathbf1_{a^{(j)}\ne u}\min(1,|b|^2)]
 =(1-1/(2T))\frac{T}{T-1}\mu\le2H.
$$
There are $2MT$ query labels. After summing all queries and units and dividing by T, the total expected clipped energy is at most $Mk(4H+1)$. Choose the same sampling procedure with $\rho=1/[32Mk(4H+1)]$. The local mark information bound is identical (uniform independent-axis marginals of the target, now with alphabet $2T$). Reference list calculation uses $|\mathcal Q|=2MT$. In particular the following conservative bound is valid for this variant at all $m\ge16$:
$$
d_v+1\ge \frac{T}{384 k(3200k^2+1)}2^{-3d_kp/M}.
\tag{12}
$$
(The reference includes a factor two improvement if retained.) No claim that an iid dataset has *all* its labels unique is needed. The permutation theorem did not use this independent variant or transfer a lower bound from it; (5) explicitly handled correlations in the original problem.

### 6.2 Constant-axis sufficient wall for payload-independent keys

We can improve the key-mark cost via the logarithmic score bound in an important **restricted key subclass**: the key may depend arbitrarily on the record's labels, position and seed but $K_t^+(a)=K_t^-(a)$ on the shared-bit restriction. This includes all payload-independent keys in particular. Then (3) simplifies to $c=e^{s_q} g_{q,r}^\top D_t(a)$ with $D_t=(V_t^+-V_t^-)/2$; the threshold cancels out even if a genie makes it depend on the complete label permutation. In that optional case the nuisance constants may depend on all labels, but the coefficient arrays and all pivotal anticoncentration estimates are unchanged, since (2) holds for every center. This does **not** grant a payload-dependent genie.

For fixed seed quotient the key vector space by the common kernel of the legal query linear forms and use norm
$$
\|x\|_{\mathcal Q}=\max_q |\langle q(q,R),x\rangle|/\sqrt{d_k}.
$$
It is a genuine norm on the quotient of dimension at most $d_k$ (the zero-dimensional case uses a single mark). Eligible keys lie in its radius-$A$ ball. For any $\delta>0$, take a maximal $\delta$-separated subset of the eligible key set as representative marks. Their disjoint open radius-$\delta/2$ norm balls lie in the radius-$(A+\delta/2)$ ball. Comparing volumes in the quotient proves a $\delta$-cover of size at most $(1+2A/\delta)^{d_k}$. The cover and an assignment can be chosen from the finite eligible word set before observing the input. Its mark entropy is at most $d_k\log_2(1+2A/\delta)$.

This cover can be used without approximating actual prediction signs. Keep (3)–(7) based on the **exact** reader. In the structural extraction replace the normalized contrast $b$ by the auxiliary vector
$$
\widetilde b= e^\delta e^{\widetilde s_q}g_{q,r}^\top D_t(a)/\tau_{q,r}.
$$
Since $|s_q-\widetilde s_q|\le\delta$, every actual normalized magnitude is at most its auxiliary magnitude which is at most $e^{2\delta}$ times it, including zeros. Thus target magnitude $\ge1$ persists and the expected sum of clipped off-target squares is inflated by at most $e^{4\delta}$. This is a relative comparison of *contrasts themselves*, not a claim that softmax outputs are uniformly approximated. The auxiliary vector lies in a fixed subspace for the representative mark, of rank at most $d_v$; we conservatively use $2d_v+1$ as before. Sample with $\rho=1/[32Mk(e^{4\delta}H+1)]$ and repeat (8)–(10) with the cover mark entropy. Since $e^{4\delta}H+1\le e^{4\delta}(H+1)$, the resulting bound is
$$
d_v+1\ge\frac{T e^{-4\delta}}{384k(800k^2+1)}
   (1+2A/\delta)^{-3d_k/(2M)}.                         \tag{13}
$$
Only actual label tuples are used for selectivity; no conditioning on full keys occurs.

Take $\delta=m/64$, $A=100m$, $d_k=2m$. Then $1+2A/\delta=12801<2^{14}$ and $e^{-m/16}=T^{-1/(16\ln2)}>T^{-3/32}$ since $\ln2>2/3$. Thus
$$
\boxed{\ d_v+1\ge\frac{T^{29/32-42/M}}{384k(800k^2+1)}\ }.
\tag{14}
$$
It forces polynomial width already for **fixed $M\ge48$** (exponent at least $1/32$), and exponent at least $1/4$ at $M\ge64$, for constant or polylog $k$. The earlier $M\le11$ direct and $M=12,13$ qualified randomized escapes are not contradicted. For example $M=64$, $k=1$, $d_v\le m^4$ is excluded from $m=195$: the integer inequalities $2^m>[307584(m^4+1)]^4$ and $T-1\ge256\cdot64$ hold at that base and their ratios improve thereafter. Even this constant-M witness length is very large; the script gives its exact integer certificate. No sharp fixed-M capacity is claimed.

**Why not generalize (14) by covering both keys?** In (3) independent coarse relative estimates of its two exponential terms need not be relative estimates of their *difference*: two huge terms may cancel to a tiny useful contrast. For example positive $e^s a$ and $e^{s'}a'$ can be equal, while any nonzero unmatched relative error creates a spurious nonzero coefficient. No norm or margin on this difference is allowed here. The exact pair-mark proof (11) is therefore retained for unrestricted payload-dependent keys; coarse score covering without an additional cancellation argument would be invalid. The same issue prevents granting a permutation-dependent threshold in (3) for general keys: it changes the actual record coefficient through the key difference, not just its intercept.

## 7. Two-layer ReLU: an exact partial law and the remaining barrier

Consider $\operatorname{sgn}(\sum_{r=1}^k a_r\operatorname{ReLU}(g_r^\top O-\theta_r)-b)$ with all weights query-dependent but fixed before the input. Its hidden activation set $F$ is determined by $k$ affine comparisons on $O$. In that region the output is a single affine threshold with direction $\sum_{r\in F}a_rg_r$ and threshold $b+\sum_{r\in F}a_r\theta_r$. Consequently the entire ReLU classifier is an exact Boolean function of at most
$$
K=k+2^k
\tag{15}
$$
fixed affine comparisons (fewer when activation-set affine forms duplicate). ReLU zeros cause no ambiguity since a zero term contributes zero on either activation convention. Equations (11) and (12) with $K$ substituted for $k$ are valid for this ReLU architecture, for fixed W as well as payload-dependent softmax. In particular with $M=m^2$ or $m^3$, any $k=o(m)$ gives $d_v+1\ge T^{1-o(1)}$ on the appropriate finite-density regime, ruling out polylog value width. Even $k\le m/4$ gives a polynomial lower bound asymptotically (since $K^3\le 8T^{3/4}$ eventually and the key factor for these M is bounded below by a positive constant). This is a sufficient bound, not a sharp transition at $k=m/4$ or any other value.

At $k$ polynomial in $m$ but larger than $m$, the exponential in (15) makes this law vacuous in general. It would be erroneous to count just the hidden activation signs and apply the $k$-comparison theorem to a general ReLU output that also uses magnitudes. Indeed the concrete convex classifier
$$
f(x)=\mathbf1\!\left[\sum_{r=1}^k\mathrm{ReLU}(x_r)>1\right]
$$
requires at least $2^k-1$ affine comparisons in **any exact global Boolean-of-hyperplanes representation on $\mathbb R^k$**. For every nonempty subset $F\subset[k]$ its boundary contains a relatively open patch of the hyperplane $\sum_{r\in F}x_r=1$ with $x_r>0$ for $r\in F$, $x_r<0$ elsewhere. A Boolean combination of finitely many affine tests can change value only on their hyperplanes; no finite union of distinct proper affine subspaces can cover an open subset of this facet. Hence the comparison family must include each of the $2^k-1$ distinct supporting hyperplanes. This is a rigorous obstruction to a naive polynomial-size global exact conversion. It is not a proof of a ReLU escape on the finite attainable attention inputs; on a restricted set the same f could have a shorter representation.

Two additional exact lower laws for ReLU help delineate the remaining gap.

### 7.1 Fixed W of low exact row rigidity, unrounded real inputs

By (15) the reader uses at most $K$ comparisons per query. If the fixed matrix has $W=A+E$, rank $A\le r$, with at most $s\le T/2$ exceptional positions in each row of E, use Phase 6's random hidden-set argument without any finite-value rounding condition. Fix a uniform permutation and hide each payload with probability $q_*=1/(s+1)$, fixing outside bits. A good query has its target hidden and all padded exception positions outside; its good probability when the target is nonexception is $g_*=q_*(1-q_*)^s$. Expected good count $g_*(T-s)$ and good errors at most $g_*\varepsilon T$ (because the extra choice is independent of seed/input error and the target position is uniform). The remaining unknown outputs for good queries are all affine functions of at most $r d_v$ real coordinates, regardless of value magnitudes. Arrange their at most $TK$ comparison hyperplanes. The sign-cell bound with ties $\sum_{j=0}^b2^j\binom Nj\le(1+2N)^b$ for $N$ affine hyperplanes in $b$ dimensions follows by adding one hyperplane and counting the split relatively open convex cells (at most twice the number of cells induced on that hyperplane). Thus the entropy of all predictions is bounded by $r d_v\log_2(1+2TK)$. Bitwise entropy of the independent hidden targets gives, using $h_2(1/5)<3/4$ and $(1-q_*)^s\ge1/3$,
$$
\boxed{\ d_v\,r(s+1)\log_2(1+2TK)\ge T/24\ }.
\tag{16}
$$
It holds for arbitrary monotone tie conventions, arbitrary local values, and arbitrary ReLU or $K$-comparison classifiers of an **unrounded** mixture. In particular the near-rank-one diagonal-spike matrix still cannot escape permutation retrieval with polylog ReLU width and polylog value width, even allowing infinite numerical precision of its real mixture. This result is independent of the pivotal-anticoncentration theorem and is nonvacuous for large $k$ in these structured fixed-matrix cases.

### 7.2 General content-dependent ReLU: augmented payload-orbit necessity

There is also a necessary law for **all** real content-dependent readouts expressible using $K$ comparisons, including arbitrary two-layer ReLU width via (15). It uses neither the size of the full key array nor a positional sorting restriction.

Extend Phase 6's orbit invariant as follows. For each local tuple $a$, form its array of *augmented* centered contrasts across **all** queries:
$$
\mathcal D_t(a)=
\left(\frac{
e^{s_q^+(t,a)}(V_t^+(a),1)-
e^{s_q^-(t,a)}(V_t^-(a),1)}2\right)_{q\in\mathcal Q}.
$$
The last coordinate accounts for the softmax denominator. Let $\gamma_t(a)$ be this entire array modulo a common sign, choose a representative and corresponding scalar sign $\eta_t(a)$, and let $\Gamma=(\gamma_t(A_t))_{t=1}^T$, $\omega=H(\Gamma\mid R)/T$. The mark is analytical, not supplied to the actual reader. Write $x_t=\eta_t(A_t)z_t$, so $x$ is independent fair even conditional on seed, all permutations and $\Gamma$. For each query, the exact augmented numerator/denominator vector is the sum of an offset depending on the labels plus a common function of $x$ fixed by $R,\Gamma,q$ alone; the denominator is always positive for legal inputs.

Fix $(R,\Gamma,q)$ and for each candidate target position with positive conditional probability draw an auxiliary full set of permutations from the conditional law given that target position. Use one common fair sign vector $x$ to simulate the query on every candidate permutation, flipping the original payloads by their local $\eta$ signs to preserve the uniform payload distribution. All these real comparisons depend on the *same* unknown $d_v+1$ augmented coordinates but different known offsets. After clearing the positive denominator each of the at most $TK$ comparisons is an affine hyperplane of this common vector. Thus the entropy of their whole answer pattern is at most
$$
B=(d_v+1)\log_2(1+2TK).
$$
The desired candidate outputs are the independent signs $x_t$ (unmask each prediction by the known candidate sign). Conditional Fano bounds the sum over candidates of $1-h_2(e_t)$ by $B$. Here $e_t$ are the conditional errors over common $x$. Their average weighted by the true target posterior is at most $\varepsilon$, as target sampling followed by the auxiliary permutation restores exactly the original conditional data law. Define a soft-list test at a candidate of success probability $1-h_2(e_t)$, zero off support. Under the true target posterior, its mean is at least $1-h_2(\varepsilon)>1/2$ by Jensen; under a reference uniform independent target preserving the orbit/query and auxiliary table it is at most $B/T$. The full inverse permutations have initial entropy $M\log_2(T!)$ and conditioning on $\Gamma$ costs at most $T\omega$, so average target-location conditional entropy is at least $m-\log_2 e-\omega/M$. The relative entropy between true and reference joint laws is at most $\log_2 e+\omega/M$ (auxiliary table independent of actual target conditional on the orbit and query). Grouping into the soft-test event and complement gives
$$
B\ge T\,2^{-(1+\log_2 e+\omega/M)/(1-h_2(\varepsilon))}.
$$
In particular
$$
\boxed{\ (d_v+1)\log_2(1+2TK)\ge \frac{T}{36}\,2^{-2\omega/M}\ }.
\tag{17}
$$
This is the actual permutation model; no conditional independence of different labels in an orbit fiber has been asserted. The factor 36 uses $e<3$. All arguments in this paragraph apply to unbounded real values as well, because the number of local label tuples is finite and only affine sign arrangements count.

For instance if the keys ignore the shared payload and each row's unsigned value difference has at most $G$ types (arbitrary position-dependent mappings), then the augmented orbit is determined by the single key word and that type, so $\omega\le d_kp+\log_2 G$. At $M=m^2$ or $m^3$ and polylog $G,k$, substituting (15) into (17) excludes polylog $d_v$, including the two-layer ReLU. For a fixed matrix, the orbit is determined just by the row's unsigned value difference; the same reasoning yields the one-axis version, ruling out all fixed W with polylog difference-type count even if k is polynomial in m. But for arbitrary full-rank W or content-dependent keys with rich label-dependent payload difference geometry, $\omega$ can be large enough to make (17) vacuous.

### 7.3 Exact remaining ReLU problem

Equations (15)–(17) do not solve the general realistic $k=O(\mathrm{polylog}\,T)$ ReLU reader with rich payload contrasts and arbitrary full-rank mixtures. For Boolean-combination readers a target flip implies one of the *given* comparisons flips. For ReLU, even when all hidden activation bits remain fixed, the final affine direction is selected by the nuisance-dependent activation set. The small-ball lemma applies to any *fixed* affine direction, but cannot simply be conditioned on that data-dependent selection. Union-bounding all directions gives (15), with the exponential penalty, and the explicit facet example shows why just enumerating fewer fixed comparisons is not generally justified.

A stronger result would need to control pivotal probability of this piecewise-affine score under independent binary nuisance variables using only polynomial dependence on the hidden width, or construct an actual legal nonlinear magnitude-based escape. Neither follows from Gaussian surface-area bounds without an invariance argument covering exact discrete coincidences. No Gaussian approximation, regularity condition, or additive decoder noise is inserted here.

## 8. Verdict and mathematical scope

| Readout and key scope | Phase 7 result | Honest limit |
|---|---|---|
| Tier A, arbitrary content/payload-dependent p-bit keys; arbitrary unbounded real values | (11), asymptotically linear width for $M=m^2,m^3$, polynomial already at sufficient $M=\Theta(m)$ | Not a sharp small-axis threshold; general permutation-dependent genie threshold not covered |
| Tier B, arbitrary Boolean combination of $k$ affine tests, exact unrounded mixture | (11) and (12), $T/\mathrm{polylog}\,T$ width for growing axes and polylog k; fixed W included | Not arbitrary nonlinear decoding, no rounded multi-coordinate comparison claim |
| Payload-independent content keys with bounded logits | (14), polynomial lower bound at fixed $M\ge48$; label-dependent genie offset permitted | No corresponding coarse-cover theorem for payload-dependent cancellation |
| Two-layer ReLU, arbitrary keys | (15)–(17): exponential-in-k general law, polynomial-width obstruction for $k=o(m)$; low orbit and structured W cases extend to polylog k | Rich-orbit unrestricted $k$ polylog ReLU remains open |
| Full KV one requested per-layer channel | Matched geometry, width-one explicit lookup for any axis (§5) | No claimed impossibility of multiple shared reads or stock checkpoint behavior |

The key new mechanism is the passage from **pivotal success -> query-wise clipped selectivity -> a low-dimensional local key-pair subspace -> sampled block leverage -> an entropy obstruction**. It does not need the global key-conditioned distribution to be a product, does not truncate the read computation, and remains valid with signed values and arbitrary precision of arithmetic. The independent-permutation pairwise density inequality is sufficient precisely because the selection estimates use only second moments of functions of single rows; the entropy step uses only the one-row marginal. Neither Wang nor CPW is used.

For related-work boundaries: [Adler, ICML 2026 / arXiv:2509.22840v3, §§3,7,9](https://arxiv.org/html/2509.22840v3) analyzes the key-query channel through relational graph recognition, with a value-channel extension in experiments. Key-only recognition or target-mass constraints are not assumptions in the present end-to-end lower law. [Bhattamishra et al., NeurIPS 2024](https://proceedings.nips.cc/paper_files/paper/2024/file/3f630b20b7b3ac76d3a0016fe29b6dc0-Paper-Conference.pdf) prove one-layer lookup realizations and other architectural separations; the separated per-axis address control is not claimed new. The interval concentration step uses classical principles of Sperner/Littlewood–Offord and Fourier smoothing (related to [Rogozin, 1961](https://doi.org/10.1137/1106009)), with the explicit elementary proof in §2. The arrangement and orbit counting reuse the Phase 5–6 toolkit, while the key-pair pivotal and block-leverage reduction is developed here. No claim is made of exhaustive literature priority or an unrestricted Perceptrons-level classification.

**Final verdict:** Phase 7 closes a genuine missing transfer for a substantial, explicitly defined readout class. For polylogarithmic widths it rules out the actual record-local, payload-dependent shared-key single-read architecture on growing independent lookup axes, however unbounded its values, when the head is affine or a Boolean combination of polynomially many log-scale comparisons. The full polynomial-in-width ReLU case and the optimal fixed-axis threshold under arbitrary payload-sensitive keys remain unproved. No S-level rank or new Study packaging is asserted on the strength of finite arithmetic checks.
