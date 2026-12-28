# Addressing Order, Phase 5 — response arrangements, routing entropy, and signed spherical retrieval

**Regime and verdict: EXACT BARRIER ISOLATED (with a SINGLE-READ ESCAPE for additional fixed axis counts).** Let $T=2^m$, integer $m\ge16$, $M=m^2$ or $m^3$ for the unresolved growing-axis cases, $L_{\rm prefill}=0$, $L_{\rm dec}=1$ (also a necessary condition for arbitrary adaptive $L_{\rm dec}$), $H=1$, $d_k=2m$, $A=100m$, $p=10m+32$, $D_0=10$, $d_v=O(\mathrm{polylog}\,T)$, $d_vp/(Mm)\to\infty$, and per-input error $\varepsilon<1/10$ with input-independent public randomness. Every record encodes only its own position, axis labels and payloads; the one late query has no input-dependent state before its first read. Exact real softmax precedes ordinary monotone $p$-bit rounding; no noise floor, stability margin, key-only list decoder, or probe restriction is imposed. Both shared and independent axis-specific bits are treated. The necessary laws below hold from $T_0=2^{16}$ (indeed some hold for any $T\ge2$); the explicit entropy bound is not always positive. A new signed spherical construction proves one-read success for fixed $M=5,6,7,8,9,10,11$, respectively from $m_0=16,16,16,16,18,25,28$, with $d_v=M R_m$ where $R_m$ is specified in §4 and $d_v<\sqrt T$ at these thresholds. For fixed $M=12,13$ there are additionally randomized subset escapes from $m_0=33$ at error $<0.09$ (not arbitrarily small error). This is a purely record-local shared cache, so identical local/deep fields also make any previous-chunk blend an identity; no chunk computation, buffer read or suffix is used. In particular at $T=2^{17}$, $M=8$ needs only $d_v=136$. The thresholds $2^{25}$, $2^{28}$ and $2^{33}$ for the larger fixed-axis counts are very large to non-practical, not claims about installed LLMs. The fixed-matrix subproblem with arbitrary full-rank dense $W$, and the unrestricted one-read lower bounds or escapes for $M=m^2,m^3$, remain unresolved. No complete capacity law is claimed.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample first: fixed weights and the rounding trap

Write labels as $a_t^{(j)}=\pi_j(t)\in[T]$, target position $i(j,u)=\pi_j^{-1}(u)$ and answer $b_{ju}=y_{i(j,u)}^{(j)}$ (or $y_{i(j,u)}$). In the fixed-matrix one-axis subproblem the read is $\operatorname{round}_p(\sum_t W_{ut}V_t)$ with $W$ stochastic and fixed independently of the records. The following tests do **not** assume an input-independent value map; the value map can see the complete local record.

* **Uniform pooling is genuinely possible at linear bit width.** Use signed integer words, $b=8m$ bits per packed answer, $d_v=\lceil T/b\rceil$. With label $a$ and bit $y$, put $T\,2^{(a-1)\bmod b}y$ in coordinate $\lfloor(a-1)/b\rfloor$, zero elsewhere. A uniform average gives the exact bit-packed answer array, with no carry collision because labels form a permutation. Largest value is below $T^9$ and fits $p$. Repeat per axis, including for shared payload. This is a legal local encoder, but not a polylogarithmic-width asymptotic escape. Its rank-one lower bound in §2 matches its bit rate.
* **Sparse positional routing does not solve random permutation retrieval.** If the fixed matrix can depend on the independent public seed but not the input, then for every $u,t$ correctness on two inputs differing only at the target payload implies $\Pr_R[W_{ut}=0]\le2\varepsilon$. Indeed both rounded responses are identical on that event and the sum of the two error probabilities there is at least its probability. In particular expected row support is at least $(1-2\varepsilon)T$. This is an exact locality statement, not an assumption that small nonzero weights can be ignored.
* Random weighted signs, Count-Min and polynomial features can encode local labels, but estimating a rare label from a dense signed mixture faces interference from other records. A variance calculation for a particular sketch is not a lower bound against all encoders and decoders. In particular exact rounding can exploit arithmetic rather than signal strength.
* With uniform weights, $V_t=T y_t$ and integer rounding, the returned sum is exact, so its parity can depend on every record. For a single predetermined label $u_0$, the local map $V_t=T y_t\mathbf1_{a_t=u_0}$ retrieves its bit exactly with target weight $1/T$. Neither example answers all queries at small width. Both invalidate a proof that requires concentrating the mass on the target or approximates a head by a small number of sampled records.

### 1.1 Arbitrarily small numerical-rank perturbations can carry T bits

This exact fixed-matrix example addresses **position-indexed bits** (identity permutation), not arbitrary-permutation lookup. It is an obstruction to replacing exact matrix rank with numerical rank without a margin hypothesis.

For even $T$ choose $b_t\in\{0,1\}$ with exactly $T/2$ ones. Let $0<\delta<1/(4(T+1))$ be arbitrary, $W=(1-\delta)\mathbf1\mathbf1^\top/T+\delta I_T$. This is strictly positive, stochastic, and at operator-norm distance $\delta$ from a rank-one matrix. Use the two integer value coordinates $T y_t$ and $T y_t+b_t$, with nearest-integer rounding. Let $S=\sum_t y_t$. Query $u$ returns first coordinate $S$ since its unrounded value is $S+\delta(T y_u-S)$. The second is
$$
S+\tfrac12+\delta(T y_u-S+b_u-\tfrac12).
$$
If $0<S<T$, the parenthesis is $\ge1/2$ at $y_u=1$ and $\le-1/2$ at $y_u=0$. The perturbation is smaller than $1/4$ in magnitude. Consequently the second rounded coordinate equals $S+y_u$; for $S=0,T$ infer the answer from $S$ alone. No tie-breaking rule matters at a mixed payload. Values are ordinary polynomial-range integers; no high-exponent stored word is used. All $T$ independent bits can thus be recovered from their respective reads no matter how small the nonzero singular values of $W$ are. For this fixed-matrix subproblem $W$ is allowed arbitrary real entries. It is not asserted that this particular matrix is realizable by $d_k=2m$ softmax.

This example is decisive against an approximate-rank proof with no rounding clearance. Rank-one and arbitrarily close full-rank positive matrices need not have comparable exact output information. In the actual attention model, dense exact-real softmax and subsequent deterministic rounding must be retained.

## 2. An unconditional response-arrangement capacity law

The invariant is the number of rounded response patterns supported by the exact row space of the read matrix, **not** an assumption that the reader has a query-independent small table. The result holds for arbitrary nonlinear values and readouts, including arbitrary record-local encoders; it even permits nonlocal value construction. It does not imply a universal low rank for the exponential kernel.

### 2.1 A self-contained arrangement lemma with ties

For a real matrix $W\in\mathbb R^{Q\times T}$ of rank $r$, let each scalar be rounded by an ordinary monotone quantizer with at most $2^p$ outputs. Allow each query coordinate its own quantizer (the same bound applies). Then the number of possible rounded vectors $\operatorname{round}_p(Wv)$, over **all real** $v\in\mathbb R^T$, is at most
$$
\mathcal A(B,r)=\sum_{a=0}^r 2^a\binom Ba,\qquad B=Q(2^p-1).
\tag{1}
$$
In particular $\log_2\mathcal A(B,r)\le r\log_2(1+2B)\le r(p+\log_2 Q+2)$.

**Proof.** Identify the column space of $W$ with $\mathbb R^r$. Each rounding boundary of each coordinate pulls back to an affine hyperplane (possibly empty or all of the space, which contributes no split). Intersections of prescribed strict sides and equalities are relatively open convex cells. A fixed tie rule determines the rounded response on each cell, including lower-dimensional cells. Let $F(B,r)$ bound the number of nonempty sign patterns including the equality sign. Adding one hyperplane either leaves a cell one cell or, if its relative interior crosses the hyperplane, splits it into two relatively open halves and their intersection, an increase of two. Cells meeting the new hyperplane in their relative interiors inject into the patterns of the old hyperplanes restricted to that hyperplane. Therefore $F(B,r)\le F(B-1,r)+2F(B-1,r-1)$, with $F(0,r)=F(B,0)=1$. Induction by Pascal's identity proves (1); coincident hyperplanes or affine degeneracies only reduce the count. The logarithm bound follows from $\binom Ba\le B^a$ and the binomial expansion of $(1+2B)^r$. This argument counts exact ties and does not discard an arbitrarily thin cell. For $d_v$ coordinates the count is at most $\mathcal A(B,r)^{d_v}$, whether or not the coordinates have dependent values.

### 2.2 Entropy consequence for all fixed stochastic matrices

Let $h_2$ denote binary entropy in bits. For any input distribution and answer array $b\in\{0,1\}^Q$, public seed $R$ independent of the input, and per-input error at most $\varepsilon$, evaluate all queries conceptually at the same seed. Private decoder randomness may be included in $R$ (a separate tape per possible query is allowed), independently of the input. If $\widehat b$ is the resulting array, then
$$
H(b\mid \widehat b,R)\le\sum_u H(b_u\mid\widehat b_u,R)\le Qh_2(\varepsilon).
\tag{2}
$$
For the last inequality write the unknown bit as the known estimate xor its error indicator, and use concavity of binary entropy. No assumption of simultaneous success is needed.

For fixed matrices $W_R$ independent of the actual input, (1) and (2) give the necessary law
$$
d_v\,\mathbb E_R\log_2\mathcal A\bigl(Q(2^p-1),\operatorname{rank} W_R\bigr)
\ \ge\ H(b)-Qh_2(\varepsilon).
\tag{3}
$$
For the one-axis fixed-matrix task choose a public fixed permutation and independent fair payload bits; $Q=T$, $H(b)=T$. Thus
$$
d_v\,\mathbb E_R\operatorname{rank}(W_R)
\ge\frac{(1-h_2(\varepsilon))T}{p+m+2}.
\tag{4}
$$
For rank one and stochastic $W$, every row is identical (nonzero proportional rows with sum one); use directly the $d_vp$ bits of one rounded output in (2), giving $d_vp\ge(1-h_2(\varepsilon))T$. At $\varepsilon<1/10$, $h_2(\varepsilon)<1/2$, so both right-hand sides can use $1/2$ instead of $1-h_2(\varepsilon)$. The elementary inequality $h_2(1/10)<1/2$ follows from $10^{10}<2^5 9^9$.

There is also a **hereditary** version of (4): for any $U,I\subset[T]$ with $|U|=|I|=s$, choose a fixed bijection sending rows $I$ to labels $U$, fix data outside $I$, and vary independent payloads in $I$. Each read row in $U$ is a fixed offset plus a column-space vector of $W_{U,I}$. Hence
$$
d_v\,\mathbb E_R\operatorname{rank}(W_R[U,I])
\ge\frac{(1-h_2(\varepsilon))s}{p+\log_2 s+2}.
\tag{5}
$$
Offsets need not be representable words for the arrangement proof. These constraints apply to every fixed matrix, but generic dense full-rank matrices can satisfy all of them. They are necessary, not sufficient, for permutation lookup. In particular, (3) does not settle the arbitrary full-rank fixed-matrix subproblem at polylog width.

### 2.3 Content-dependent key leakage and adaptive reads

Let $K=(K_1,\ldots,K_T)$ now be an arbitrary input-dependent key array. At a fixed seed and key array all the $Q=MT$ query vectors of the one-read model are public and their exact softmax matrix $W_{K,R}$ is fixed. Conditional on $K,R$, vary the input values without restriction. By (1), the conditional entropy of the rounded responses is at most $d_v\log_2\mathcal A(B,r(K,R))$. Also $H(K\mid R)\le T d_kp$. Subadditivity and (2) yield
$$
T d_kp+d_v\mathbb E_{K,R}\log_2\mathcal A(B,r(K,R))
\ge H(b)-MT h_2(\varepsilon).
\tag{6}
$$
The expectation uses the chosen input distribution and the independent seed. One can replace the first term by the actual $H(K\mid R)$, not a bound on total cache size. No restriction on value dimension or nonlinear local decoding was used.

Two input distributions:
1. Independent axis payloads: set all permutations to identity and all $MT$ payloads to independent fair bits. $H(b)=MT$.
2. Shared payload: fix a deterministic balanced vector with $T/2$ ones; take independent uniform permutations in all axes. Each answer vector is independently uniform on the balanced binary strings, so $H(b)=M\log_2\binom T{T/2}\ge M(T-\log_2(T+1))$, since the middle binomial coefficient is the largest of the $T+1$ coefficients summing to $2^T$.

Both imply (with the tiny shared-payload correction conservatively included)
$$
d_v\,\mathbb E r(K,R)\ge
\frac{MT(1-h_2(\varepsilon))-M\log_2(T+1)-T d_kp}
{p+m+\log_2 M+2}.
\tag{7}
$$
When the numerator is negative the inequality is simply uninformative. At $M=m^2$, charging keys their full bit capacity makes this bound vacuous. At $M=m^3$ the displayed bound is already positive from $m=44$ using $h_2(\varepsilon)<1/2$; for $m\ge96$, $d_kp/M=20/m+64/m^2<1/4$; the numerator is at least $MT/5$ for both distributions. The threshold $2^{96}$ is explicitly not practical. For arbitrary polylog value width this is a genuine necessary **large exact response rank** (at least $T$ divided by a polylogarithm when $d_v$ is polynomial in $m$), not a forbidden total-old-input cut. It allows value surplus and keys that encode payloads.

For adaptive reads over the same frozen shared cache, fix the seed and consider the decision trees for all $MT$ input queries. A rounded response has at most $2^{d_v p}$ possibilities, so there are at most $Q'=MT\sum_{a=0}^{L_{\rm dec}-1}2^{a d_vp}$ query nodes, even if query coordinates are arbitrary reals. If queries are themselves $p$-bit words as in Phase 4, we can cap $Q'$ at $2^{d_kp}$ regardless of depth. After conditioning on $K,R$, retain only queries obeying the score bound for that key array. Every legal actual query is a row of this analytical table, and its answer determines the next query. This counting device is not an assumption that the network computes a small table. Equation (6) holds with $B=Q'(2^p-1)$ and $r$ the rank of the corresponding matrix: replace the denominator in (7) by $p+\log_2 Q'+2$. It is a weak necessary condition, not a matching depth lower bound.

### 2.4 Exact softmax rank is not controlled by key dimension or logit range

Even with ordinary fixed-point keys/queries and one active coordinate, take $t,u\in[T]$ and $k_t=t/T$, $q_u=u/T$ (pad to $2m$). Scores are $ut/(T^2\sqrt{2m})\le1$. The unnormalized matrix has entries $x_u^t$, $x_u=\exp(u/(T^2\sqrt{2m}))$, and each square submatrix is nonsingular. Indeed a nonzero polynomial with $s$ distinct nonnegative integer exponents has at most $s-1$ distinct positive roots: divide by the least monomial, differentiate, and induct using Rolle's theorem. The derivative has at most $s-1$ monomials; the one-monomial base is immediate. A singular submatrix would produce at least $s$ distinct positive roots. Row normalization multiplies each row by a nonzero scalar and preserves every such rank. This is an exact real-arithmetic argument, not a numerical determinant test.

Thus even all hereditary rank constraints (5) permit tiny-dimensional attention logits. Combining this fact with §1.1 makes the precise remaining obstacle visible: exact rank can be maximal at arbitrarily small scores, and replacing it by numerical rank without controlling rounding can lose the very bits used by a reader. No universal fixed-matrix impossibility follows from (1)–(7).

## 3. An unconditional routing-entropy inequality (not a retrieval lower bound)

This law applies to the actual normalized weights, with **no assumption that successful decoding requires a key-only list**. Choose independent uniform $\pi_j$, any payload distribution, and public seed $R$. Let $J,U$ be independent uniformly chosen axis and label, and $I=\pi_J^{-1}(U)$. Given $K,R,J,U$ the one-read weights $w_t$ are prescribed by the exact softmax. Since binary relative entropy (and its finite-alphabet version) is nonnegative, conditional cross entropy dominates conditional entropy:
$$
\mathbb E[-\log_2 w_I]\ge H(I\mid K,R,J,U)
\ge \frac{M\log_2(T!)-T d_kp}{MT}.
\tag{8}
$$
For the second inequality, summing the conditional entropies of all inverse labels dominates the conditional joint entropy of all permutations. The latter is at least their initial entropy $M\log_2(T!)$ minus $H(K\mid R)$. This remains true if the keys depend on payloads, and if the value map stores the full labels. Using $\sum_{t=1}^T\ln t\ge\int_1^T\ln x\,dx$, this implies
$$
\mathbb E[\log_2(Tw_I)]\le \log_2 e+d_kp/M.
\tag{9}
$$
The inequality actually holds for any normalized distribution computed from the keys and late query, not merely softmax.

For a tail form, compare the true joint law of $(K,R,J,U,I)$ with the reference law preserving $(K,R,J,U)$ but drawing $I$ uniformly and independently. Their relative entropy is $m-H(I\mid K,R,J,U)\le\log_2 e+d_kp/M$. Let $E=\{w_I\ge T^{-\alpha}\}$, $0<\alpha<1$. Under the reference law its probability is at most $T^{\alpha-1}$, since weights sum to one. Grouping the probability terms into $E$ and its complement (the log-sum inequality) gives $D(P\|Q)\ge P(E)\log_2(1/Q(E))-h_2(P(E))$. For completeness the log-sum inequality is Jensen's inequality for $x\ln x$ under the reference weights within each group. Thus
$$
\Pr(w_I\ge T^{-\alpha})\le
\min\left(1,\frac{1+\log_2 e+d_kp/M}{(1-\alpha)m}\right).
\tag{10}
$$
For $M=m^2$, $d_kp/M=20+64/m$; for $M=m^3$, it tends to zero as $20/m+64/m^2$. The probability tends to zero in either regime for any fixed $\alpha<1$. In particular most random queries have weight less than $T^{-1/2}$ asymptotically. The constants are explicit; there is no useful high-probability numerical claim at modest $m$ when the right side is at least one.

This routing-entropy law is stronger in interpretation than a conditional assumption of successful list routing: it bounds the weights the head actually computes, whether or not it uses them for lookup. It is **not** a lower bound on final bit accuracy. Removing the target leaves the same other-record mixture in a record-local model, and upon changing the target record, the unrounded head outputs can differ by at most $2T^{D_0}(w_I+w'_I)$ in maximum norm. Indeed each output differs from the common other-record average by at most twice the value bound times its target weight. The polynomial range and exact $p$-bit rounding do not make this difference inaccessible; §1 gives explicit rare-weight arithmetic witnesses. No approximation or discarded tiny weight is justified by (8)–(10).

For adaptive reads the query can contain information from values already read. The conditional entropy proof for a first query then cannot simply be repeated *as if* later query vectors were determined by keys alone. Including prior responses as extra information is possible, but their bit capacity is substantial and (10) no longer controls routing in the same way. This is a distinct obstacle to a constant-read lower bound.

## 4. Single-read signed spherical escape beyond four axes

Phase 4 used a union bound on the worst distractor and required the target to dominate the total unsigned weight. That is not necessary for a bit. Here the local value vector contains several independent signed replicas per axis, and the nonlinear decoder demodulates them with the queried label's signs. This changes the relevant quantity to **sum of squared relative weights**, with an explicit improvement in the number of axes at the same $d_k,A,p,D_0$. No unnormalized head output is required.

### 4.1 Geometry and the finite encoder

For fixed $M\in\{5,6,7,8,9,10,11\}$ take $n=\lfloor2m/M\rfloor\ge3$ (the dimension per axis; $T$ remains context length). For each axis $j$, let $c_j(a)$ be a public random approximately uniform spherical address in $\mathbb R^n$ for every label $a$. Only pairwise independence between distinct labels is needed. Use exactly the short-seed construction from Phase 4 §5.4: a public uniformly random affine map of the $m$ binary bits of $a-1$ to $32mn$ bits, divided into $n$ equal parts. Distinct label words are independent uniform since a nonzero binary difference is mapped uniformly by a random linear map and the offset is uniform. Each part is a midpoint in a dyadic uniform grid; apply an ordinary standard-normal quantile, normalize the vector and round each coordinate to grid $\Delta=2^{-(m+12)}$. Approximate the quantile by rational values within $2^{-8m}$ on the clipped interval described below. If the vector is zero use a fixed unit vector. The finite public random bits can be generated in advance independently of the records. There is no data-dependent codebook or oracle.

The key of record $t$ is the concatenation of the $M$ blocks $c_j(a_t^{(j)})$, zero padded to $2m$. Query $(j,u)$ has only block $j$ nonzero, equal to $98m\sqrt{2m}\,c_j(u)$ rounded to the same grid. Use $p=10m+32$ signed fixed-point bits, including $m+12$ fractional bits, for coordinates and output. All keys and queries fit this word. They have magnitude below $T^{10}$, and the least nonzero grid magnitude is no smaller than $T^{-10}$ at $m\ge16$.

Here is the quantitative coupling, repeated to keep the changed score coefficient auditable. For the probability proof only, fill in independent uniform bits inside each dyadic midpoint cell; the ideal Gaussian vector gives a uniform direction by rotational invariance. Per label, the chance of any coordinate exceeding $\sqrt{8m}$ or of norm below $2^{-m}$ is at most $2n e^{-4m}+(2^{1-m})^n$. The first follows by the exponential Markov bound on each centered unit Gaussian; the second by the density bound on each coordinate in an interval of length $2^{1-m}$. Union over the queried axis's $T$ labels gives at most $4m2^{-3m}+2^{3-2m}<10^{-4}$ for $m\ge16,n\ge3$. Full independence across all labels is unnecessary; couple each pair of midpoint words by independent subcell fills.

Put $R_0=\lceil\sqrt{8m}\rceil$. On $[-R_0-1,R_0+1]$ the normal density exceeds $e^{-6m}$ for $m\ge16$. On the good event the midpoint quantile is in this interval and its error from the ideal is at most $2^{-32m}e^{6m}<2^{-22m}$. One finite implementation bisects this clipped interval using rational bounds on the normal CDF (integrate the Taylor series for $e^{-x^2/2}$; the remainder with $100m$ terms at $x^2/2\le6m$ is at most $(6m)^{100m}/(100m)!$ before integrating). Enclose the Gaussian normalization using rational bounds for $\pi$ and a square-root bisection. The CDF can be enclosed to $2^{-20m}$; an ambiguous bisection comparison then already puts the clipped quantile within $2^{1-20m}e^{6m}<2^{-8m}$ of the test point. This uses finite local computation with polynomially many bits, not a length-$T$ stored table. Normalization of the resulting rational vector and rounding can use exact comparisons of squares of rationals. Query scaling has the same algebraic rounding implementation.

On the good event the error in each normalized, rounded block is bounded in Euclidean norm by
$$
e_m=2^{-m/2-10}.
$$
Indeed normalization magnifies a coordinatewise perturbation $2\cdot2^{-8m}$ by at most $2/\|x\|\le2^{m+1}$, and final nearest-grid rounding has norm at most $\sqrt n\Delta/2$; their sum is bounded by $e_m$ (use $n\le2m,m\ge16$). On all seeds the rounded blocks have norm within $\sqrt n\Delta/2$ of one. If $s_t$ denotes the actual scaled dot product and $z_j(a)$ the ideal unit direction, then on the good event
$$
|s_t-98m\langle z_j(u),z_j(a_t^{(j)})\rangle|
\le98m(2e_m+e_m^2)+\Delta(1+e_m)/2 < 1/64.
\tag{11}
$$
The last bound holds at $m=16$ and decreases thereafter, using $m2^{-m/2}$ decreasing. Even on a bad seed, the all-seed bound $98m(1+\sqrt n\Delta/2)^2+\Delta(1+\sqrt n\Delta/2)/2<100m$ holds. Thus we do not violate the score budget on the seeds on which correctness is not guaranteed. The p-bit output grid and ordinary ranges are the same in all cases.

### 4.2 Signed readout and variance certificate

Let $r$ be the number of replicas. Draw public signs $\sigma_{jh}(a)\in\{\pm1\}$ for $1\le h\le r$, with pairwise independent signs across distinct labels and independent affine sign maps across $h,j$, independently of the spherical maps. For example an independent random affine binary functional of the label bits gives each sign. Record $t$ stores in its $(j,h)$ value coordinate
$$
V_{t,jh}=\sigma_{jh}(a_t^{(j)})(2y_t^{(j)}-1).
$$
For shared payload replace $y_t^{(j)}$ by $y_t$. This is a local encoding of width $d_v=Mr$, only signed unit values. Let $i=i(j,u)$ be the unknown target. The reader takes the sign of the sum of the $r$ rounded output coordinates for axis $j$ after multiplying each by $\sigma_{jh}(u)$. A zero sign is resolved arbitrarily. This is one softmax read and local readout; it does not compute or know $i$ or its weight.

To analyze the read, divide the unrounded averaged demodulation by the positive target weight $w_i$. Its result equals $(2y_i^{(j)}-1)+Z$ where
$$
Z=\frac1r\sum_{h=1}^r\sum_{t\ne i}
 e^{s_t-s_i}\sigma_{jh}(u)\sigma_{jh}(a_t^{(j)})(2y_t^{(j)}-1).
$$
Conditioning on the address maps, auxiliary Gaussian subcell fills and the fixed input, $Z$ is centered and has variance $r^{-1}\sum_{t\ne i} e^{2(s_t-s_i)}$. Within a replica the cross terms for distinct distractor labels vanish (the target sign squares to one); between replicas independence kills the mixed terms. This needs only pairwise label independence, not Gaussian noise or stochastic payloads.

On the spherical good event (11), the relative weights squared satisfy
$$
e^{2(s_t-s_i)}\le e^{1/16}\exp[-196m(1-\langle z_j(u),z_j(a_t^{(j)})\rangle)].
$$
Also $w_i\ge1/(2T)$ since every score exceeds the target score by at most $1/32$. The averaged demodulation incurs rounding error at most $\Delta/2$ before dividing by $w_i$, hence normalized error at most $T\Delta=1/4096$. Chebyshev conditioned on the address maps proves that failure probability (over signs) on good maps is at most the conditional variance divided by $(1-1/4096)^2$. We can bound the expectation of the nonnegative ideal sum without conditioning on goodness, using pairwise uniform independent ideal directions. With $X$ the first coordinate of the uniform sphere in $\mathbb R^n$, this yields
$$
\Pr(\text{failure})<10^{-4}+\frac{9}{8r}\,T\,\mathbb E[e^{-196m(1-X)}].
\tag{12}
$$
Here $e^{1/16}\le16/15$ and $(16/15)(4096/4095)^2<9/8$. The improvement over the unsigned union bound is essential: the scale in the exponential is doubled and independent sign replicas reduce residual interference by $r$. No assumption that the largest score is unique is needed.

### 4.3 Explicit integer/rational parameter law

Set $\lambda=196m$. The spherical marginal density is
$$
\frac{\Gamma(n/2)}{\sqrt\pi\,\Gamma((n-1)/2)}(1-x^2)^{(n-3)/2},
\quad -1<x<1,
$$
from integrating the radially symmetric Gaussian in spherical coordinates (normalize with the beta integral, obtained by separating the two Gaussian radial variables). With $u=1-x$, use $1-x^2\le2u$, valid with the nonnegative exponent since $n\ge3$, and extend the integral to $u=\infty$. The gamma integral gives
$$
T\,\mathbb E[e^{-\lambda(1-X)}]\le
T\frac{\Gamma(n/2)2^{(n-3)/2}}{\sqrt\pi\lambda^{(n-1)/2}}\le B_m.
\tag{13}
$$
Use the following explicit **positive rational square** for $B_m^2$, depending on parity of $n$:
$$
\begin{array}{ll}
n=2h+1:& B_m^2=\left(\dfrac{T(2h)!}{2^{h+1}h!\lambda^h}\right)^2,\\[4pt]
n=2h:& B_m^2=\dfrac{T^2 2^{2h-3}((h-1)!)^2}{3\lambda^{2h-1}} .
\end{array}
$$
The odd formula follows from $\Gamma(h+1/2)=(2h)!\sqrt\pi/(4^h h!)$; the even bound uses $\pi>3$. These evaluations follow by integration by parts of the gamma integral and the Gaussian integral. Set the integer
$$
R_m=\max(m,\lceil14B_m\rceil),\qquad d_v=M R_m.
\tag{14}
$$
The ceiling is decided exactly by integer squared comparison, not numerical gamma evaluation. Then (12) is below $10^{-4}+9/112<0.081$. This covers both payload conventions and each fixed input/query, because permutation labels are distinct and the argument never averages input payloads. The outputs need only correct sign, not an approximately one-hot distribution.

**All subsequent lengths.** For $m\mapsto m+M$, $n\mapsto n+2$ with its parity unchanged. Direct division of (13)'s two formulas gives
$$
\frac{B_{m+M}}{B_m}
=\frac{2^M n}{196(m+M)}
 \left(\frac m{m+M}\right)^{(n-1)/2}.
\tag{15}
$$
For $M\le9$ the ratio is below one using $n\le2m/M$ and $2^{M+1}<196M$ (for the listed $M$). For $M=10$, $m\ge2M$, use $(n-1)/2\ge m/M-1\ge1$, Bernoulli's inequality to bound the power by $1/(2-M/m)\le2/3$, and $2^{M+1}(2/3)<196M$. For $M=11,m\ge5M$, the same exponent and $\ln(1+x)\ge x/(1+x)$ bound the power by $e^{-(m-M)/(m+M)}\le e^{-2/3}$. Now $2^{12}/(196\cdot11)<1+2/3+(2/3)^2/2+(2/3)^3/6<e^{2/3}$. This proves (15) decreases on every residue ray starting in the declared ranges. In particular $B_m$ stays bounded, $R_m=O(m)$, and $d_v p/(Mm)\to\infty$. The width is $o(\sqrt{T})$.

The following table gives **sufficient**, not claimed minimal, finite thresholds. For $M\le10$ the script checks $d_v^2<2^m$ on the $M$ consecutive integers from $m_0$. For $M=11$ it checks all integers from 28 through 65; the monotone residue argument begins at 55. In each residue class after monotonicity starts, the width increases by at most a factor $(m+M)/m$ at the next step (because $B_m$ decreases), whereas $\sqrt T$ increases by $2^{M/2}$, so the base checks propagate.

| Fixed axes $M$ | $m_0$ | Width at first certified length | Status |
|---:|---:|---:|---|
| 5 | 16 | 80 | one read |
| 6 | 16 | 96 | one read |
| 7 | 16 | 112 | one read |
| 8 | 16 | 128 | one read; width 136 at $m=17$ |
| 9 | 18 | 162 | one read |
| 10 | 25 | 300 | one read |
| 11 | 28 | 2068 | one read, very large length |

For any smaller prescribed fixed positive error, replace 14 in (14) by a sufficiently large constant, and increase $m_0$ until the Gaussian bad-event bound is below half the prescribed error and the finite width fits. The entire result remains asymptotically record-local and polylogarithmic. There is no general claim for all fixed-axis counts. Section 4.5 below gives a genuine failure theorem for this direct signed construction at $M\ge12$; it is not a failure theorem for arbitrary record-local encoders.

### 4.4 Twelve and thirteen axes at the stated error budget

A separate permitted randomized construction chooses 11 of the $M=12$ or $13$ axes uniformly as a public subset; it uses the previous construction on these 11 axes and guesses a fair bit if the queried axis is not selected. Use $r=\max(m,\lceil80B_m\rceil)$ for the 11-axis geometry, pad value width to $d_v=Mr$, and take $m\ge33$. Equations (12)–(15) now give selected-axis failure $<10^{-4}+9/640<0.0142$. Per fixed input and query the full failure is below
$$
\frac{M-11}{2M}+\frac{11}{M}\left(10^{-4}+\frac9{640}\right)<0.09.
$$
The script checks every width from 33 through 65 for this padded 13-axis case; monotonicity after 55 propagates them. This is not a solution with arbitrary $\varepsilon\downarrow0$ (the omission fractions themselves contribute $1/24$ and $1/13$). It is explicitly a randomized result in the question's permitted $\varepsilon<1/10$ range. Extrapolating this trick to $M\to\infty$ would give error approaching $1/2$, so it does not resolve growing axes.

The direct one-read escapes for $M\le11$ and randomized 12/13-axis extension require no prefill interactions. They apply to the typed frozen shared cache of reusekv/sharekv/YOCO, but they are not claims about the optimization or specific mandatory normalization and projection parameterizations of a stock checkpoint. For $L=M$ fixed in these ranges they also defeat a proposed general expressive separation from the per-layer axis-specialized baseline at the specified error tolerance. For $M=m^2,m^3$ decoupled from a constant number of reads, no such baseline success at $L_{\rm dec}=1$ is assumed.

### 4.5 A sharp asymptotic boundary of this direct signed spherical family

This is a **family-specific failure theorem**, not a lower bound for arbitrary shared keys or arbitrary nonlinear decoders. Fix an integer $M\ge12$, keep the block directions, $98m$ coefficient, affine sign maps, grid rounding, and signed-average readout from §4.1–4.2, but allow *any* positive integer replica count $r=r(m)$ growing polynomially in $m$. Then at all sufficiently large $m$ this particular reader cannot have per-input error $<1/10$, even though every label still fits in its record's local value capacity. Together with §4.3 this establishes a cutoff between 11 and 12 **for this explicit direct scheme** (not for the random-subset modification).

To see why large variance is a genuine failure and not just an upper-bound artifact, take fixed permutations and independent fair payload bits (shared across axes if desired). Fix one query. The affine address construction actually has *three*-wise independent label words: any three distinct bit vectors are affinely independent over $\mathbb F_2$ because the two distinct nonzero differences are linearly independent. After independent subcell fills the same holds for ideal directions. Conditional on the queried direction, distractor directions are pairwise independent uniform directions. Their ideal squared relative weights lie in $[0,1]$; let their sum be $S_0$, and put $\mu=\mathbb E[S_0\mid z_j(u)]=(T-1)\mathbb E e^{-196m(1-X)}$. Pairwise independence gives $\operatorname{Var}(S_0\mid z_j(u))\le\mu$, hence $\Pr(S_0<\mu/2)\le4/\mu$.

We need a **lower** certificate complementary to (13), not its upper bound. Let $a=(n-1)/2$, $b=(n-3)/2=a-1$. In the spherical integral restrict $u=1-X$ to $[0,1/100]$. Then $1-X^2=2u(1-u/2)\ge2u(199/200)$. Relative to the full gamma integral of $u^{a-1}e^{-196m u}$ on $[0,\infty)$, the omitted gamma mass is at most $100a/(196m)\le25/(49M)<1/20$ by Markov's inequality using the mean $a/(196m)$. The density normalization is exact. Consequently
$$
\mu\ge H_m:=(1-1/T)\frac{19}{20}
 (199/200)^{(n-3)/2} B'_m,
\tag{16}
$$
where $(B'_m)^2=B_m^2$ for odd $n$, and for even $n$ it is the even formula of §4.3 with denominator $4$ instead of $3$ (since $\pi<4$). All squared comparisons involving $H_m$ are rational. The **explicit sufficient finite condition** for the failure estimate below is
$$
m\ge16,\qquad n\ge3,\qquad H_m^2\ge(128r)^2 .
\tag{17}
$$
This avoids asymptotic or numerical estimates at the proposed length.

For every fixed $M\ge12$, $H_m$ increases exponentially along each residue ray eventually: use (15) for $B'_m$ with either parity, the extra factor $199/200$ as $n$ increases by 2, and the increasing factor $1-1/T$. For $m\ge20M$, use $n\ge2m/M-1$, $(m/(m+M))^{(n-1)/2}\ge e^{-1}>1/3$, and $(2m/M-1)/(m+M)\ge39/(21M)$. This gives
$$
\frac{H_{m+M}}{H_m}>
\frac{199}{200}\frac{2^M\,39}{196\cdot21\cdot3\,M}>\frac{21}{20},
$$
where the last rational inequality holds at $M=12$ and increases thereafter. Hence (17) holds eventually for every polynomial $r(m)$. For instance for $M=12,r=m$ it holds at $m=203$ and for all $m\ge385$ (check the 12 base lengths from 385 to 396 and use $H_{m+M}/H_m>21/20\ge(m+M)/m$). These are explicit nonphysical context lengths, not a practical failure prediction from a conservative lower certificate.

On the address good event in (11), the squared actual relative weights are at least $(15/16)$ of their ideal counterparts, since the exponent error is less than $1/16$ and $e^{-1/16}\ge15/16$. On $S_0\ge\mu/2$, the sum of actual squared relative weights $S$ is at least $15\mu/32\ge60r$ under (17).

Next condition on address maps and the good sum event. For each distractor put
$$
C_t=\frac1r\sum_{h=1}^r\sigma_{jh}(u)\sigma_{jh}(a_t^{(j)}).
$$
For each replica the products for two distinct distractors are independent fair signs: they are the linear functional on the two distinct nonzero binary differences. Independence across replicas thus makes the $C_t$ pairwise independent, with $\mathbb E C_t^2=1/r$ and $|C_t|\le1$. With relative weights $v_t=e^{s_t-s_i}$, the conditional variance over the random nuisance payloads of $Z=\sum_{t\ne i}v_t C_t(2y_t-1)$ is $V=\sum v_t^2 C_t^2$. Over sign maps, $\mathbb E V=S/r\ge60$, and
$$
\operatorname{Var}(V)\le(16/15)\mathbb E V
$$
because $v_t^2<e^{1/16}\le16/15$, $C_t^4\le C_t^2$, and the terms are pairwise independent. Hence $V\ge30$ except with probability at most $(64/15)/60=64/900$. Combined with $\Pr(S_0<\mu/2)\le4/128$ and the Gaussian good-event failure $<10^{-4}$, the probability of good maps, good ideal sum, and $V\ge16$ exceeds $5/6$ (union bound $10^{-4}+1/32+64/900<1/6$).

Finally condition on these maps and signs. Independent fair nuisance payloads give $\mathbb E Z^4\le3V^2$ by expanding the fourth power (terms with an odd multiplicity vanish). For any $b^2<V$, Cauchy–Schwarz applied to $Z^2\mathbf1_{|Z|>b}$ gives $\Pr(|Z|>b)\ge (1-b^2/V)^2/3$. With $b=1+1/4096$, $b^2<2$, and $V\ge16$, this bound is at least $(7/8)^2/3$. When $|Z|>b$, one of the two target bits must fail even after rounding, since rounding changes normalized demodulation by at most $1/4096$. The target bit is independent of the nuisance payloads and of keys in this particular encoder; hence conditional average error is at least half the tail probability. Overall average error exceeds
$$
\frac56\frac{(7/8)^2}{6}=\frac{245}{2304}>\frac1{10}.
$$
Thus at least one of the permitted inputs has excessive error. This lower argument does not impose Gaussian additive noise or assume that a variance upper certificate is necessary: random *binary payloads* and pairwise sign independence justify the actual fourth-moment lower tail. It is specific to the displayed encoder and signed-average decoder. A different joint key/value code or a nonlinear decoder using additional statistics is not constrained by (16)–(17).

## 5. Adjudication: what remains genuinely open

| Probe | Exact result | What it does not prove |
|---|---|---|
| All arbitrary data-independent matrices | (3)–(5); sharp linear bit rate at rank one; necessary almost-full support | No lower bound forcing exponential-in-$m$ value width for every dense full-rank matrix |
| Data-dependent shared keys, unrestricted nonlinear decoder | (6)–(7), unconditional response-pattern bound including ties; (8)–(10), true routing-tail law | Large exact kernel rank is attainable at tiny key dimension; small target weights do not rule out arithmetic retrieval |
| Fixed $M=5$ through 11 | Signed spherical construction, one read and surplus width; $M=12,13$ at explicitly limited randomized error | Direct signed scheme fails asymptotically at $M\ge12$ by §4.5; no upper ceiling on arbitrary encoders |
| $M=m^2,m^3$ | Key routing fails to concentrate on most random queried targets; additional response-rank necessity for $m^3$ | Neither a universal bit-accuracy impossibility nor a legal small-width escape |
| Adaptivity | Full query-space arrangement condition; single-read escapes persist | No lower bound separating one, two or any constant number of reads |

**Exact unresolved bottleneck in the fixed-matrix case.** A proof must bound the number of label-specific binary distinctions that can be extracted from a query-dependent weighted sum of arbitrary local codes, with all weights fixed before the input and with finite rounding *after* the sum. The local code can represent a full label and payload; the measurement row depends on the query and may be full rank across queries. For this reason neither an INDEX cut on the old state nor an INDEX cut on a supposedly common read is valid. The polynomial-degree proof for data-independent convolution in [Arora et al., ICML 2024, Theorem F.14](https://raw.githubusercontent.com/mlresearch/v235/main/assets/arora24a/arora24a.pdf) uses bounded-degree layer polynomials and a coefficient message; arbitrary local encoders, query-specific measurements and unrestricted nonlinear decoding do not give that polynomial here. [Bhattamishra et al., NeurIPS 2024, Theorem 1](https://proceedings.nips.cc/paper_files/paper/2024/file/3f630b20b7b3ac76d3a0016fe29b6dc0-Paper-Conference.pdf) establishes logarithmic-width positional index lookup; §1.1 is not an advance on that task's existence, but shows an exact rounding obstruction to numerical-rank arguments. [Kajitsuka–Sato, arXiv:2307.14023, §3.4 and Proposition 1](https://arxiv.org/abs/2307.14023) use real softmax contextual mappings with low-rank weight matrices for universal approximation; their real-valued approximation statement does not give a p-bit rounded, surplus-polylog-width inverse-permutation lookup here. The Phase 4 spherical construction is the immediate source of the address sampler; the signed variance calculation replaces its unsigned cap union argument. Standard arrangement counting, entropy, finite Gaussian sampling and independent signs are not claimed as new mathematical machinery. No literature priority claim is made for the resulting applied inequalities.

A precise next theorem would prove or refute that arbitrary fixed $W$ can implement the *permutation-invariant* local equality extraction at only polylogarithmic value width (as opposed to positional lookup). It must charge the conditional distributions of weighted local contributions, not merely count nonzero coefficients or Shannon bits of an individual record. If one proves that result, the next separate difficulty is conditioning on leaked content keys: the residual label uncertainty is large by (8), but conditional key fibers can couple different records, so they cannot automatically be replaced by independently chosen fixed-matrix inputs. The exact rounding counterexample in §1.1 and the generalized Vandermonde example in §2.4 are mandatory countermodels for such an argument. Neither Wang narrow-head bandwidth nor CPW is used.

**Verdict:** no unrestricted single-read wall proved for $M=m^2$ or $m^3$; no asymptotic growing-axis escape found. No claim that Phase 3–4's logarithmic/sublogarithmic read depth is necessary. Phase 5 yields two unconditional necessary laws in the actual finite-output model and additional constant-depth escapes. These are exploratory technical results, not an S-level breakthrough or a reason to package a new Study. The only verification artifact is the lean script beside this memo; its finite exact checks verify constants and witness arithmetic, not the general analytic arguments by enumeration.
