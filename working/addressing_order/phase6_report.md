# Addressing Order, Phase 6 — exact oblivious-mixture rigidity and the position-dependence boundary

**Regime and verdict: PARTIAL LAW + EXACT BARRIER ISOLATED.** Throughout $T=2^m$, integer $m\ge16$ ($T_0=2^{16}$), $p=10m+32$, $D_0=10$, $\varepsilon<1/10$, and $d_v$ arbitrary (in particular the unresolved $d_vp=o(T)$ regime). The physical model is a public input-independent stochastic real matrix $W_R$, arbitrary record-local encoders $V_t(t,\pi(t),y_t,R)$ in the declared p-bit ordinary polynomial range, exact sum followed by ordinary monotone p-bit rounding, and arbitrary nonlinear individual decoders (fixed ordinary monotone scalar rounding, including nearest-integer/fixed-point). No margin, noise, numerical rank or probe assumption. For *all* position-dependent encoders and arbitrary decoders we prove a new exact row-rigidity/block-rank necessary law, which in particular gives $d_vp=\Omega(T)$ for rank-one plus a bounded number of exact row exceptions (including Phase 5's arbitrarily tiny diagonal perturbation). For position-independent encoders, and more generally arbitrary position-dependent offsets and scalar sign modulations with $G$ centered encoder types, we prove $d_vp=\Omega(T/(KG))$ if each row has at most $K$ distinct effective weights; constant $K,G$ gives matching linear bit order over the class (the uniform construction is the upper bound). We also cover arbitrary real distinct coefficients per row whenever within-type sorting gives bounded exact rank, including an explicit dense nonsingular circulant with $T$ different weights per row. For every W and every local encoder we additionally prove a new payload-orbit necessity: successful retrieval forces a posterior candidate list of O($d_vp$) positions from the array of unsigned centered payload differences; if these have entropy $T\omega$, then $d_vp\ge T2^{-2\omega}/72$. This gives linear bits for a fixed unsigned payload direction per row and polynomial lower bounds for row-dependent polylogarithmically many difference types, with arbitrary real W. A separate **restricted diagnostic**, not a theorem about the unrestricted rounded/nonlinear model, proves a linear width lower bound for arbitrary $W$ and arbitrary position-dependent local encoders with a fixed affine-threshold readout of the unrounded mixture. The general position-dependent $K$-valued case (even unrestricted Hadamard/subset rows) and arbitrary full-rank real $W$ with differing sorted rows remain open; no sublinear escape was found or ruled out there. No Phase 5 transfer is claimed.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample first: what arithmetic and dense mixtures can do

Let $a_t=\pi(t)$, $i(u)=\pi^{-1}(u)$ and $b_u=y_{i(u)}$. Two equivalent ways of specifying random input are independent uniform $\pi$ and row payloads $y_t$, or independent uniform $\pi$ and label payloads $b_u$ with $y_t=b_{a_t}$. The decoder sees its single rounded response and the public seed only.

### 1.1 Uniform-average versus worst-case randomization

For a lower bound it suffices to show that **every** deterministic scheme has excessive average error under uniform $(\pi,y,u)$: condition on the independent public tape and average. Conversely any deterministic scheme with a given uniform-average error at this length can be symmetrized to that per-input randomized error. Independently sample a uniform position permutation $\sigma$, uniform label permutation $\tau$, and independent fair label masks $\xi_a$. Transform row $t$ into position $\sigma(t)$, label $\tau(a_t)$, payload $y_t\oplus\xi_{a_t}$. Permute the rows and columns of $W$ accordingly and run the original local encoder on those transformed fields; decoder invokes query $\tau(u)$ and unmasks by $\xi_u$. For any fixed original input/query, conditional on $\tau$ the transformed permutation is uniform by the random $\sigma$; its payload is independently uniform by the label masks; $\tau(u)$ is uniform. Thus all three marginals have the requisite joint uniform law. This is a legitimate distributional coupling, not a local encoder reading other rows.

Throughout the lower bounds we use only the uniform-average consequence, so they hold with constant per-input randomized error. A coupling depending on the public seed is used only when its input marginal is uniform even **conditional on each seed**.

### 1.2 Escape attempts

| Attempt | Exact mathematical status |
|---|---|
| Uniform packing, position independent | Phase 5's upper bound works exactly at $d_v=\lceil T/(8m)\rceil$: pack the bit into the label's binary slot, multiply by $T$, average, read the requested bit. $d_vp=\Theta(T)$. |
| Knife-edge rank-one plus $\delta I$ | Positional success from Phase 5 is real, but for arbitrary permutations the exact row-rigidity theorem below forces linear bit order, for every $\delta$ (no matter how small). |
| Dense uniform subsets/Hadamard perturbation | Position-independent and sign-modulated common label-code variants cannot evade linear bit order at constant weight count: §3. Unrestricted position-dependent local vectors are not covered by sorting. |
| Real interference alignment / Diophantine digit packing | Exact real output without rounding can encode all records in one scalar (below). This does not yield finite-word lookup. No query-dependent arithmetic decoder exploiting arbitrary full-rank weights was found. |
| Vandermonde and distinct weights | A genuinely full-rank dense matrix with all distinct weights in each row can still have a linear lower bound after sorting (§3.4). Differing sorted weight profiles can have full rank; that case resists the argument. |
| Linear or signed correlation estimators | The exact arbitrary-W MSE law and a separate affine-threshold converse in §5 rule out small width in that family, even with arbitrary local codes and unknown permutation. This is not a reduction of arbitrary nonlinear decoding to a threshold. |

For a concrete unrounded Diophantine/digit escape, take $B=4T+1$, local integer $v_t=2(a_t-1)+y_t$, and weights $w_t=B^{-t}/\sum_s B^{-s}$ identical in every row. Then the exact real output, multiplied by the public normalizing sum, has base-$B$ finite expansion with digits $v_1,\ldots,v_T$. These digits are all strictly below $B-1$, so there is no expansion ambiguity; it encodes the entire input. Values are within ordinary polynomial range, weights are legal stochastic **real** weights. The forbidden resource is the infinite-precision read, not a large stored exponent. With p-bit rounding every decoder sees the same $d_vp$ bits and an independent uniform answer array has $T$ bits, forcing $d_vp\ge (1-h_2(\varepsilon))T$. Different rows might make different arithmetic distinctions; that is the unsolved step, not an excuse to equate a rounded real mixture with a cell probe.

For any arbitrary $W_R$ and local encoder, if $W_{u,t}=0$ the two inputs with target at $t$ and opposite bits there have the same read on that seed. Thus per-input guarantee gives $\Pr_R(W_{u,t}=0)\le2\varepsilon$. In particular most target positions must be sensed. This does not justify discarding small positive coefficients.

## 2. New general exact lower bounds: row rigidity and block rank

The following laws are for the question's **unrestricted nonlinear decoders and arbitrary position-dependent record-local encoders**. They do not assume any lattice algebra or bound on the bit length of $W$. Their structural parameters describe the actual matrix, rather than a numerical approximation.

### 2.1 Response-arrangement lemma with arbitrary offsets

Recall the Phase 5 sign-cell bound: $N$ affine hyperplanes in $r$ dimensions have at most
$$
\mathcal A(N,r)=\sum_{k=0}^r2^k\binom Nk
$$
nonempty strict-side/equality sign cells. Adding a hyperplane splits a formerly relatively open cell into at most three; cells split inject into the old arrangement on the new hyperplane. This gives $F(N,r)\le F(N-1,r)+2F(N-1,r-1)$, with the dimension-zero and no-plane bases equal to one. Pascal induction proves the bound, including ties. Consequently if the unknown part of a vector of at most $T$ query outputs in one coordinate lies in an affine translate of an $r$-dimensional linear subspace, the number of rounded patterns is at most $\mathcal A(T(2^p-1),r)$. An ordinary p-bit monotone scalar quantizer has at most $2^p-1$ affine boundary levels; saturation and fixed tie choice cause no problem. For $d_v$ coordinates the logarithm of the pattern count is at most
$$
d_v r(p+m+2),
\tag{1}
$$
using $\mathcal A(N,r)\le(1+2N)^r$. Offsets may be arbitrary real, even input-dependent **known** constants after conditioning. The rank is exact. This remains true if some tiny nonzero coefficient changes a rounded result by one quantum.

A basic entropy consequence used below: conditioned on any public restrictions fixing the permutation and some payload bits, the other fair bits remain independent if the restriction depends only on the permutation, public randomness, and independent auxiliary coins. If the good query set $J$ is chosen by such a restriction and all targets in $J$ are among the unfixed distinct bits, their conditional entropy is $|J|$. From the bit estimates their conditional entropy is at most $\sum_{u\in J}h_2(e_u)$, where $e_u$ is the corresponding conditional error probability (known bit xor error indicator). The estimates depend only on the rounded outputs and conditioned information. Combining with (1), then averaging and using concavity of $h_2$, yields
$$
d_v(p+m+2)\,\mathbb E r
\ge \mathbb E |J|\left[1-h_2\left(\frac{\mathbb E\sum_{u\in J}e_u}{\mathbb E|J|}\right)\right].
\tag{2}
$$
We will keep the displayed ratio below $1/2$. This uses the answers' entropy on a random hidden set, not a cut through the entire cache.

### 2.2 Row-rigidity law (arbitrary real coefficients, arbitrary position dependence)

**Theorem A.** Suppose for every seed $W=A+E$, where $A$ has exact real rank at most $r$ and each row of $E$ has at most $s\le T/2$ nonzero entries. The decomposition can depend on the seed, and its entries need not themselves be stochastic. For any successful scheme in the stated real rounded model,
$$
\boxed{\ d_vp\,r(s+1)\ge T/48\ }.                 \tag{3}
$$
In particular for $W=(1-\delta)\mathbf1\mathbf1^\top/T+\delta I$ with any real $0<\delta<1$, we obtain $d_vp\ge T/96$, despite its full exact rank and arbitrarily small distance to rank one. This includes arbitrary position-dependent encoders and rules out the positional knife-edge shortcut on permutation retrieval.

**Proof.** Condition on public seed and uniform permutation. Pad the exception support of each row to exactly $s$ positions, independently of payloads. Hide a set $S$ of positions by selecting each independently with probability $q=1/(s+1)$ (when $s=0$, select all). Fix all payloads outside $S$ and supply that information, the permutation, and $S$ as analytical side information. A query is good if its target lies in $S$ and no padded exception lies in $S$. For a target outside the exception support this event has probability $g=q(1-q)^s$ over $S$; otherwise it is impossible. Define $g=1$ for $s=0$. Since $i(u)$ is uniform conditional on the seed, $\mathbb E|J|=g(T-s)$.

The original prediction at each query is a fixed function of the actual input and public seed; the extra selection is independent of it conditional on input/seed. Therefore the expected total errors among good queries are at most $g\varepsilon T$, regardless of whether error locations correlate with the matrix. Their mean error is at most $\varepsilon T/(T-s)<1/5$. For a good query all exception terms and all terms outside $S$ are fixed offsets; the only unknown coefficients are from $A$, which has rank at most $r$. By (2) and $h_2(1/5)<3/4$,
$$
d_v r(p+m+2)\ge\tfrac14g(T-s)\ge gT/8.
$$
For $s\ge1$, $(1-q)^s=(1+1/s)^{-s}\ge e^{-1}>1/3$. Finally $p\ge m+2$ so $p/(p+m+2)\ge1/2$. These inequalities give (3). For $r=0$ the same argument gives a contradiction as expected. The entropy constant follows exactly from $5^{20}<2^{47}$. QED.

This is an exact rigidity necessary condition on **every** matrix admitting successful lookup: any low-rank-plus-few-exceptions decomposition must pay the product in (3). A generic real matrix need not admit such a decomposition with small $r(s+1)$; (3) then does not force large width.

### 2.3 Block-rank strengthening

The previous argument can be sharpened when all rows' exceptions are localized in a common partition into blocks. Let $\mathcal P$ partition the $T$ positions and define
$$
C=\sum_{P\in\mathcal P}\operatorname{rank}(A[:,P]).
$$
Suppose each query's exception support is confined to a union $E_u^\star$ of at most $s$ entire blocks, covering at most $\theta T$ positions, say $\theta\le1/8$. The partition, $A$, and exception blocks can depend on the public seed. A variant of the conclusion for a general $\theta$ is
$$
\boxed{\ d_v(p+m+2)\,\mathbb E_R C
\ge (1-q)^s (1-\theta)T\left[1-h_2\left(\frac{\varepsilon}{1-\theta}\right)\right]\ },
\quad q=1/(s+1).                                    \tag{4}
$$
For $s=0$ interpret the first factor as one. In particular with $\theta\le1/8$,
$$
d_v(p+m+2)\mathbb E_R C\ge 7T/60.                \tag{5}
$$
The number of exceptional blocks no longer appears as an inverse multiplier.

**Proof.** Select whole blocks independently with probability $q$ and hide all their payloads. If row $u$ has $s_u\le s$ exception blocks, take a good event that the target block is selected, all its exception blocks are unselected, then additionally thin this event with independent probability $(1-q)^{s-s_u}$. For a target outside the exception union the resulting probability is exactly $g=q(1-q)^s$, independent of the target and payload; for a target inside it is zero. When $s=0$ simply take every query. This thinning prevents small good-event probability on particular rows from biasing the error calculation. Exactly as in Theorem A, the expected good count is at least $g(1-\theta)T$ and expected good errors are at most $g\varepsilon T$. After conditioning, the unknown part of each good read is the selected-block contribution from $A$. Its exact rank is at most the sum of ranks of the selected column blocks, whose expectation is $q\,\mathbb E_R C$. Apply (2), cancel $q$, and obtain (4). In (5) use $(1-q)^s\ge1/3$, $\varepsilon/(1-\theta)<1/8$, and $h_2(1/8)<3/5$ (equivalently $7^{35}>2^{96}$). QED.

The key is selecting **entire blocks**: the rank cost and number of useful target bits both decrease by the selection probability, while all exceptional-block data can be fixed outside the selected set. Supplying arbitrary query-specific side information without this restriction would be invalid (a single global parity plus all but the requested bit recovers that bit).

For stochastic matrices all of whose rows are already constant on the same $B$ position blocks, choose $A=W$ and no exceptions; (5) gives a linear bit lower bound in $T/B$ for every local encoder. With arbitrary row masks the common position partition may require $T$ singleton blocks; (4) then gives no useful growing lower bound.

## 3. Row-wise sorting coupling: K-valued and full-rank real matrices

### 3.1 Sorting works without giving the decoder the permutation

First take position-independent encoders $V_t(a,y)=v(a,y)$. For every query $u$ sort the matrix row by some public position permutation $\sigma_u$. When evaluating the sorted row on a canonical input, imagine moving each canonical record at $t$ to its original position $\sigma_u(t)$ and invoking the original decoder. Conditional on the public seed this new input is uniformly distributed, for every particular $u$, since permuting positions preserves uniform permutations and independent payloads. The answer label is unchanged. Therefore the entire **sorted matrix** with the same local encoder and query decoders has exactly the original uniform-average error, even though the conceptual input rearrangement varies between queries. This is a coupling of distributions, not a prefill operation executed by the network.

This lets Theorems A and B be applied to sorted rows, rather than their usually much higher-rank unsorted counterparts. The lower proof can condition on the canonical permutation and use a **common independent bit array** across the sorted queries. No access to other read responses is granted to any actual decoder.

### 3.2 Stronger centered-type coupling, including position-dependent signs and offsets

For binary payloads write $z=2y-1$ and
$$
V_t(a,y)=\mu_t(a)+z\,D_t(a),
\qquad \mu_t(a)=\tfrac12(V_t(a,1)+V_t(a,0)),\quad
D_t(a)=\tfrac12(V_t(a,1)-V_t(a,0)).
$$
The following more general theorem permits **arbitrary offsets** $\mu_t(a)$ and arbitrary scalar label-specific sign modulations. Suppose there are at most $G$ position types, with a type map $g(t)$ known independently of the input, such that
$$
D_t(a)=c_t\eta_t(a)D_{g(t)}^\circ(a),
\qquad c_t>0,\quad\eta_t(a)\in\{\pm1\}.
\tag{6}
$$
All maps can depend on $R$; the offsets, label codes and signs may be arbitrary nonlinear functions. This is a restriction on the centered vector direction, **not** unrestricted position dependence. The sign is common to the whole vector, not independently selectable per coordinate. Define effective coefficients $U_{u,t}=W_{u,t}c_t$ and sort each row **within each type** using a bijection $\sigma_u$ preserving types. Let $\widetilde U_{u,t}=U_{u,\sigma_u(t)}$.

To couple the inputs, for canonical label $a_t$ and fair sign $z_t$, feed the original row $\sigma_u(t)$ label $a_t$ and original sign $z'_t=\eta_{\sigma_u(t)}(a_t)z_t$. Conditional on $R,u$, this input is uniform: the position permutation is fixed, and each binary sign flip is fixed once the labels are known. The unrounded read is exactly
$$
\sum_t W_{u,\sigma_u(t)}\mu_{\sigma_u(t)}(a_t)
+\sum_t \widetilde U_{u,t}D_{g(t)}^\circ(a_t)z_t.
\tag{7}
$$
For analysis condition on the canonical labels. The first term is a fixed offset for each query, and the known sign of the target transforms the original estimate back to the canonical target bit. Average error is unchanged. Thus the original real rounded algorithm can be analyzed through the common matrix $\widetilde U$ acting on shared centered vectors and independent canonical signs. The output count with the offsets in (7) is exactly the same arrangement bound (1). In particular all lower bounds of §2 hold on this transformed model with its conditional label knowledge. The centered vectors and effective coefficients need not themselves meet a physical word range; they are used only in the exact identity (7).

The usual position-independent case has $G=1,c_t=1,\eta_t(a)=1$; (6) also covers a common centered label code modulated by a position/label-specific Hadamard sign, a natural attempted interference-cancellation trick. For unrestricted local encoders $G$ could be $T$ and no reduction of rank follows. Row sorting is not a legitimate argument for arbitrary position-dependent vectors: for example a row reading only position 2 and a code with random payload only at position 1 produces a constant output, while swapping its two weights makes the output random, even under uniform label permutations.

### 3.3 Finite weight values, including uniform subsets and Hadamard

Assume every original matrix row, after multiplication by the $c_t$ in (6), has at most $K$ distinct effective weights within each type (a row-wide bound implies this). For sorted rows inside a type there are at most $K-1$ transitions between equal-weight runs.

**Theorem C.** Under (6) and this K-value condition, for any successful scheme with arbitrary individual nonlinear decoder,
$$
\boxed{\ d_vp\ge\frac{7T}{1920KG}\ }.               \tag{8}
$$
In particular for position-independent codes ($G=1$) and constant $K$ this is $\Omega(T)$ bit width, matching the order of the uniform packing construction. This statement covers arbitrary row-specific multiplicities and arbitrary real values of the $K$ weights (which may vary from row to row). It needs no common quantized denominator or accuracy margin.

**Proof.** For each type of size $n_g$, partition its sorted positions into $\min(n_g,16K)$ consecutive blocks of as equal sizes as possible, independently of the query. If $n_g<16K$ they are singleton blocks. Otherwise each block has size at most $2n_g/(16K)$. Mark as exceptional for a row the blocks on which it is nonconstant. Each such block contains an internal transition, hence there are at most $K-1$ exceptional blocks per type; if a transition lies between blocks it causes no exception. The union of exceptional blocks has size at most $\sum_g (K-1)2n_g/(16K)\le T/8$. Across all types there are at most $16KG$ blocks.

Construct $A$ from $\widetilde U$ by keeping all constant blocks and replacing nonconstant blocks by zero, separately for each row. Then each column block of $A$ has rank at most one (all columns identical across rows), $E$ is supported on the exceptional block union, and $C\le16KG$. Apply (5) to (7), with $s\le G(K-1)$ chosen as a uniform upper bound and $p/(p+m+2)\ge1/2$. This gives (8). No rank or approximate-range assumption was used on the original $W$. QED.

For uniform-subset rows $W_{u,t}=\mathbf1_{t\in S_u}/|S_u|$, or nonnegative Hadamard perturbation with two-valued rows, $K\le2$ if $c_t=1$, irrespective of varying sizes of the two weight classes. For completely arbitrary position-dependent centered label vectors, (6) may require $G=T$; the theorem then gives no growing bound. In particular full-rank Hadamard matrices with arbitrary position-dependent local vectors are not claimed solved.

### 3.4 Full-rank dense arbitrary real rows with identical sorted weights

For any effective weights and centered types satisfying (6), let $r_s(R)=\operatorname{rank}(\widetilde U_R)$. Conditional on canonical labels and seed, all $T$ query unknown parts in (7) are from this column space. Apply (1)–(2) with every query good:
$$
d_v(p+m+2)\mathbb E_R r_s(R)\ge(1-h_2(\varepsilon))T,
\qquad d_vp\mathbb E_R r_s(R)\ge T/4.
\tag{9}
$$
This has no K-value hypothesis. Equal row multisets in the position-independent case give $r_s=1$, even with $T$ distinct real-valued entries per row. More generally if there are $L$ sorted row profiles, exact rank is at most $L$.

A nontrivial exact full-rank example: let $P$ be the cyclic shift on $T$ positions, $\rho=(T-1)/T$, and
$$
W=\frac{1-\rho}{1-\rho^T}\sum_{j=0}^{T-1}\rho^j P^j.
$$
Every row is a cyclic permutation of the same strictly positive, distinct weights; row sum one. It is dense with max/min weight ratio $(1+1/(T-1))^{T-1}<e$. Since
$$
(I-\rho P)W=(1-\rho)I,
$$
$W$ is invertible. Despite full rank, no sublinear-width position-independent escape can exist with it, even with arbitrary nonlinear readout and exact real rounding, by (9). The same holds for sign-type position dependence with a single common centered label code and $c_t=1$.

The opposite example is the row-normalized exponential Vandermonde $W_{u,t}\propto \exp(ut/(T^2\sqrt{2m}))$ from Phase 5. All rows are increasing in $t$, and sorting does not alter them. Their exact rank is $T$ by the exponential Vandermonde argument. Hence (9) is vacuous for these different sorted profiles. This is a real obstruction to extending the sorting proof to *all* arbitrary real matrices, not proof that this matrix solves lookup.

## 4. New universal payload-orbit necessity (no rank condition on W)

This is the most direct invariant found for **arbitrary real W and arbitrary position-dependent encoders/decoders**. Unlike §3, no sorting, common encoder directions, or weight-class assumption is made. It forces the input-dependent *payload modulation itself* to contain addressing information, even if labels are stored losslessly in a separate deterministic offset.

### 4.1 The orbit variable

For any centered difference $D_t(a)$ defined in §3.2, let $\gamma_t(a)$ be its equivalence class under $D\sim-D$ (represent the zero vector by its own class). Choose a representative $d_{t,\gamma}$ and a sign $\eta_t(a)$ with $D_t(a)=\eta_t(a)d_{t,\gamma_t(a)}$; the choice of sign at zero is immaterial. Set
$$
\Gamma=(\gamma_1(a_1),\ldots,\gamma_T(a_T)),\qquad
\omega=\frac{H(\Gamma\mid R)}{T}.
$$
These are analytical random variables of the actual code, not additional accessible state or imposed key fields. With independent fair payload signs $z_t=2y_t-1$, define $x_t=\eta_t(a_t)z_t$. Conditional on $\pi,R$, the $x_t$ are independent fair signs; consequently as a vector $x$ is independent of the label permutation, $\Gamma$ and seed. The exact read has the form
$$
\operatorname{round}_p(B_{u,\pi} + S_{u,\Gamma}(x)),\quad
B_{u,\pi}=\sum_t W_{u,t}\mu_t(a_t),\qquad
S_{u,\Gamma}(x)=\sum_t W_{u,t}d_{t,\Gamma_t}x_t.
\tag{10}
$$
The offset can encode arbitrary label information and position dependence. Crucially once the orbit array is fixed, the unknown-sign contribution is *the same function for every permutation in that orbit fiber*.

**Theorem E (payload-orbit list necessity).** Let $B=d_v(p+m+2)$ and $I=\pi^{-1}(U)$ for independent uniform query $U$. A successful arbitrary real rounded scheme necessarily satisfies:
* From $(R,\Gamma,U)$ alone there exists a list of at most $\min(T,\lfloor20B\rfloor)$ positions containing $I$ with probability greater than $1/2$.
* Quantitatively,
$$
\boxed{\ d_vp\ge\frac{T}{72}\,2^{-2\omega}\ }.    \tag{11}
$$
The list is a derived information-theoretic necessity on the **payload difference orbits**, not a requirement on how the network decodes. It does not assert that the actual decoder sees this orbit information or returns a list.

In particular if each row's centered difference has at most $G_\Delta$ unsigned values as its label varies (arbitrary row-dependent partitions, directions, signs and offsets), then $\omega\le\log_2 G_\Delta$ and
$$
d_vp\ge T/(72 G_\Delta^2).                           \tag{12}
$$
This is a growing lower bound at polylogarithmic payload-code diversity, for **every** fixed real stochastic W, including completely unrelated full-rank rows and arbitrarily precise weights. No assumption of the type condition (6) is necessary here. It allows all raw labels to be stored losslessly in the offsets. In the actual unrestricted model $G_\Delta$ may of course equal $T$.

**Proof.** Fix $C_1=(R,\Gamma,U)$. Let $\lambda_t=\Pr(I=t\mid C_1)$. For every $t$ of positive conditional probability, draw an auxiliary permutation $\pi^{(t)}$ from the conditional input law given $C_1,I=t$. Draw this whole auxiliary table independently of the actual target conditional on $C_1$. Independently draw one common vector $x$ of fair signs. For each auxiliary permutation feed the original algorithm the labels of $\pi^{(t)}$ and the payload signs $z_i=\eta_i(\pi^{(t)}(i))x_i$. That is a uniform payload conditional on the permutation. By (10), all these readouts have the same unknown vector $S_{U,\Gamma}(x)$ but different fixed offsets. Convert the original bit prediction at query $U$ into a prediction of $x_t$ using $\eta_t(U)$, known as analytical side information.

Condition on $C_1$ and the auxiliary table. There is at most one candidate query for each $t$. Across these at most $T$ predictions the response patterns in each coordinate lie on a translated line: the same unknown scalar $S_{U,\Gamma}(x)[j]$ plus known distinct offsets. By the arrangement bound (1) with rank one, the entire rounded read-pattern entropy is at most $B$. Therefore for the conditional error rates $e_t\in[0,1]$ over common $x$,
$$
\sum_{t:\lambda_t>0}[1-h_2(e_t)]\le B .
\tag{13}
$$
This is Fano for independent bits $x_t$, with all conditioned data fixed. The weighted average errors satisfy $\mathbb E\sum_t \lambda_t e_t\le\varepsilon$: indeed conditional target sampling by $\lambda_t$ and then sampling $\pi^{(t)}$ reproduces exactly the original conditional permutation law, and converting the bit by a known sign preserves error. No uniform error **conditional on the orbit fiber** was assumed.

Let the auxiliary list be the set of candidates with $1-h_2(e_t)\ge1/20$. Its size is at most $20B$ by (13). If $P$ denotes the average conditional probability mass of that list, the mean of $1-h_2(e_t)$ weighted by $\lambda_t$ is at most $P+(1-P)/20$. By Jensen it is at least $1-h_2(\varepsilon)>53/100$; here $h_2(1/10)<47/100$ follows from the integer inequality $10^{1000}<2^{470}9^{900}$. Hence $P> (53/100-1/20)/(19/20)=48/95>1/2$. Because the auxiliary table was drawn independently of the actual target conditional on $C_1$, the deterministic list of the highest-probability $\min(T,\lfloor20B\rfloor)$ positions under $\lambda$ captures at least as much conditional probability. This proves the claimed list necessity; existence of the list, not efficient evaluation of the posterior, is asserted.

For the entropy consequence, since the inverse permutation array has entropy $\log_2(T!)$ and conditioning on $\Gamma$ costs at most $H(\Gamma\mid R)$,
$$
H(I\mid C_1)
\ge\frac{\log_2(T!)}{T}-\omega
\ge m-\log_2 e-\omega .
$$
The first bound uses the sum of the individual conditional inverse-label entropies dominating their joint entropy. The second follows by integrating $\ln x$ over $[1,T]$. There is a sharper **soft-list** argument that avoids the factor 20 in the width constant. Compare the true joint law of $(C_1,\Pi,I)$, where $\Pi$ is the auxiliary permutation table, to the reference law preserving $(C_1,\Pi)$ and choosing $I$ uniformly from the $T$ positions. Their relative entropy in bits is $m-H(I\mid C_1,\Pi)\le\log_2 e+\omega$. Append under both laws the same auxiliary Bernoulli test whose success probability at $t$ is $q_t=1-h_2(e_t)$ (zero outside the posterior support). This does not change relative entropy, because the appended conditional distribution is identical. By (13) the mean success under the reference law is at most $B/T$; by the earlier weighted error argument, under the true law it is at least $1-h_2(\varepsilon)$. Grouping into success and failure by the log-sum inequality gives, if $B<T$,
$$
\log_2 e+\omega\ge(1-h_2(\varepsilon))\log_2(T/B)-1 .
$$
Here $h_2$ of the event probability is at most one; the log-sum inequality is Jensen's inequality for $x\ln x$ applied within the two groups. Thus the exact soft-list law is
$$
B\ge T\,2^{-(1+\log_2 e+\omega)/(1-h_2(\varepsilon))}.
$$
If $B\ge T$ this lower bound is automatic. Since $1-h_2(\varepsilon)>1/2$, $B\ge T\,2^{-2\omega}/(4e^2)$. Using $p/(p+m+2)\ge1/2$ and $e<3$ proves (11). The finite alphabet entropy bound $H(\Gamma\mid R)\le T\log_2 G_\Delta$ proves (12). QED.

### 4.2 Stronger special cases

If $D_t(a)=\eta_t(a)d_t$ has a single unsigned difference per row, regardless of label, $\Gamma$ is determined by the seed. Then all $T$ positions have equal conditional target probability; the simulation above with all candidates immediately gives $B\ge (1-h_2(\varepsilon))T$, so $d_vp\ge T/4$. The $d_t$ are completely unconstrained across positions. This rules out even arbitrary W with a separate raw-label channel and a single independent payload direction at each position. Arbitrary label-dependent baselines and scalar sign modulations do not circumvent it.

More generally if all row-wise orbit maps are functions of one common label partition $g(a)$ into $G$ classes (row representatives may be arbitrary and the class sizes may differ), condition on the array of these label classes, even if it is finer than the actual orbit array. For label $u$ in a class of size $n_g$, the target is uniformly distributed within its $n_g$ eligible positions. The same proof gives $B/n_g\ge1-\mathbb E h_2(e)$ for that query, averaged over seed/classes/auxiliary table. Averaging over all $T$ queries and using $\sum_{u}1/n_{g(u)}=G$, now $BG/T\ge1-h_2(\varepsilon)$, hence $d_vp\ge T/(4G)$ (if the common partition varies with seed, bound its size uniformly by $G$). This result does **not** require (6), and it handles arbitrary position-dependent representatives of the same label class for every row and arbitrary unrelated W.

The obstruction to a full result remains: the encoder can use a distinct unsigned payload direction for every label (even scalar amplitudes with ordinary polynomial range can be distinct for all $T$ labels). Then $\omega$ may be close to $m$, the posterior list can be tiny already from $\Gamma$, and (11) permits small $d_v$. The theorem forces semantic addressing into the **payload-modulation geometry** rather than just a raw-label archive: for $d_vp=O(m^c)$, (11) already requires $\omega\ge m/2-O(\log m)$ bits of orbit information per record on average. It does not show that the actual mixture can or cannot use that rich geometry.

## 5. Restricted diagnostic: a linear-interference readout cannot rescue arbitrary W

**Scope warning:** this entire section is a counterexample hunt on a specific decoder family, *not* an impossibility theorem about the question's arbitrary nonlinear post-rounding decoder. The general theorems are §2–3, which retain the exact rounded model. We consider estimators/affine thresholds of the exact real mixture, permitting any W, any local encoder, and granting even a permutation-dependent scalar offset to the threshold. This diagnoses the common idea of using signed cancellation and a fixed linear demodulation after the weighted sum. A scalar rounded read followed by a single monotone threshold is also a threshold of the unrounded scalar (with a possible different tie convention); the statement does not extend to an arbitrary affine combination of multiple rounded coordinates.

### 5.1 Exact MSE identity

Conditioning on a fixed permutation and subtracting the centered offsets, a real linear estimate at query $u$ has variable part $\sum_t C_t(u,a_t)z_t$, where
$$
C_t(u,a)=W_{u,t}\,g_u^\top D_t(a)
$$
and $g_u$ is a fixed readout vector for this query (independent of input). Each $T\times T$ matrix $C_t$ has rank at most $d_v$, however arbitrary the position-dependent local differences $D_t(a)$. For independent fair signs and uniform permutation,
$$
\begin{aligned}
\mathbb E_{u,\pi,z}\big[(\sum_t C_t(u,a_t)z_t-z_{i(u)})^2\big]
&=\frac1{T^2}\sum_{t=1}^T\|C_t-I_T\|_F^2\\
&\ge 1-\frac{d_v}{T}.
\end{aligned}                                                    \tag{14}
$$
The equality follows by expanding over independent centered signs and uniform $a_t$. The lower bound follows by projecting $I_T-C_t$ orthogonally to the complement of the column space of $C_t$, which has dimension at least $T-d_v$. Any extra known offset only adds a nonnegative squared bias. This is sharp as a rank inequality; for example uniform packing with $T$ separate scalar coordinates gives zero MSE, and leaving a fixed subset of labels at estimate zero attains the corresponding linear interpolation. Thus a sublinear-dimensional linear mixture estimate cannot even obtain constant MSE improvement over the zero predictor. It does not imply that sign classification of a rescaled estimate fails (rescaling may change MSE), so we prove the following separate result.

### 5.2 Constant-error threshold converse for arbitrary real W

**Theorem D (restricted affine threshold).** Suppose $D_u$ is the sign of a fixed real linear functional $g_u$ of the exact unrounded mixture plus a scalar offset; allow this offset to depend arbitrarily on the permutation as a genie, but keep $g_u$ independent of the input. If the threshold reader classifies permutation lookup with average error $<1/10$ on uniform bits and permutations, then
$$
d_v\ge 2^{-27}T.                                      \tag{15}
$$
The proof permits all real scalar weights, even signed, and arbitrary local nonlinear real values. The large constant is deliberately conservative, not a practical threshold. The conclusion is an asymptotic linear width law for this restricted readout family.

**Step 1: a target must compete with nuisance variance.** Fix a query and permutation, write the classifier as thresholding $c z_i+Z$ at some real threshold, with $i=i(u)$, $c=C_i(u,u)$ and $Z=\sum_{t\ne i}C_t(u,a_t)z_t$. The noise $Z$ is exactly symmetric and has $\sigma^2=\mathbb E Z^2=\sum_{t\ne i}C_t(u,a_t)^2$ and $\mathbb E Z^4\le3\sigma^4$ by expanding independent signs. This is not an additive-noise assumption. If $c=0$ the classifier errs at least half the time. For $c\ne0$, even the better of the two threshold orientations can achieve accuracy at most $1/2+(1/2)\Pr(Z\in I)$, for an interval $I$ of length $2|c|$ (allow both endpoints to obtain an upper bound). Outside that interval both target signs induce the same prediction. If $0\notin I$, symmetry bounds its mass by $1/2$. Otherwise $I\subset[-2|c|,2|c|]$. If $\sigma^2\ge64c^2$, Cauchy–Schwarz on $Z^2\mathbf1_{|Z|>2|c|}$ gives
$$
\Pr(|Z|>2|c|)\ge\frac{(\sigma^2-4c^2)^2}{3\sigma^4}
\ge\frac{(15/16)^2}{3}.
$$
Thus the error for this permutation is at least $(15/16)^2/6>7/48$. Define a good event $c\ne0$ and $\sigma^2<64c^2$. The overall error bound $<1/10$ implies its probability exceeds $1-(1/10)/(7/48)=11/35$.

**Step 2: label-wise quantiles.** For each query $u$ let $\tau_u$ be the $7T/8$-th smallest of the deterministic magnitudes $|C_t(u,u)|$, $t\in[T]$. At most $T/8$ targets lie above $\tau_u$ and at least $T/8$ lie at or above it, including ties. Since the target position is uniform, the probability of the good event with $|c|\le\tau_u$ averaged over queries is greater than $11/35-1/8=53/280$. Hence there is a set $U$ of at least $T/8$ queries for which this latter event has probability at least $1/16$ over the permutation: otherwise the total would be at most $1/8+(7/8)(1/16)=23/128<53/280$. For each $u\in U$, $\tau_u>0$ (otherwise that event is empty).

For such $u$ set $B_{u,t,a}=\min(1,|C_t(u,a)/\tau_u|^2)$ for $a\ne u$, and set $B_{u,t,u}=0$. Under a uniform permutation put $X=\sum_t B_{u,t,a_t}$ and $\mu=\mathbb E X=T^{-1}\sum_{t,a}B_{u,t,a}$. Each entry lies in $[0,1]$. The random permutation second moment satisfies
$$
\operatorname{Var}X\le \mu+\frac{\mu^2}{T-1}.
$$
Indeed, the sum of the diagonal second-moment terms is at most $\mu$. Distinct rows with distinct chosen labels have probability $1/(T(T-1))$; extending the cross-term sum to all nonnegative products bounds it by $T\mu^2/(T-1)$. Subtract $\mu^2$. On the good event with $|c|\le\tau_u$, $X\le64$. If $\mu\ge128$, Chebyshev gives $\Pr(X\le64)\le4/\mu+4/(T-1)<1/16$ at $T\ge2^{16}$, a contradiction. Thus for every $u\in U$,
$$
\sum_{t,a\ne u}\min(1,|C_t(u,a)/\tau_u|^2)<128T.       \tag{16}
$$

**Step 3: extract a rank witness at one position.** For each $t$, set $G_t=\{u\in U:|C_t(u,u)|\ge\tau_u\}$ and let $K_t=\sum_{u\in U,a\ne u}B_{u,t,a}$. Each $u\in U$ is in at least $T/8$ sets $G_t$, so the mean of $|G_t|$ over $t$ is at least $|U|/8$. The fraction of positions with $|G_t|\ge|U|/16$ is at least $1/15$, using the maximum $|U|$. By (16) the mean $K_t$ is at most $128|U|$, so the fraction with $K_t>4096|U|$ is at most $1/32$. Choose a position satisfying both $|G_t|\ge|U|/16\ge T/128$ and $K_t\le4096|U|\le65536|G_t|$.

Restrict $C_t$ to the rows and columns indexed by $G_t$, divide each row by its nonzero diagonal entry, and call the resulting matrix $M_0$. Its diagonal is one and its rank is at most $d_v$. The sum of clipped off-diagonal squared entries of $M_0$ is at most $K_t\le C_0 |G_t|$ with $C_0=65536$. Indeed normalization divides by at least the relevant positive $\tau_u$ in absolute value. Call an ordered off-diagonal pair large if its entry has absolute value greater than one; their number is at most $C_0 |G_t|$. The sum of squared small entries is at most the same quantity.

Select each label in $G_t$ independently with probability $p_0=1/(4C_0)$ and delete one endpoint per surviving large ordered pair. Call the remaining subset $H_0$. The expected value of its size minus its off-diagonal squared energy is at least
$$
p_0|G_t|-2p_0^2 C_0|G_t|=p_0|G_t|/2.
$$
This follows by bounding deletions by the number of large pairs originally selected, and residual energy by the squared small entries originally selected; each ordered off-diagonal pair survives the initial sampling with probability $p_0^2$. Choose a realization attaining that lower bound. On $H_0$ all entries are small, and the off-diagonal squared energy is at most $|H_0|$, with $|H_0|\ge p_0|G_t|/2$. For the resulting square submatrix $M_1$, $\operatorname{tr}M_1=|H_0|$, $\|M_1\|_F^2\le2|H_0|$. Orthogonally project onto its column space using projection $P_1$; $\operatorname{tr}M_1=\langle P_1,M_1\rangle_F$ and $\|P_1\|_F^2=\operatorname{rank}(M_1)$, so Cauchy–Schwarz gives rank at least $|H_0|/2$. Thus
$$
d_v\ge |H_0|/2\ge p_0|G_t|/4\ge\frac{T}{2048C_0}=2^{-27}T.
$$
QED. The proof was for deterministic uniform-average error; public randomization gives a deterministic seed with average error at most the same bound, so the restricted result holds with per-input randomized error as well.

This theorem genuinely defeats arbitrary position-dependent signed/linear interference tricks in the specified threshold family, without a numerical approximation to W. It is not a bound for arbitrary integer arithmetic readers: Phase 5's exact dense parity and uniform packed answer array use nonlinear decoding of the rounded words. In fact (15) would be false if applied to arbitrary nonlinear decoders, since uniform packing uses $d_v=O(T/p)$, asymptotically smaller than a fixed positive fraction of $T$.

## 6. Final ladder, actual barrier, and why no Phase 5 transfer

| Exact row class | Position-independent encoder | Arbitrary position-dependent encoder |
|---|---|---|
| Uniform, or arbitrary common-weight pattern | Linear bit lower bound; uniform packing matches the order | Same rank-one bound, no locality of offsets needed |
| Rank $r$ plus $s$ exact exceptions per row | Theorem A: $d_vp\,r(s+1)\ge T/48$ | **Same theorem**, arbitrary decoder |
| Common low block-rank except on small unions of blocks | Theorem B | **Same theorem**, arbitrary decoder |
| Arbitrary $K$ distinct real coefficients per row (different counts permitted) | Theorem C: $d_vp\ge7T/(1920K)$; linear order for constant K | Theorem C only for (6) with $G$ types; unrestricted centered $G=T$ case open |
| Uniform-subset / two-valued Hadamard perturbation | Linear bit order by previous row | Common centered code with arbitrary scalar signs and offsets covered; general position-dependent case open |
| Arbitrary distinct real row weights, equal multisets or low sorted rank | Equation (9): linear at sorted rank one, includes dense full-rank circulant | Only if centered types permit the coupling; otherwise (3) and (4) if structure exists, no general lower |
| Arbitrary full-rank real W, differing sorted profiles | Open | Open |
| Every real W and every encoder | Payload-orbit list necessity and (11); linear bit order when centered payload difference is label-independent up to sign | Same law; arbitrary row-dependent orbit types, including (12) |
| Arbitrary W with pre-round affine threshold | Diagnostic (15), not the unrestricted problem | Same diagnostic, arbitrary local values but restricted decoder |

### 6.1 Exact obstruction to further transfers

The **sorting step is the only symmetry assumption** in Theorem C: moving a label/payload along a row's sorted weights must preserve its centered local encoding up to the sign/coupling in (6). Arbitrary position-dependent encoders can encode all of a record's column signature of W into their local values; they cannot be silently sorted away. Even when position independence holds, distinct real weights can vary across every coefficient of a sorted row. No block coarsening or rounded-output approximation has been justified for that case. In particular approximate row rigidity is not exact row rigidity: the Phase 5 positional knife-edge witness and the present theorem's use of exact support warn against replacing an arbitrarily small dense residual by zero.

What an arbitrary-W proof must handle is **binary target distinguishability under a query-specific linear combination of independent binary local choices, conditioned on an unknown label permutation**. Given the permutation, every local encoder is affine in the binary payload, but the arbitrary nonlinear decoder of the rounded mixture need not be affine or a threshold. A large variance of unwanted terms does not imply bit confusion: parity or other exact arithmetic can expose a bit in the presence of much larger terms. The threshold diagnostic isolates exactly where variance and rank arguments can be made rigorous, and exactly why they do not prove the actual unrestricted theorem.

For comparison, [Arora et al., ICML 2024, Appendix F.4.3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/arora24a/arora24a.pdf) use a bounded-degree polynomial representation to bound data-independent convolutional associative recall; no such degree bound follows here for arbitrary nonlinear local and final maps. Analog function computation over multiple-access sums (e.g. [Goldenbaum et al., arXiv:1210.2967](https://arxiv.org/abs/1210.2967)) also motivates checking arithmetic alignment, but a noisy-channel estimate is not a legitimate lower bound for exact real mixtures and finite rounding. The arrangement count builds on Phase 5; the random hidden block, centered sorting coupling, and threshold-converse arguments here are derived self-containedly. No claim is made of exhaustive literature priority.

No bridge to content-dependent Phase 5 keys is asserted: the requested arbitrary-W theorem has **not** been proved. A small mutual information between the input and W does not automatically make conditioning on W equivalent to an independent uniformly permuted input, and would require a separate transfer proof.

**Verdict:** no unrestricted sublinear escape found; neither unrestricted arbitrary position-dependent two-valued W nor all arbitrary real W is ruled out. The positive contribution is an exact rigidity lower law for any real W, a sharp order law for bounded K under centered type coupling, the unrestricted payload-orbit information/width law, and a narrower genuine converse against linear demodulation/threshold strategies. These are working research results, not a new Study or a claimed universal S-level solution.
