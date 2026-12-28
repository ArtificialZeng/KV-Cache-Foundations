# Addressing Order, Phase 8 — exact-real routing, parallel cancellation, and a multi-head width law

**Regime and verdict: ESCAPE FOUND for arbitrary nonlinear adaptive routing (two reads, one head, all axes), and for parallel heads at every fixed axis count; UNCONDITIONAL MULTI-HEAD OR ADAPTIVE LAW PROVED for payload-independent keys with arbitrary affine combinations of head outputs, and for finite comparison routers with single-read tests even with payload-dependent keys; EXACT BARRIER ISOLATED for general payload-dependent multi-head sums and affine adaptive routing.** Take $T=2^m$, $m\ge16$ ($T_0=65536$ for the arbitrary-router escape and the general inequalities), independent permutations $\pi_j$ of $[T]$, $M=m^2,m^3$ or explicitly specified fixed/growing $M$, $H$ heads sharing the *same* total $d_k=2m$ coordinates (full-key queries; slicing is a special case), $L_{\rm prefill}=0$, $L_{\rm dec}=1,2$ or a finite fixed-depth tree, $A=100m$, $p=10m+32$, $d_v=O(\mathrm{polylog}\,T)$ with $d_v p/(Mm)\to\infty$, exact **unrounded** softmax, arbitrary real position-dependent values (also bounded polynomial-range values in the escapes), $k=1$ affine output or Boolean combination of $k$ affine comparisons, and per-input error $\varepsilon<1/10$. Query vectors are real as in Phase 7; the log scores are bounded, but no finite precision or margin is added to the readout/router. The two-read R-arb construction has $d_v=M(m+1)$ and zero error for **both** shared and independent axis-specific bits; the first read localizes using labels alone. The parallel construction at $m\ge 2M$ uses $H=1+\lceil m/(2M)\rceil(2^{2M}-1)^2$, bounded integer cache keys/values and an exact real affine head; it works at fixed $M>48$ (e.g. $M=49$, $T_0=2^{98}$) but with enormous head count and cancellation coefficients, not a practical 128K claim. The payload-independent multi-head law (8) below holds for all $m\ge16$ and all $H,k,M\ge1$; it rules out polylog-width, polylog-head and polylog-comparison one-read models at $M=m^2,m^3$. For example, with $d_v\le m^4,H,k\le m^2$, $m\ge512$ is an explicit sufficient nontrivial separation threshold, not a realistic length. For general payload-dependent keys, individual-head comparisons and single-head finite routers satisfy (10) at $T-1\ge256GM$, with $G$ the **total unrolled comparison count**. No full affine-router lower bound or general payload-dependent multi-head lower bound is claimed. Lower bounds on the axis-specific per-input task use the legal shared-bit restriction, not a change to the required input distribution. No general ReLU FFN claim, no prefill interactions, no rounded-output assumption.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample first: two major escape routes

### 1.1 Parallel heads can defeat *every fixed-axis geometric wall* by exact annihilation

Here $M\ge1$, $m\ge\max(16,2M)$. Index labels by $a=0,\ldots,T-1$. Put $B=2^{2M}$ and $r=\lceil m/(2M)\rceil$. Write each label in $r$ base-$B$ digits $a_\ell$ (leading zeros allowed). Store the $2r$ coordinates
$$
(a_1,a_1^2,\ldots,a_r,a_r^2)
$$
for each axis in the single shared key. This needs $2Mr\le2m$, since $\lceil x\rceil\le2x$ for $x\ge1$; zero-pad unused coordinates. All entries fit $p$ bits and are at most $T^2$ since $2M\le m$. Values contain $M$ signed payloads (or one shared signed payload), padded with zeros to $d_v=M(m+1)$.

For query $(j,u)$, let
$$
S(a,u)=\sum_{\ell=1}^r (2u_\ell a_\ell-a_\ell^2),\quad
S_*(u)=\sum_\ell u_\ell^2,\quad
D(a,u)=S_*-S=\sum_\ell(a_\ell-u_\ell)^2.
$$
Thus $D=0$ iff $a=u$, and $D$ is an integer in $[0,D_*]$, where $D_*=r(B-1)^2$. Take $n_h=D_*$, $b=1+1/(n_h B^2)>1$, and heads indexed by $h=0,\ldots,n_h$. Each queries the full key with only the axis-$j$ digit-pair slots nonzero, choosing $(2u_\ell,-1)$ multiplied by $h\sqrt{d_k}\log b$. Its score is $h\log b\,S(a,u)$. The inequality $\log(1+x)\le x$ and $|2ua-a^2|\le (B-1)^2$ (minimum $-a^2$, maximum $u^2$) give $|s_h|\le r\le m<A$. Every axis is a permutation, so the exact denominator
$$
Z_h(u)=\sum_{a=0}^{T-1} b^{h S(a,u)}
$$
depends **only on the query and public parameters**, not the input or its payloads. This is not a denominator-concentration assumption.

Define the real polynomial, in fact with rational coefficients,
$$
P(X)=\prod_{d=1}^{D_*}\frac{X-b^{-d}}{1-b^{-d}}
       =\sum_{h=0}^{D_*}\lambda_h X^h .
$$
It equals one at 1 and zero at every possible positive integer distance argument $b^{-D}$. Read the desired payload coordinate $O_h$ from each head. A *single affine* final head, with query-specific coefficients, computes
$$
\sum_{h=0}^{D_*}\lambda_h Z_h(u)b^{-hS_*(u)} O_h
=\sum_{t=1}^T P(b^{-D(a_t^{(j)},u)})z_t^{(j)}
=z_{\pi_j^{-1}(u)}^{(j)}.                                      \tag{1}
$$
Shared bits work verbatim. This is exact head cancellation, not sharper softmax concentration, and no separate key bank is used. It is valid in the stipulated exact-real interface; the coefficients/read precision are not bounded by $p$ and can be catastrophically ill-conditioned. It does NOT prove a finite-arithmetic implementation with bounded projection weights.

For every fixed $M$, $H=D_*+1=O_M(m)$; it also remains polylogarithmic for $M=O(\log m)$, provided $m\ge2M$. For $M=49$ the constant is already enormous ($H=1+r(2^{98}-1)^2$), so this is a structural, not engineering, counterexample. In particular any proposed fixed-axis ceiling at $M=48$ independent of $H$ is false in this exact model. It does not reach $M=m^2,m^3$. This construction uses query-dependent final affine coefficients allowed by both the Phase 7 and Phase 8 interfaces; it is not a claim that a single fixed unembedding matrix without query-conditioned choice can implement all these coefficients.

### 1.2 Two reads with arbitrary routing: exact-real label localization defeats the growing-axis wall

The following construction uses **integer cache entries and bit-valued coordinates**, not huge value magnitudes or unbounded exponents in the stored values.

There exists a binary linear code $c:[T]\to\{-1,1\}^{n}$ for $n=2m-1$ with pairwise Hamming distances $>n/16$. To see this, choose a uniform random binary $n\times m$ generator matrix. For a fixed nonzero input difference its image has independent fair bits. If $W$ is their Hamming weight, Markov at $1/16$ gives
$$
\Pr(W\le n/16)\le 2^{-n}(17/16)^n16^{n/16}<2^{-5n/8},
$$
using $(17/16)^8<2$. The union bound over $2^m-1$ nonzero differences is $<1$ for $m\ge16$. Fix any successful code, independently of the records. Store the position-only key $K_t=(t-1,c(t))$ and the binary digits of all $M$ labels plus the $M$ payloads in the value (shared bits may be replicated). Values lie in $[-1,1]$; $d_v=M(m+1)$.

**Read 1.** Put $b_0=(2T+1)/(2T)$ and query only the first coordinate, with coefficient $\sqrt{d_k}\log b_0$. Scores lie in $[0,1]$. Each label bit coordinate returns
$$
F(e)=\frac{\sum_{t=1}^T b_0^{t-1}e_t}{\sum_{t=1}^T b_0^{t-1}},\qquad e\in\{0,1\}^T. \tag{2}
$$
This map is injective. For two distinct binary strings the difference numerator is a nonzero polynomial with coefficients in $\{-1,0,1\}$. Divide by its lowest power of $X$; constant and leading coefficients are $\pm1$. A rational root in lowest terms must have numerator dividing the constant and denominator dividing the leading coefficient (multiply by the highest denominator power and reduce modulo numerator and denominator). Its only possible rational roots are $\pm1$. Since $b_0>1$ and rational, collision is impossible.

**Routing.** A finite table lookup, or exhaustive inversion of (2), recovers all labels of the requested axis exactly. Ignore the payload coordinates of Read 1 altogether. Compute the unique position $i=\pi_j^{-1}(u)$ and issue query $q^{(2)}=(0,48\sqrt{d_k}\,c(i))$. This is an allowed arbitrary nonlinear R-arb map. No prefill token sees another record; no auxiliary database is used. The query scores are bounded by $48n<100m$. The target versus any other position has gap $96d_H(c(i),c(t))>6n$. Hence the precise second-read target weight exceeds
$$
(1+(T-1)e^{-6n})^{-1}>1/2.
$$
Since values in the payload coordinate are signed bits, its sign returns the target bit, including both payload variants. One affine final comparison suffices. Total heads per read: one. Both queries are real, as permitted; cache words are integer. This holds for all $M$ with the specified surplus width, including $M=m^2,m^3$.

**Why this matters.** The exact read channel is not a $p d_v$-bit channel. Already one coordinate in (2) has $2^T$ distinct outputs in $[0,1]$, so some two have distance at most $1/(2^T-1)$. The routing table may be enormous; no restriction on its computation was imposed by R-arb. This construction needs exact unrounded observations and an arbitrary nonlinear router, not ordinary finite-precision arithmetic. It does not contradict the Phase 7 one-comparison theorem or the earlier rounded-read barriers. An unrestricted adaptive lower bound covering R-arb under the present exact interface is impossible. Importantly, making Read 1 payload-independent does **not** prevent the escape: it is precisely the label-only attack.

### 1.3 Affine routing is not the same escape

An affine map of the real code in (2) does not invert it. For a scalar bit-string coordinate, ordering the encoded numbers gives arbitrarily interlaced bit values; extracting a digit is not an affine operation. Nor does an arbitrary affine projection followed by a softmax guarantee such decoding.

Nevertheless, label-only affine localization is a real mechanism and cannot be omitted from a proof. For example fix a single distinguished query $u_*$ on axis 1, use only the positional sign code of the previous construction, and attach the fields $T\mathbf1[a_t^{(1)}=u_*]c(t)$ and the payload to each record. A uniform first read is exactly $c(i)$ in these fields, for *every* permutation. A fixed affine second query projects those fields and multiplies by $48\sqrt{d_k}$, then the same positive-gap argument retrieves the target. Width $n+1$ suffices for this **single distinguished query**, magnitude $T$, and padding to surplus is harmless. It does not solve all $MT$ queries: creating one such field per label would violate sublinearity. But it demonstrates why merely analyzing a payload contrast of Read 1 cannot constrain the adaptive second query's label information.

**Exact affine-denoising calibration.** Write $Q_t=W_Q V_t+b_q$ for the candidate second query contributed by row $t$ (because the first softmax weights sum to one, $q^{(2)}=\sum_t w_t^{(1)}Q_t$). Suppose, for the particular input, all candidate scores $|\langle Q_t,K_s\rangle|/\sqrt{d_k}\le A$, and the target candidate $Q_i$ has score gap at least $g>0$ over every non-target row. If the first-read target weight is at least $1-\delta$, the second score gap is at least $(1-\delta)g-2A\delta$ by linearity and the worst-case nuisance score difference. Consequently second-read payload retrieval by sign succeeds for all signs if this exceeds $\ln(T-1)$. The lower gap bound is sharp as a score calculation: a nuisance query can attain the opposite difference $-2A$ in a one-dimensional pair with opposite keys, and the convex combination gives equality. Conversely, in an antipodal position bank with $V_t=K_t$ in the routing coordinates, $q^{(1)}=0$ and zero bias, the uniform mean is exactly zero and *every* affine iteration $q^{(\ell+1)}=W_Q O^{(\ell)}$ stays at zero. Append payload coordinates ignored by $W_Q$ to see that this stall does not retrieve the bits. These examples test the positive and negative Hopfield mechanisms without assuming they work on the multi-axis task. The first estimate in Phase 5's signed-replica scheme needed query-dependent demodulation factors $\sigma_r(u)$; plugging that decoder into one fixed $W_Q$ would silently introduce a multiplicative query interaction. The calibration does not establish a first-read localization guarantee for growing $M$.

A universal transfer from local contrast on the first read to local contrast on the second would even contradict §1.2. We tested the affine specialization separately: no all-axis growing-$M$ affine escape or lower bound is established here. Section 5 isolates the remaining obstruction.

## 2. A new uniform normalization lemma for finitely many denominator directions

This section develops the lower-bound mechanism needed for *actual* multi-head linear output. It does not assume the random denominators are deterministic.

Fix a seed, a requested query $q=(j,u)$ and one output comparison. Let the keys be independent of the shared payload sign (still arbitrary functions of position and **all** labels). For a local row label tuple $a$, write $D_t(a)=(V_t(a,+)-V_t(a,-))/2$. A comparison of the concatenated exact head outputs has nuisance coefficient at row $t$
$$
c_t(A)=\sum_{h=1}^H Z_h(A)^{-1}\,v_{t,h}(A_t),
\qquad v_{t,h}(a)=e^{s_{q,h}(t,a)}g_{q,h}^{\top}D_t(a),            \tag{3}
$$
where $A=(A_1,\ldots,A_T)$ denotes the full label array (not the score cap). The $Z_h$ are arbitrary positive functions of the full array. The offsets and output bias are arbitrary once labels are fixed. In particular, conditional on labels the payloads are still independent and the score is affine in them. The coefficient direction $w(A)=(1/Z_h(A))_h$ may vary without limit across profiles.

For any direction $a_0\in\mathbb R^H$ put
$$
X(a_0;A)=\sum_{t:A_t^{(j)}\ne u}\min(1,|a_0^\top v_t(A_t)|^2),\quad
F(a_0)=\mathbb E_A X(a_0;A).
$$
All expectations are on actual independent uniform permutations. We need *uniform* control, since the useful direction can depend on the entire input.

**Lemma 1 (uniform additive deficit).** For fixed seed, query and comparison, define
$$
D_*=\left\lceil\sqrt{8MT\,[H(M+5)m+32k]}\right\rceil+2.
$$
With probability at least $1-1/(32k)$ over the entire label array,
$$
\forall a_0\in\mathbb R^H:\quad F(a_0)\le X(a_0;A)+D_* .        \tag{4}
$$
There is no restriction on the magnitudes or precision of $v_t$.

**Proof.** Round each clipped squared term down to the nearest multiple of $1/T$ (only for this proof; no approximation of a read or a comparison). The rounding changes the sum and its expectation by less than or equal to one. The rounded functions on the finite set of at most $T^{M+1}$ local position/tuple pairs are constant on the arrangement of the at most $N=2T^{M+2}$ hyperplanes $a_0^\top v_t(a)=\pm\sqrt{\ell/T}$, $1\le\ell\le T$. Include all ties. The number of sign patterns of $N$ affine hyperplanes in dimension $H$ is at most $\sum_{d=0}^H2^d\binom Nd\le(1+2N)^H$. One elementary proof uses the recurrence for adding a hyperplane: unchanged faces plus at most two new faces per induced face on that hyperplane, starting with one face in dimension zero; degenerate/coincident hyperplanes can only decrease this bound. The last inequality follows by bounding $\binom Nd\le N^d$ and expanding $(1+2N)^H$. Thus the number of rounded arrays is at most $\exp(H(M+5)m)$, since $T\ge2$, $\ln T\le m$ and $1+4T^{M+2}\le T^{M+5}$.

For any one rounded function, expose the $M$ independent permutations one entry at a time. Two possible next labels can be coupled by a transposition of those labels in the unexposed part (including the next entry). It alters at most two row summands in $[0,1]$, even when the off-target indicator changes. All other permutations can be coupled identically. Hence the conditional expectation increments of the Doob martingale have absolute value at most 2. For completeness, if $Y$ has conditional mean zero and $|Y|\le2$, convex interpolation at $\pm2$ gives $\mathbb E[e^{\lambda Y}\mid\mathrm{past}]\le\cosh(2\lambda)\le e^{2\lambda^2}$ (compare power series). Iterating and optimizing the exponential Markov bound gives one-sided tail $e^{-t^2/(8MT)}$ for a deficit $t$. Union over the rounded arrays costs at most $e^{-32k}\le1/(32k)$. Undo rounding, adding the conservative two. This proves (4), directly on permutations rather than their independent-row approximation. QED.

**Lemma 2 (deterministic maximum-volume normalization).** Define $U=400k^2+D_*$. For each fixed seed, query and comparison there exist $H$ deterministic directions $b_1,\ldots,b_H$ with $F(b_\ell)\le U$, such that the following holds on the event in (4): if some actual normalized direction $a_0=w(A)/|w(A)^\top v_i(A_i)|$ exists, and $X(a_0;A)\le400k^2$, then
$$
\max_{\ell\le H}|H b_\ell^\top v_i(A_i)|\ge1.                  \tag{5}
$$
**Proof.** At a fixed seed the label domain is finite. Form a finite set $\mathcal B$ containing every normalized actual direction with nonzero target coefficient for which $F(a_0)\le U$, and also the $H$ vectors $\eta e_h$, where $\eta=[T(1+\max_{t,a,h}|v_{t,h}(a)|)]^{-1}$. Each such extra vector has $F\le1/T\le U$. Choose $H$ vectors from this finite set maximizing absolute determinant, using fixed enumeration to break ties. The determinant is nonzero. Any element of $\mathcal B$ has coefficients of absolute value at most one in this basis, by replacing one column and using maximality (Cramer's rule). On (4) the normalized useful direction belongs to $\mathcal B$, and its target inner product has magnitude one. Triangle inequality yields (5). This finite construction is deterministic given the seed and the local encoding arrays, prior to drawing the actual labels. It does not disclose the realized label array to the reader; it gives fixed auxiliary vectors for the proof. QED.

This is the key new device. It eliminates the label-dependent normalization direction with only $H$ local coordinates, **without approximating the softmax denominators, making a fixed-head dominance hypothesis, or conditioning on globally revealed keys**. The cost is an additive $\sqrt T$ concentration scale rather than Phase 7's constant scale. The proof pays for all continuous directions, including nearly exact cancellation between heads.

## 3. Multi-head payload-independent width theorem

**Theorem A.** Under the permutation regime in Paragraph 1, for any $k$-comparison Boolean reader of $H$ parallel exact softmax outputs, with arbitrary label-dependent but shared-payload-independent keys and arbitrary real values, set
$$
D_*=\left\lceil\sqrt{8MT[H(M+5)m+32k]}\right\rceil+2,\quad
U=400k^2+D_*,\quad Q=H^3 U+H.
$$
Then
$$
\boxed{\displaystyle d_v\ \ge\ \frac{T}{384kQ}\,2^{-3d_k p/(2M)}.}       \tag{8}
$$
The width is the number of **stored** shared value coordinates, not $H d_v$. No bound on value magnitudes, head coefficient norms, or $Z_h$ is used. The result remains valid for head-specific projections of the same stored values into arbitrary fixed linear output coordinates (absorb them into $g_{q,h}$), and for sliced keys with total stored key budget $d_kp$. It holds also if the scalar comparison offsets are arbitrary functions of labels, as long as the vectors $g_{q,h}$ are fixed per query and seed.

**Proof.** Use independent fair shared signs $z_t$. For any fixed label array the $k$ comparisons are affine in these signs by (3). The positive denominators may depend on the labels but not the signs. The two correct outputs at a target flip must differ, averaged with probability at least $1-2\varepsilon>4/5$. Phase 7's self-contained clipped small-ball inequality (Phase 7 §2, equation (2)) shows that at least one comparison has a nonzero target coefficient and clipped off-target energy at its scale at most $400k^2$ on a set of profiles of probability $>3/4$: otherwise the flip probability is at most $k\cdot4/(20k)=1/5$. This uses the lemma on independent payloads after fixing labels, not on independent permutation fibers.

Apply Lemma 1 to all $k$ units of the requested query, costing failure at most $1/32$. For each use Lemma 2 and define the local vector with coordinates
$$
B_{q,r,\ell,t}(a)=H b_{q,r,\ell}^{\top}v_{q,r,t}(a),\quad \ell\in[H],\ r\in[k].
$$
Then the target query block contains some coordinate of magnitude at least one with probability $>3/4-1/32$. For each query/unit, the sum of expected clipped OFF-target terms over $\ell$ is at most $H^3U$ by $\min(1,H^2x^2)\le H^2\min(1,x^2)$. ON-target terms total at most $H$ per unit and row label. Thus, for uniform row $t$ and its uniform independent-axis marginal $a$,
$$
\mathbb E\sum_{q,r,\ell}\min(1,|B_{q,r,\ell,t}(a)|^2)\le Mk Q.
$$
Uniform query with its actual target row has exactly the same local law as uniform row, independent marginal labels and independent uniform axis $J$ with target query $q_0=(J,a^{(J)})$.

Conditional on row $t$, seed, and its single key $\kappa=K_t(a)$, the entire vector of $B$ values over queries/units/directions lies in a fixed linear subspace of rank at most $d_v$: every component in (3) and its fixed linear combinations is a known linear functional of the same $D_t(a)$. No realized denominator appears in this local vector. Unlike a hypothetical direct-sum over different head caches, we pay only the common value dimension.

Sample whole query blocks independently with probability $\rho=1/(32MkQ)$, conditional on including the true query $q_0$. Union bound for other large blocks and Markov for squared small coordinates show that with probability loss at most $1/32$ no other large block is selected and its remaining total squared energy is at most one. On the good event the target's block holds at least half the squared energy of the restricted vector. The orthogonal projection onto the restricted subspace then has block trace at least $1/2$, by $|v_i|^2\le P_{ii}\|v\|^2$. The list of blocks with trace at least $1/2$ depends only on the sampled subset, row, seed and key, has size at most $2d_v$, and contains the target with probability $>3/4-2/32>2/3$.

Let $\beta=H(\kappa\mid R,t)/M\le d_kp/M$ (here $H(\cdot)$ denotes Shannon entropy, not the number of heads). The local axis labels are independent, so $I(q_0;\kappa\mid R,t)\le\beta$. Compare with reference law keeping row, key, seed and drawing a uniform independent query followed by the same forced-membership sample. KL divergence is at most $\beta$. Under the reference law the list-hit probability is at most $2d_v/(\rho MT)$: first draw an independent sample, then condition on the uniform query's inclusion, an event of probability $\rho$. For an event of true probability $\ge2/3$, binary log-sum gives $\beta\ge(2/3)\log_2(1/P_{\rm ref})-1$. Hence
$$
d_v\ge\frac{T}{64 kQ}2^{-3(\beta+1)/2}
\ge\frac{T}{384kQ}2^{-3d_kp/(2M)}.
$$
All steps hold after averaging over arbitrary independent public/private seeds. A shared-bit restriction establishes the same necessary condition for arbitrary axis-specific per-input guarantees. QED.

**Range and limitations.** At $M=m^2$ or $m^3$, with $H,k=O(m^a)$ for any fixed $a$, $Q=\sqrt T\,m^{O(1)}$ and the entropy factor in (8) is bounded away from zero asymptotically. Thus $d_v\ge T^{1/2}/m^{O(1)}$, which excludes all polylogarithmic value widths in the stated surplus regime. It does not exclude fixed $M$; (1) shows that a universal fixed-axis extension independent of $H$ would be false.

For explicit numbers, for $m\ge16$, $M\in\{m^2,m^3\}$ and $1\le H,k\le m^2$, one has $U\le16\sqrt T\,m^5$, $Q\le17\sqrt T\,m^{11}$ (bound $M+5\le2m^3$, $32m^2\le m^6$, and $400m^4+3\le2\sqrt T\,m^5$). Also $d_kp/M\le24$. Since $384\cdot17<2^{13}$, (8) gives $d_v\ge2^{m/2-49}/m^{13}$. At $m=512$ this exceeds $m^4$ ($207>17\cdot9$), and the ratio grows thereafter by comparing consecutive $m$ (or differentiating the logarithm). This sufficient threshold is enormous and disclosed; it is not an estimate of practical performance. Validity of (8) itself requires only $m\ge16$ in our regime, not the Phase 7 pair-density threshold.

**Special exact cases.** For $H=1$ Phase 7's sharper constant-scale law remains preferable and includes payload-dependent keys. For $H$ outputs whose final Boolean reader compares each head individually, the next section gives a reduction with no payload-independence condition. Theorem A is genuinely beyond those cases: denominators may vary independently with the entire label array and there may be exact cancellation across heads.

## 4. Finite comparison routing: total unrolling, not realized-branch counting

Let $G$ be the maximum, over the public query and seed, of the number of **distinct comparison occurrences in the complete unrolled decision tree** (dummy constant comparisons pad different trees). A node may select a fixed query to the same frozen shared key and value bank, inspect a fixed finite set of affine comparisons of that read, and branch; a leaf returns a Boolean function of its comparison bits and past branch bits. Every query at a node is a pre-specified vector given the query, seed and discrete branch history. In particular, a two-read R-bool router with $k_0$ root comparisons and $B_{\rm route}$ possible second queries, each with $k_f$ comparisons of the second output, has $G\le k_0+B_{\rm route}k_f$, where $B_{\rm route}\le2^{k_0}$. These are upper bounds for the count, not assumptions that the realized branch is independent of labels.

**Theorem B (payload-dependent keys, individually cleared tests).** If each comparison tests an affine functional of **one** exact softmax output (head-specific tests allowed), with arbitrary content- and payload-dependent shared keys, then
$$
\boxed{\displaystyle d_v+1\ge
\frac{T}{384G(800G^2+1)}2^{-3d_kp/M},\qquad T-1\ge256GM.}        \tag{10}
$$
In particular at $M=m^2,m^3$, any tree with polylogarithmic total comparison count and polylogarithmic value width fails asymptotically. More generally the same formula gives the quantitative tradeoff for growing finite $G$. As a concrete sufficient threshold for $G\le m^2$, $d_v\le m^4$, and $M=m^2$ or $m^3$, take $m\ge192$: the pair-density condition holds, $3d_kp/M\le62$, and $384(801)<2^{19}$, so (10) gives $d_v+1\ge2^{m-81}/m^6>m^4+1$. The last inequality holds at 192 and increases thereafter. This is again a disclosed asymptotic separation scale, not a practical context.

**Proof.** Compute in thought all node comparisons on the same frozen cache for each public query and seed, regardless of branch. Their $G$ bits determine the actual output exactly: follow the root bits to a node, follow that node's bits, and continue; no real intermediate value is passed to the next query except through the discrete branch. For every comparison, the query, vector and bias are predetermined for that occurrence. Clear its own positive denominator. Its contrast is exactly Phase 7 equation (3), with the query vector allowed to depend on the occurrence index. Phase 7's proof already allows a fixed query/vector/bias per comparison; even if originally typed with a single common query vector, its §3 small-ball, normalization and two-row density steps are unchanged when scores are indexed by occurrence. The §4 local counterfactual key-pair subspace has rank $\le2d_v+1$: each row of the known matrices simply uses that occurrence's query vector. Sampling keeps all $G$ occurrences of the same public query block. The entropy paid for the pair of keys is still at most $2d_kp/M$, regardless of tree size. Substitution of $G$ for $k$ in the proof yields (10).

This argument includes label-only root routing. If the root bits never change under a payload flip, the final comparison in the selected branch must still change when both predictions are correct. What is crucial is that **all potentially selected final comparisons** are charged; keeping only the realized path would permit a label-informed selection of a pivotal coefficient. QED.

**Corollary C (arbitrary affine combinations, payload-independent keys).** Allow at each unrolled comparison an affine function of concatenated outputs of up to $P$ predetermined heads/queries, including previously read outputs along that branch. The output is still a Boolean function of the full unrolled comparison bits; the comparison vectors are fixed by the occurrence. Apply Theorem A with $H=P$ (pad missing terms with zero coefficients) and $k=G$. Each comparison uses its own list of queries; the uniform deficit and maximum-volume arguments were per comparison, so different lists cause no change. This covers finite multi-read routers whose final affine comparisons include earlier real readouts, provided the actual queries and comparison coefficients are selected only from the fixed tree. For a depth-$L$, $H$-head readout of all reads on a path, $P\le HL$. In particular a polylogarithmic tree with polylogarithmic head count cannot solve the growing-axis task even if it reads labels to route.

Unrolling is a theorem for a *finite test tree*, not a theorem for a generic real-valued adaptive map. For $k_0=\Theta(m)$, $B_{\rm route}$ may be exponential in $m$; (10) can become vacuous. For $k_0=O(\log m)$ and polynomially many leaf comparisons, it remains a polylogarithmic bound. Real arbitrary routing in §1.2 is not covered; even finite comparison routing could implement that construction using an enormous tree: a generic linear functional separates the finitely many label-code vectors, and threshold comparisons can identify one of them by binary search (or a full bank of separating thresholds). No small such tree is claimed.

## 5. Exact barriers that remain after these laws

### 5.1 Payload-dependent denominators: a genuine quadratic obstruction

Take any $T\ge2$, two distinguished records with scalar key and scalar value both equal to their shared sign $z_1,z_2$, all other keys and values zero. Two heads query opposite scalar directions with scores $\pm z_t\log 2$ (other scores zero). Let $N=T-2$, $a=2,b=1/2$. If the signs agree, the difference between the two head outputs equals
$$
\Delta_{\rm same}=\frac{2N(a-b)}{(N+2a)(N+2b)}.
$$
If the signs disagree, it equals
$$
\Delta_{\rm opp}=\frac{2(a-b)}{N+a+b}.
$$
The latter is strictly larger for every $N\ge0$, because
$(N+2a)(N+2b)-N(N+a+b)=N(a+b)+4ab>0$.
An affine threshold midway computes exact XOR of the signs. All cache words are bounded integers, logits are bounded, and the gap, though small at large $T$, is strictly positive in the stipulated exact model. One affine function of two fair signs cannot compute XOR: adding its two positive inequalities and its two negative inequalities gives contradictory constraints on the same constant (with any fixed tie convention).

In general each head numerator and denominator is affine in the independent signs after labels are fixed. Clearing the product of $H$ denominators gives a multilinear polynomial of degree at most $H$ on the Boolean cube, not a linear contrast. Even at $H=2$ the XOR example disproves a universal replacement by a single affine threshold. In particular Lemma 1 cannot simply be used on (3) when $Z_h$ depends on those same signs: the useful direction would now depend on the **nuisance signs**, not just the labels. The clipped small-ball estimate conditions on a fixed coefficient vector before sampling signs; such conditioning is no longer licensed. This is an exact obstruction to the present proof, not a lower bound nor a growing-axis XOR-based retrieval algorithm. General payload-dependent multi-head affine aggregation remains unresolved. Separate individual-head thresholds are covered by (10), and the one-head case clears its own denominator exactly.

### 5.2 R-lin: continuum routing and near-cancellations

For $q^{(2)}=W_Q O^{(1)}+b_{j,u}$, the query is a continuous affine function of the exact first read, not determined by finitely many small-tree comparison bits. Even if payload-independent keys and label-only first read make the chosen query invariant under payload flips, the second-read local coefficient functions now vary with the entire label array through the **query itself**. Lemma 2 normalizes denominator *weights in a fixed finite-dimensional head space* with predetermined queries; it does not normalize the space of exponential features of an arbitrary input-selected query. Phase 7's local-key-pair subspace is then not a fixed subspace over public queries and cannot be used in the sampled list step.

A bounded-score query net with no perturbation margin cannot substitute for this missing argument. E.g. a two-key cache with keys $\pm1$ and values $\pm1$ has exact output $\tanh(s)$ for scalar score parameter $s$. For every $\delta>0$ the two queries $\pm\min(\delta/4,1/4)$ are arbitrarily close, yet the zero-threshold affine head changes class. Finite differences of multiple real head outputs can also produce cancellations as exact as (1). Bounded logits alone do not control the sign after approximating a chosen query, even with bounded values. This only rules out margin-free naive net replacement, not every possible adaptive proof.

Under R-lin the first-read-to-query projection is restricted, so §1.2's decoding table is not licensed. To settle R-lin one would need a quantitative invariant on the coupled map from labels to first-read moments to actual second query, while allowing exact cancellation and all first-read label information. Neither (8) nor (10) proves that invariant. The single-label affine calibration in §1.3 shows that a payload-only argument would miss a genuine legal routing action. No claim is made that Hopfield refinement, signed replicas or affine localization fail for all axes; no such growing-axis construction was certified either.

### 5.3 Scope of architecture comparisons and priority

Phase 7's full per-layer cache comparator stores a separate length-$2m$ binary code for each axis and answers with $d_v=1$, bounded scores and a sign. With $L=M$, it can route to the designated layer (the comparator is described in Phase 7 §5). Phase 8 compares this capability to the precise frozen record-local shared model, **not** to arbitrary full prefill LastKV, and does not prove a general matched-depth $L=M$ separation: two exact arbitrary-nonlinear reads already suffice for shared keys. Fixed finite-depth finite comparison trees are covered only through their total unrolled cost. The single-read payload-independent lower bound genuinely separates with growing $M$ against a model that can select from $M$ independent key banks; it is not a proof of failure of realistic trained checkpoints.

The polynomial annihilator is an exact interpolation construction exploiting the permutation normalizer; the rational-code escape exploits the user-specified exact observation channel. Neither is offered as a claim of unprecedented polynomial interpolation or positional encoding. The new lower-bound step is the permutation-uniform directional concentration plus maximum-volume normalization before the local subspace/list argument. Its proof is internal to this memo and Phase 7's proved elementary small-ball argument; no external communication complexity theorem, narrow-bandwidth reduction, numerical-rank approximation or unsupported novelty priority claim is used.

**Verdict.** Two counterexamples change the conjecture materially: head number can trade for axis geometry even at fixed shared-key budget, and exact-real arbitrary adaptive routing can defeat the growing-axis wall without seeing payloads in its routing stage. The multi-head bound for payload-independent keys and the finite-tree bound for payload-dependent keys quantify genuine remaining walls. The affine continuous router and payload-dependent summed-head cases are the two exact unresolved boundaries. They are not relabeled as solved, and no empirical prediction is made.
