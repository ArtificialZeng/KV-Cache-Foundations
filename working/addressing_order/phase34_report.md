# Addressing Order, Phase 34 — adaptive Fourier passbands, predictable lists, and two dense reads

**Regime and verdict: TWO-DENSE-READ FINITE-BASIS CLOSURE (including fully query-dependent feedback and static payload-dependent keys); public-copy prefill lift; general deeper/adaptive-prefill frontier.** Let $T=2^m$, $m\ge16$, $M=m^2$ or $m^3$ independent permutation axes (position-only keys also $1\le M\le m^3$), shared or axis-specific binary payloads, $d_k=2m$ ONE common archived key bank, $A=100m$, $p=10m+32$, $\Delta=T^{-4}$, $\delta=L_{\rm dec}=2$, $H_1,H_2,L_s,d_v=\operatorname{poly}(m)$, strict $d_vp/(Mm)\to\infty$, per-input/query randomized $\varepsilon<1/10$, unrestricted receiving rank $r_d=T$. Base $\lambda=L_{\rm pre}=0$ (static record-local archive; no C=1 assumption). First queries may be arbitrary functions of the original query and seed; second queries arbitrary functions of the **entire** first rounded word ($B=H_1d_vp$, no feedback compression), or exact finite-basis observation. Arbitrary Boolean/real-function readout, hence all constant-depth ReLU steering/readout subclasses. Theorems A–C prove the wall for Phase 29's finite-basis arithmetic, including bank-dependent exact integer bases of length $L_s$ and integer coefficient bits $u_w=O(m)$, for each issued query on the union of its two counterfactual key banks (or public quantized-exponential arithmetic; clip scores only off the actual branch). No per-head basis common across queries, menu cap, denominator concentration, noise, dither or margin assumed. Position-only and arbitrary local label-AND-payload-dependent archive keys covered; explicit sufficient $m\ge2048$ positional, $m\ge32768$ content at $H_1,H_2,L_s\le8m^7,d_v\le5m^5,u_w\le512m$. The mechanism is **branch-synchronized Fourier passband → conditional-key local sampling and permutation size-biased energy → a SHORT LIST of possible target rows after read 1 → key-fiber locator wall**, not unrolling the exponential feedback menu as receiving coordinates. Theorem D lifts to public input-independent functional copy DAG prefill, $C=2^c,J=T/C,\lambda\ge1$, tail lag $\ell$, $G=F^{\lambda(\ell+1)}$, including positional and own-record payload-dependent receiving keys and explicitly bounded key leakage for affected-row content keys; e.g. $C\ge\sqrt T,G\le2^{m/16},\ell+1\le8m^7$ excluded at $m\ge4096$ positional / $65536$ own-record. These enormous $T_0=2^{m_0}$ are conservative proof thresholds, not practical benchmarks. Exact arbitrary continuous analog observations outside the finite-basis budget (Phase 33 A), only-actual-branch score-level hypotheses that do not supply a basis on the counterfactual union, arbitrary unstructured real-exp/accumulator-rounding arithmetic, genuinely adaptive/nonlocal prefill without public functional isolation, and unrestricted $\delta\ge3$ remain open. No unrestricted dense-prefill or full LastKV theorem inferred.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first: the small-TV-for-every-fixed-probe trap is real

### 1.1 Both reads genuinely dense: adaptive antitarget activation

Use the static positional bank containing all $m$-bit sign vectors $c(s)\in\{-1,1\}^m$ and a coordinate 1, padded to $2m$. Given an index $j$, the score $D(s,j)\ln 2$, where $D$ is Hamming distance, is realized by a query using $-\sqrt{2m}(\ln 2)c(j)/2$ and $\sqrt{2m}m\ln2/2$ on the constant coordinate. Thus the unnormalized weights are $2^{D(s,j)}$, denominator $3^m$, maximum normalized weight $(2/3)^m$, and **only the selected row has odd unnormalized weight**. A coordinate with raw binary values $v_s$ gives numerator $N=\sum_s2^{D(s,j)}v_s$. Multiply the nearest-$\Delta$ rounded output by $3^m$ and round to nearest integer: the error is at most $3^m\Delta/2<1/2$. Parity of the exact recovered integer N returns $v_j$. No near-one-hotness and no score above $m$.

A first uniform head can expose m independent marker bits on m separate coordinates (store $T$ times a bit at its marker row, zero elsewhere on that coordinate); the resulting feedback selects ANY j. This is affine steering in the marker bits, followed by finite-word Boolean parity parsing. The raw second observation is a dense weighted sum, not a point-copy word, even though this particular parity yields a copy-like answer. The feedback menu has T possible second queries. Padding with further independent marker coordinates can give much larger retained feedback; padding by zeros alone would increase nominal bits but not entropy. This mechanism selects a position already known from the first state; it has not computed inverse labels on all axes.

For exact finite-word query coordinates, round the common magnitude $a=\sqrt{2m}\ln2/2$ to the nearest grid value $\hat a$, and use constant-coordinate query $m\hat a$, sign-coordinate queries $-\hat a c(j)$. Target score remains exactly 0; other weights are $b^{D}$, $b=\exp(2\hat a/\sqrt{2m})$, $|\ln(b/2)|\le\Delta$. The $m+1$ exact score levels give a public integer indicator basis. Relative weights differ from ideal by factors in $[e^{-m\Delta},e^{m\Delta}]$; normalized probability vectors consequently have $\ell_1$ distance at most $e^{2m\Delta}-1\le4m\Delta$ for $m\ge16$ (use $e^z-1\le2z$ for $0\le z\le1/2$). Even multiplying the value error by $3^m$ still allows exact integer recovery at these bit widths. This is not a claim that arbitrary integer-parity decoding is a constant-depth polylog-width affine-piece ReLU computation.

### 1.2 A sharp physical branching counterexample (all fixed paths weak, adaptive perfect)

We strengthen the screen: even the *joint* first word and any **fixed second dense query's full word** can have tiny target TV, while adaptive success is perfect. Let $N_0=T/2$, $k=m-1$. Use the N0 mask rows with keys $(c(s),1)$ for all k-bit signs, and key zero for all other rows. One neutral row stores a designated bit X on the mask-value coordinate. Another neutral row stores $T$ times each of the k bits encoding a uniform selector $U\in[N_0]$ on separate marker coordinates. A uniform first head sees all marker bits exactly, plus the ordinary full first mask coordinate. Let $L_0=T^2$ and, conditional on U, the mask values $R_j$ be independent uniform in $\{0,\ldots,L_0-1\}$ for $j\ne U$, and uniform **even** members of that set for $j=U$. X is an independent fair bit. This is a legal correlated test distribution of raw records: use $2m$ axis-specific payload bits per mask row to store its integer, and k bits at the selector. Label permutations may be fixed, and the designated query is the label/axis of X. No local writer needs to know U to encode its own R. It is **not** the independent shared-payload hard distribution used in the lower bound below, nor an all-query solution.

Second query j uses the antitarget scores on mask rows as above, zero on neutral rows. In ideal arithmetic,
$$ Z_0=3^k+T-N_0,\qquad
 N_j=X+\sum_s2^{D(s,j)}R_s.                                      \tag{1} $$
With actual rounded query coefficients, mask target and neutral weights are **both exactly 1**, even though other weights are generally irrational. The rational ideal numerator can nevertheless be recovered from rounded observation: $Z_0<3^m<T^{8/5}$ (since $3^5<2^8$); the error after multiplication by $Z_0$ is at most
$$
 Z_0(4mT^2\Delta+\Delta/2)<(4m+1)T^{-2/5}<1/2
 \quad(m\ge128).                                                \tag{2}
$$
All raw values are at most $T^2$, hence grid magnitude at most $T^6<2^{p-1}$. All query constants fit p-grid range; scores $\le m$, no large-key dimension. Maximum second weight $\le2(2/3)^k$ and minimum positive. All exact real weights have at most $k+1$ distinct levels (neutral zero included). Quantized unnormalized weights with sufficiently fine O(m)-bit unit also realize the ideal rational witness directly. The first read is uniform, both reads rounded, two public scoring functions share the same positional bank. Select j=U from feedback and output recovered $N_U\bmod2=X$.

For any FIXED j, let the reader see the **entire** first and second words, not merely parity. Conditional on $U\ne j$, couple the worlds $X=0,1$ by shifting just $R_j$ down by 1. The uniform integer law and its shift have TV $1/L_0$ (overlap $L_0-1$ members); all other records can be identical. On overlap the unrounded numerator of **both** first and fixed j second queries is exactly unchanged, since X and $R_j$ have equal weights in each. Marker coordinates and denominators also unchanged. This is true for the actual rounded-coefficient exponentials, not just ideal powers of two. Rounding can only reduce TV. Conditional on $U=j$, TV is at most 1. Since U has the same uniform law in the two worlds, we obtain
$$
 \boxed{\operatorname{TV}(\text{full fixed path }j\mid X=0,1)
   \le N_0^{-1}+(1-N_0^{-1})/L_0,\quad
  \operatorname{TV}(\text{adaptive path}\mid X=0,1)=1.}           \tag{3}
$$
No argument that simply chooses a fixed second query having constant TV from adaptive success can be correct. Even using the joint first and second words rather than second word alone does not fix that assertion. The exact small checker uses powers of 2 and integer widths with Fraction arithmetic, tests the overlap coupling and the full fixed-path laws, and certifies (2) by integers. The independent-orientation phenomenon is different: Section 2 uses the common prefix, not an implication from a constant fixed-path TV. We do not import (3)'s correlated distribution into the theorem.

### 1.3 Finite packing, locator entropy, and query dependence

At T=4,8 or 16 one can encode all inverse labels in a single uniform finite-word observation: in each axis/label-bit coordinate put $T\Delta2^s$ times that bit of the local label at position s (zero-based), so the uniform output in grid units is its binary word. It recovers the whole permutation at these tiny T. Combine with the dense parity-selected read of §1.1 and raw payload fields to solve every query, with even one shared positional bank. Its bit requirement is $T+m$ before the first averaging, not O(m) asymptotically; the checker verifies explicit permutations and the exact T-bit word. Phase 33's exact analog rational-base channel is a different escape: exact real first observation can encode all T bits in one scalar, but any bounded integer-basis representation gives at most $(2T2^{u_w}+1)^{L_s}$ values for a binary coordinate, much less than $2^T$. No contradiction with a finite-basis theorem.

If the first sketch is query-independent and actually recovers inverse positions with error e for every label, ordinary entropy already gives
$$
 H(Y)\ge M\log_2(T!)-MT[h_2(e)+e\log_2(T-1)].
$$
Indeed for each label its inverse position is determined by prediction plus the error bit and, on error, one of T-1 alternatives; conditional entropy subadditivity proves the inequality. Since $\log_2(T!)\ge T\log_2T-T\log_2 e_{\rm Euler}$, full locator recovery cannot use polynomial m first bits. But this observation alone is not a lower bound for two dense reads: the first sketch need not recover a locator at all, may be payload-sensitive, and can differ for every query. In fact the elementary transcript-fiber trap $x+y=1$ gives covariance $-1/4$ on independent fair bits x,y. Conditioning on the first read and THEN asserting independent orientations is invalid. We tried coarse windows, Bloom and syndrome/packed-label sketches: neither these small examples nor the failure of fixed-path TV supplies an all-growing-M escape. The following proof includes arbitrary fully query-dependent first reads, does not assume label-only feedback, and places no restriction on the complexity of the steering function.

## 2. Theorem A: synchronized passband for adaptive branches

### 2.1 Exact finite-basis representation and a public description catalogue

Use grid units for values, $v=V/\Delta\in\mathbb Z^{d_v}$ with $|v_r|\le2^p$. For a fixed query/head the positive unnormalized score weights on the key bank, including the two possible key words at every local source, admit
$$ a(k)=\sum_{\ell=1}^{L_s}\vartheta_\ell c_\ell(k),
 \qquad c_\ell(k)\in\mathbb Z,\quad |c_\ell(k)|\le2^{u_w}.       \tag{4} $$
Basis reals may be irrational, arbitrary in magnitude and depend on the full counterfactual key bank. A repeated key has the same weight; one representation per distinct key suffices. As in Phase 29, this covers exact rational common denominators, quantized unnormalized exponentials (integer coefficient after choosing common unit), and actual exponentials with bounded score-level union. We use exact multiply-accumulate before normalization and final deterministic rounding. Off an actual branch clip off-support scores to the cap A; the basis assumption is for the resulting weight vector on the full counterfactual union of that bank for issued queries. This is automatic for universal finite-basis arithmetic such as quantized exponentials. If one only assumes at most $L_s$ score levels on the actual orientation of each adaptive branch, but not the counterfactual union, the present theorem does not infer that stronger property. For the analytic proof, non-occurring branches or malformed descriptions need arbitrary default dummy outputs, not legal physical queries.

Here is the useful finite catalogue even when bases themselves were not public. Put $L=L_s,u=u_w$. From any integer coefficient matrix in (4), take r independent columns spanning its column space and r independent rows of the reduced matrix, $r\le L$. The retained integer coefficients still have magnitude $\le2^u$. Solve the invertible $r\times r$ pivot system $C_0\theta=a_0$ with actual weights at the pivot keys. The resulting reals are exactly determined by r p-word keys and the integer matrix $C_0$. For any key in the finite key alphabet choose the lexicographically first bounded integer coefficient vector representing its exact weight in this basis; if none, use 0 (off the represented bank). Pad coordinates to length L. There is thus a public finite catalogue of descriptions for each fixed query vector/head, of at most $2^\gamma$ elements, with
$$
 \gamma=\lceil\log_2(L+1)\rceil+L d_kp+L^2(u+2).                 \tag{5}
$$
This counts padded pivot keys and padded signed matrix entries, including r. Noninvertible descriptions use dummy coefficients; existence of at least one valid description on the desired bank follows from the pivot argument. Choose the lexicographically first valid one given the *whole counterfactual bank*, so it is orientation-invariant. No complexity bound on this analytic canonicalization is needed. For score-level normalized-weight rounding, choose instead the catalogue of exact score levels (one pivot key per level, assign indicators); the same bit bound suffices. Importantly, for any FIXED public description the integer coefficients at one row depend only on that row's key. The catalogue is not a list of all banks, and does not pay entropy of all values.

The augmented integer observation in a fixed query/head consists of sums
$$
 A_\ell=\sum_t c_\ell(K_t),\qquad
 B_{\ell,r}=\sum_t c_\ell(K_t)v_{t,r}.                            \tag{6}
$$
These determine the exact quotient, its rounded word and any deterministic parsing, including payload-dependent denominators. With score-level indicators they also determine per-score-level normalized-weight rounding followed by exact accumulation. We do not treat arbitrary termwise product/accumulator rounding as equivalent to (6). A finite public value alphabet extension can replace numerator sums by level/value counts, changing d and carrier bounds explicitly; not used in our constants.

In base, fix labels A, seed, the two record-local key/value alternatives for the shared binary payload at each record, and let independent $x_g\in\{0,1\}$ choose endpoints. Axis-specific tasks are restricted to the legal shared-bit subset. Let i be the target row of q. The first augmented observation is $a_0+\sum_g x_g a_g\in\mathbb Z^{d_1}$, $d_1=H_1L(d_v+1)$. Let $y$ denote its actual first feedback word (a deterministic function of this sum). Every second query is determined by q,y,seed. For fixed y and its selected public basis descriptions, let $b_{y,0}+\sum_g x_g b_{y,g}\in\mathbb Z^{d_2}$ denote the second augmented observation, $d_2=H_2L(d_v+1)$. The first basis is common to all y at this fixed bank; the second basis may vary freely with y. Set $d=d_1+d_2$.

For finite p-bit first feedback there are at most $2^B$, $B=H_1d_vp$, distinct y. For exact finite-basis first feedback, index the branch by its **integer sum itself**, in a finite cube as below, and parse the exact real observation using its chosen first description. Then $B=d_1\log_2 P$ suffices for the branch index. This does not discretize the actual real quotient or restrict the steering; a public branch description includes the first basis so even arbitrary real-function steering of this exact observation is a well-defined public candidate. In all cases the total number of candidate descriptions per original q is at most $2^{B_*}$, where
$$ B_*=B+(H_1+H_2)\gamma.                                       \tag{7} $$
There is no assumption $B_*=o(m)$. This quantity enters only **logarithmically in the candidate count**, not in the receiving dimension.

### 2.2 Synchronized convolution on the partition of the first word

This is the crucial new lemma. State it for independent Bernoulli source orientations and integer contributions, with up to n sources each affecting at most R archive rows. All possible offsets and sums in (6) have magnitude $\le T2^{p+u}$; each source contrast is bounded by $2R2^{p+u}$ (take $R\le T$). Put
$$
 p_a=p+u+\lceil\log_2(2R)\rceil+3,\quad
 l=p_a+m+3,\quad P=2^{l+1}.
$$
The cube of integer sums injects into the finite product group $(\mathbb Z/P)^d$; this large group is a proof device, not extra observation precision. Frequencies are $\xi\in(\mathbb Z/P)^d/P$. The first coordinate parsing defines disjoint cells $C_y$ partitioning $(\mathbb Z/P)^{d_1}$ (extend arbitrarily outside actual support). Fix i; let $\mu_y$ be the law of the joint augmented observation along fixed candidate y conditional on $x_i=0$, all other orientations fair, and let $v_y=(a_i,b_{y,i})$. Conditional on $x_i=1$ its translated law is $\tau_{v_y}\mu_y$. The first marginal of EVERY $\mu_y$ is the same law $\mu^1$, and EVERY $v_y$ has the same first component $a_i$. The exact TV of the enhanced adaptive transcript, giving the decoder both augmented sums on the realized branch, is
$$
 D_{\rm ad}=\tfrac12\sum_y
  \|1_{C_y}(a)(\mu_y-\tau_{v_y}\mu_y)\|_1.                     \tag{8}
$$
This enhancement recovers actual output, so its Bayes probability of predicting $x_i$ is at least actual success. No independence is asserted conditional on y.

Use the even periodic trapezoid $\phi_\tau$: 1 for distance to integer $\le\tau$, 0 for distance $\ge3\tau$, linear on the two intervening intervals. Let $\tau=2^{-14}$, Fourier coefficients $k_j$. Its series is absolutely convergent by two integrations by parts (piecewise linear); it converges to the function by convolution with the finite geometric-sum Fejer kernel (nonnegative integral 1, mass outside any fixed interval tends to zero). In detail for $g(x)=(1-e^{2\pi ix})\phi_\tau(x)$, integral of $\phi_\tau$ is $4\tau$, derivative absolute integral 2, second derivative total variation $2/\tau$. On its support $|1-e^{2\pi ix}|<24\tau$; hence $\|g\|_1\le96\tau^2$ and $\|g''\|_{TV}<112$ by the product rule. Thus $|k_j-k_{j-1}|\le\min(96\tau^2,4/j^2)$ for $j\ne0$ and the first bound at j=0. Sum through $|j|\le1/\tau$ and bound the inverse-square tail by its integral, obtaining
$$ \sum_j|k_j-k_{j-1}|<256\tau=1/64.                            \tag{9} $$
Let $K_y=\sum_j k_j\delta_{j v_y}$ on the finite group. Its Fourier multiplier is $\phi_\tau(\langle\xi,v_y\rangle)$; the signed shift difference has total variation norm bounded by (9).

Call a branch **certified** if there exists a character with
$$
 \|\langle\xi,v_y\rangle\|_{\mathbb R/\mathbb Z}>\tau,
 \qquad |\widehat\mu_y(\xi)|>\frac{1}{128\,2^B P^{d/2}}.
                                                                    \tag{10}
$$
For a noncertified branch, Parseval on the finite group (geometric-sum orthogonality) and Cauchy-Schwarz imply
$\|\mu_y-\mu_y*K_y\|_1\le1/(128\,2^B)$: the multiplier error vanishes on the flat passband and elsewhere its magnitude is at most 1. The same holds for its translated version. Summed over all noncertified branches both approximation errors cost at most $1/64$. This part pays a tiny threshold **inverse** in the menu count, but only its logarithm will enter energy. The shift cost is different: after convolution restrict to each branch cell BEFORE summing. Then
$$
\begin{split}
 \sum_{y\ {\rm noncertified}}
 \|1_{C_y}(a)\,\mu_y*(K_y-\tau_{v_y}K_y)\|_1
 &\le \sum_j |k_j-k_{j-1}|
       \sum_y \Pr_{a\sim\mu^1}(a+j a_i\in C_y)\\
 &\le \sum_j |k_j-k_{j-1}|<1/64.                                \tag{11}
\end{split}
$$
For EACH j the inner sum is exactly 1 because the first-coordinate translate and the nuisance first law are common to ALL branches. The sum over just noncertified branches is at most 1. Unlike separately applying the nonadaptive shift-TV lemma to each branch, the kernel shift cost is paid ONCE, not $2^B$ times. This holds for arbitrary grid/carry parsing and arbitrary steering (also arbitrary tie convention), no regularity of the branch cells. On certified branches simply bound restricted TV by half the two branch masses. Therefore
$$
 \Pr_x[y(x)\text{ certified}]\ge D_{\rm ad}-1/64.              \tag{12}
$$
The probability uses a fair target orientation too. This is a statement about a **realized** branch, not just existence of a candidate somewhere in a huge menu. The fixed-path countermodel (3) does not contradict it.

### 2.3 A constant-phase witness, at only additive logarithmic cost in feedback

Let $D_{qyg}=(a_g,b_{y,g})$. By independence on the **original** cube,
$|\widehat\mu_y(\xi)|^2=\prod_{g\ne i}(1-\sin^2(\pi\langle\xi,D_{qyg}\rangle))$ (offset contributes only a unit phase). From (10), using $1-z\le e^{-z}$ and $\sin(\pi v)\ge2v$ for $0\le v\le1/2$, every certified branch has a witness
$$
 f_i\ge t_*^2,\quad \sum_{g\ne i}f_g\le L_*,
 \quad f_g=\sin^2(\pi\langle\xi,D_{qyg}\rangle),\quad
 t_*=2^{-13},\quad L_*=d(l+1)+2B+14.                             \tag{13}
$$
Here $\ln2<1$ and threshold denominator squared in (10) is $2^{14+2B}P^d$. The target phase does **not** decay exponentially with B. Taking a naive fixed-branch TV bound would instead give a vanishing target phase. Equations (11)–(13) are the first step beyond Phase 33's menu unrolling; they do not by themselves establish a wall. In particular an omniscient choice of second query can simply select the target. We must account for the fact that the branch was chosen from the first observation.

## 3. Theorem B: from successful dense-dense read to a short feedback-selected list

### 3.1 A local cluster formulation

First prove for the following exact setting (base is R=1,n=T). There are n active raw positions, with residual labels independently uniformly bijective on each axis; all outside records and public seed fixed, residual label sets known as public data. Query q ranges over these Mn labels, uniform, targets one active position i. For each active position g, a disjoint set of at most R final archive rows depends only on its own local labels $A_g$, shared bit $x_g$, and the fixed public outside data. All other archive rows are fixed. Maps inside a cluster may be arbitrary nonlinear finite-word; its two endpoint key banks collectively denoted $W_g$, depending **only** on $A_g$ given the public data. This includes arbitrary local label+payload-dependent key and value maps. Let w be an upper bound on number of bits to describe $W_g$ not already public: positional w=0; own-record key scope $w\le2d_kp$; arbitrary affected-row keys $w\le2R d_kp$. Full bank of key pairs W and fixed outside keys is determined by these local tags. Nothing in the real reader needs to know W. A proof-side list will be allowed W as extra information; Section 4 pays for that information.

For each fixed original q, public candidate consisting of its y and **all basis descriptions** in (7) and frequency $\xi$, define f_g by (13) using that candidate's local integer coefficients (dummy when an invalid representation). These are bounded real functions $[0,1]$ of $A_g$ alone. This is why the finite catalogue matters even for key-dependent bases. A canonical valid description selected from the whole W bank can be label-dependent, but the functions attached to every fixed member of the catalogue are record-local. Let
$$ \bar f_g=\mathbb E f_g(A_g),\qquad
 m_g(W_g)=\mathbb E[f_g(A_g)\mid W_g],\qquad
 \mu=\sum_g\bar f_g.                                            \tag{14} $$
Use the **single-position uniform tuple marginal** prior and conditional key fiber; neither conditional law is a posterior given the full key bank or the first transcript. In particular we do not require independent actual tuples after observing W. For each fixed candidate, $m_g(W_g)$ is another local bounded function of the prior permutation tuple. Expectations in this section are conditioned on public data only unless W_g is explicitly specified.

### 3.2 Size-biased exact permutation forcing on local laws

We reproduce the elementary concentration step in full. For $X=\sum_g h_g(A_g)$, $0\le h_g\le1$, write $\nu=\mathbb E X$. If $\nu=0$, X identically 0. Otherwise select g with probability $\mathbb E h_g/\nu$ and, independently of the original bank, choose a new tuple for g according to its prior uniform tuple law tilted by $h_g/\mathbb E h_g$. Force that tuple at g by swapping on each axis the desired label from its actual position with the one at g. For a given desired label and forced permutation there are exactly n precursor permutations (one for each original label at g, with inverse swap); hence the resulting bank is **exactly** uniform conditioned on that tuple, and axes remain independent conditional on the tuple. At most $c_0=M+1$ local positions change. The resulting $X^s$ is size-biased:
$$
 \mathbb E[X F(X)]=\nu\mathbb E F(X^s),\qquad
 |X^s-X|\le c_0.                                                  \tag{15}
$$
Use here the unconditioned permutation prior, **not** its law inside a key or transcript fiber. For $a(t)=\mathbb E e^{-tX}$, $-a'(t)=\nu\mathbb E e^{-tX^s}\ge\nu e^{-tc_0} a(t)$. Integrate from 0 to $1/c_0$ and apply Markov:
$$
 \Pr[X\le\nu/2]\le e^{-\nu(1/2-e^{-1})/c_0}
                 \le e^{-\nu/(8c_0)}.
$$
Similarly $b'(t)\le\nu e^{tc_0}b(t)$ for $b(t)=\mathbb E e^{tX}$, so if $\nu\le K$,
$$
 \Pr[X>4K]\le e^{(-4K+\nu(e-1))/c_0}\le e^{-2K/c_0}.             \tag{16}
$$
The elementary $8/3<e<3$ follows from the factorial series, giving both constants. Both tails are needed. The upper-tail transfer applies to the local conditional means $h_g=m_g(W_g)$, which have precisely the same total expectation as f by conditional expectation. This avoids the assertion that conditioning on W leaves a uniformly forced permutation.

Let
$$
 D_*=d(l+1)+B_*+\lceil\log_2(MT)\rceil+16,qquad
 K=16c_0(L_*+D_*+1).
$$
Union over at most $MT\,2^{B_*}P^d$ public (query, candidate, character) triples. The log of this quantity is at most $D_*-16$ in base 2. If $\mu>K$, realized $\sum f_g\le L_*+1$ implies the lower tail since $K>2(L_*+1)$. If $\mu\le K$ but $\sum_g m_g(W_g)>4K$, the upper tail (16) applies. The two failures summed over all triples have probability less than $1/128$ (use $e^{-2D_*}2^{D_*-16}$ and $D_*\ge16$; upper tail is smaller). Consequently on one common high-probability event,
$$
 \sum_g f_g\le L_*+1\quad\Longrightarrow\quad
 \mu\le K,\qquad \sum_g m_g(W_g)\le4K                           \tag{17}
$$
simultaneously for ALL candidates, even the one eventually selected by the actual adaptive feedback. Note the cost is polynomial in **B**, not $2^B$. Unlike Phase 24's chronological marked means, $m_g$ here depends only on the local key fiber; the upgrade from realized to conditional energy comes from the two unconditional tails, not a conditional permutation law. This makes the ultimate high list computable from W and y alone, without unknown past labels.

### 3.3 Common-carrier entropy bounds the length of the list

Fix an actual W bank, a query and a chosen candidate (basis descriptions canonical from W, q,y as above). For any $\theta>0$ define the candidate's high list as all positions g for which some character has $m_g(W_g)\ge\theta$ AND total conditional energy $\sum_h m_h(W_h)\le4K$. This list is independent of actual endpoint values once W and the public q,y are fixed. In particular there is **no** dependence on the actual unmarked label tuples.

We prove its pathwise cardinality bound by synthetic independent sampling; the real groups need not be independent. For the fixed W draw artificial local tuples independently from $\mathcal L(A_g\mid W_g)$, and retain each with probability $\rho=1/[8(4K+1)]$, independently. Let the retained increment vectors be $Y_g\in\mathbb Z^d$. For each high position g choose one witnessing character from the fixed list definition, before the artificial drawings. Conditional on retaining g, its expected retained nuisance squared-sine energy is at most $1/8$; with probability $\ge3/4$ it is $\le1/2$, independently of its own drawn vector. On this event the product of other squared cosines is $\ge1-\sum f_h\ge1/2$. For fair independent Bernoulli coefficients $b_g$ on the retained vectors, testing the character of $S=\sum b_gY_g$ gives conditional target shift-TV $\ge\sqrt{f_g/2}$: its complex expectation difference has magnitude $2\sqrt{f_g}\prod|\cos|$, and TV is at least half that difference. The binary entropy curvature $1-h_2((1-v)/2)\ge v^2/(2\ln 2)$ (differentiate twice, equality/zero derivative at v=0) implies mutual information $I(b_g;S)\ge f_g/4$ when that noise event holds. This uses the binary error-bit entropy bound for Bayes prediction; when noise is larger use nonnegative information.

Conditional on drawn/retained vectors, independence of the artificial bits gives $\sum I(b_g;S)\le H(S)$ by conditional entropy subadditivity. Expectation over draws and retention therefore charges at least $\theta/[64(4K+1)]$ bits per high position. Each coordinate of the sum fits at most $2^l$ integers: the bound $n\le T$, increment magnitude $\le2^{p_a+1}$ gives $2n2^{p_a+1}+1\le2^l$. Thus
$$
 |\mathcal H(q,y,W)|\le\frac{64(4K+1)d l}{\theta}.              \tag{18}
$$
This is true for every possible W and each candidate individually, regardless of whether it satisfies (17). We will choose just the canonical candidate from W and actual y, not union the high lists of all candidates. Synthetic conditional draws from distinct fibers are legal auxiliary distributions; they are not the conditioned actual permutation.

### 3.4 Low-mean witnesses cannot cover many true slots

Stack the increments of group g over ALL q and candidate descriptions. This stack may have an enormously large number of rows, but for a fixed W_g every numerator contrast is a fixed integer linear combination of the at most $2R d_v$ endpoint value words, while denominator contrasts are already fixed. Thus its real linear carrier dimension is
$$ s_0=2R d_v+1. $$
Every candidate uses coefficients determined by its own public description and the two local keys, so the statement holds even with bank-dependent basis selection and a large feedback menu. An injective set of at most $s_0$ coordinate projections on this fixed carrier exists by taking independent rows of a basis matrix. Projection gives an **integer** vector with the same coordinate bound. Any evaluated candidate/query character pulls back to a real linear functional of those pivot entries. No rational carrier basis is required.

Condition just on W_g; draw a local tuple and one uniform axis slot (its query label is the actual label of the draw). Call it low if some candidate and character have $f_g\ge t_*^2$ but $m_g(W_g)\le\theta$. The witness may be completely draw-dependent and see every possible y. Take $N_s=\lfloor1/(8\theta)\rfloor$ independent synthetic copies of this local experiment. For any low copy choose its witness using that copy alone. Conditional on it, mean squared-sine noise from other copies is at most $N_s\theta\le1/8$, hence noise $\le1/2$ with probability $\ge3/4$. The same Bernoulli-sum entropy calculation as §3.3, now on the carrier pivots of all copies, bounds the sum of bit informations by $s_0 l$ when $N_s\le n$. Consequently for $0<\theta<1/16$,
$$
 \Pr[\text{low}\mid W_g]\le 128\theta s_0 l/t_*^2.              \tag{19}
$$
Indeed $N_s\ge1/(16\theta)$ and $3N_s\Pr[\text{low}]t_*^2/16\le s_0l$. The chosen witness for each copy can vary over both the query and the entire second-query menu: only the local **carrier** dimension enters. This is where a count of catalogue vectors instead of pivots would be disastrous under strict value surplus. Averaging (19) over W_g and uniform g proves it for uniform true label slots; no conditional uniformity of labels is asserted. Set
$$ \theta=2^{-40}/(s_0l),\qquad
 L_{\rm list}=\left\lceil2^{46}(4K+1)d s_0l^2\right\rceil.         \tag{20} $$
Since $t_*^2=2^{-26}$, (19) is at most $1/128$. If $N_s>n$ we already have the explicit small-n alternative $n<2^{37}s_0l$; otherwise all the entropy bounds hold.

### 3.5 The reduction to a first-feedback locator

Suppose the actual two-read solver has mean error e on uniform target slots and independent fair payloads (averaged public seed). At fixed label/endpoint data the actual first and second integer augmentation is a sufficient enhancement of observations; as before $\mathbb E D_{\rm ad}\ge1-2e$. Independently for every fixed public selection, the energy probability failure in (17) is at most $1/128$ and the low witness probability in (19) at most $1/128$. A realized certified branch has a witness by (13); outside failure and low event, that witness puts the true target i in the high list for the **realized** y and the canonical chosen basis descriptions. From (12),
$$
 \boxed{\Pr[i\in\mathcal H(q,y,W)]\ge1-2e-1/64-2/128
                          =1-2e-1/32.}                          \tag{21}
$$
The high list can be computed given just the public data, q, **actual first feedback** and proof-side oracle W. For exact first feedback, the branch index used in the catalogue is its augmented integer sum: the locator may receive that enhanced first sum (one fixed finite-basis read) and parse it. It needs no second observation, actual unknown labels, candidate chosen by observing the target, or unknown prefix of the permutations. For rounded feedback the actual word suffices. List length $\le L_{\rm list}$, independent of $2^B$. In base $e<.1$ gives hit $>.768$, and later $e\le(4/3)\varepsilon$ suffices for hit $>3/5$. **This alone is not a lower bound**; W is a large oracle and there may be a short list if feedback already localizes. The next theorem is necessary to close the argument, and charges W without paying its entire entropy per query.

## 4. Theorem C: one fixed dense read cannot localize a short list, even with pair-key oracle

### 4.1 Key-fiber regrouping (including payload-dependent keys)

Continue §3.1; W is the whole bank of **two possible** local cluster key banks, fixed conditional on each local label tuple, not chosen by the actual payload. Consider any locator with one fixed-query finite-basis observation (possibly all augmented integer statistics), plus oracle W, outputting at most Klist raw positions for q. Suppose its mean hit rate on uniform residual labels, independent fair raw bits and uniform target slots exceeds $3/5$. We give a bound that applies to this apparently strengthened locator and thereby to (21). Do not grant W to the actual two-round network.

Draw an independent uniformly random partition of the n active raw positions into full groups of size b and one remainder of size <b (discard if empty). Choose target query among full groups, losing at most $b/n$ of original mass. For positional keys use b=2 and exact swap of the two label tuples of each pair. For content keys choose b a power of two with
$$ \log_2 b\ge128(w/M+3).                                       \tag{22} $$
For base own-record keys (even payload-dependent) at growing M choose $b=2^{8192}$, because $w\le 2d_kp\le48m^2$ and $M\ge m^2$. This large proof block is explicitly accounted for. The actual input has no such physical chunk restriction.

Sample canonical label bank $A^0$ uniform before seeing W. In each full group condition on its unordered label set on every axis and on the local tags $W_g$ of each member. Choose an independent second ordering $A^1$ from the same exact fiber. These fibers exist (contain $A^0$), and conditional on unordered sets and tags $A^0$ itself is uniform in the fiber. For arbitrary positional key map exact pair swap instead of independent draw ensures distinct inverse endpoints. Fix a public independent fair-bit **payload profile at positions**, not necessarily block-constant, for this locator experiment; do not swap these bits. For each group independently choose orientation bit selecting the canonical or the alternative label ordering at its positions. All keys in W (both possible raw-bit cases) remain invariant: conditioning on actual keys alone in a payload-dependent model would not suffice. Thus actual key bank also invariant given the fixed payload profile. Both endpoint values of the entire influenced union are determined by local endpoint labels, fixed payload profile and public outside data. No new source can affect another disjoint cluster.

For every partition the actual label bank has exactly the original uniform permutation prior as its marginal (conditional on unordered sets/tags, either endpoint has the correct joint local law). It is therefore independent of the random partition, also jointly with actual independent payload profile and public seed. Alternative endpoints are locally generated conditional on canonical local labels, independent across groups given those labels; unmarked canonical labels are still uniform residual injections in each axis after any previous group's canonical labels and auxiliaries. The mark revealing W costs at most b w per group, not W's product with number of queries. Remainder raw labels and payloads and all fixed rows are public after freezing; after this freeze the unmarked residual law inside full groups remains exact. These facts hold without globally conditioning permutations on W.

### 4.2 Collision and independent-partition detour costs

For a b-slot group with unordered label sets fixed, the unmarked conditional entropy of the ordered permutations is $M\log_2(b!)$. The tag costs at most bw bits. The sum of the inverse-position marginal entropies (over all Mb label slots) is at least the conditional joint entropy by subadditivity. Thus the mean entropy deficit of one inverse position compared with uniform on b positions is at most
$$ w/M+\log_2 b-\log_2(b!)/b\le w/M+\log_2 e_{\rm Euler}.       \tag{23} $$
Here $\log b!\ge b\log b-b\log e_{\rm Euler}$ by integration. For any distribution P on b locations, binary log-sum on its largest atom gives $p_{\max}\log_2 b\le D(P\Vert U_b)+1$. Two independent draws of the same inverse have collision probability $\sum_s P_s^2\le p_{\max}$. Averaging (23) proves endpoint position collision $<1/128$ by (22); for exact positional pair swap it is zero. This averages entropy over the true fibers, not worst-case fiber size.

Given the actual input, q and seed the locator list (including its oracle W) is fixed; the independent random partition, conditional on the target being in a full group, places any other given position in its group with probability $(b-1)/(n-1)$. This follows from uniformity of the partition under all permutations of positions fixing the target. Therefore probability the list contains **any other position in the group** is at most
$$ (b-1)Klist/(n-1).                                             \tag{24} $$
In particular it bounds hitting the alternate inverse position when distinct, whatever its conditional distribution is. This detour bound does not assume the alternate endpoint is uniformly distributed inside the key fiber. It uses only independence of the random partition from the actual input and q, including W (a deterministic local-label function of the actual input). If $n\ge128b$ and $n-1\ge128b Klist$, loss from remainder and detour each $\le1/128$.

For analysis fix endpoint data, canonical target label q and its group i. True target lies at one of two fixed endpoint positions according to orientation $x_i$. From the first observation and the known endpoint positions, predict the orientation if the list contains exactly one of two distinct locations, otherwise toss a fair bit. This analytic prediction is a function of the **one fixed first augmented observation**, fixed endpoint data and invariant W. On distinct endpoints its advantage equals probability true location in list minus probability alternate location in list, with both/neither canceling; collision loses at most its probability. Total mean advantage, averaging over full-group slots, is at least hit minus remainder, collision and detour:
$$
 \mathbb E\operatorname{TV}(\text{first sum}\mid x_i=0,1)
 >3/5-3/128> 1/4+(3/4)(.42).                                   \tag{25}
$$
Thus fraction of slots with TV at least 1/4 exceeds .42, since TV bounded by 1. This is a Bayes bound on an orientation experiment; it does not require the real reader to know the alternate endpoint positions. It does not assert independence after conditioning on first feedback.

### 4.3 Apply the integer marked-entropy law to the one remaining dense read

We invoke the previously proved self-contained Phase 24 Theorem A (constant form also reproduced in Phase 29 §2.1). Its exact hypotheses: n' groups of b true slots per axis, uniform unmarked residual permutations and locally generated auxiliary data, common mark of entropy at most n'w', integer increments reconstructible from that mark and local data (or previous local history) in real carriers of dimension at most s, each coordinate bounded by $2^{p'+1}$. If mean fraction with target-shift-TV at least 1/4 is >.42, for $n'\ge128$ it proves
$$
 n'\le2^{30} C_\beta(K_a+1)d_1s\,l'^2,qquad
 \beta=1+w'/(Mb),\quad C_\beta=2^{9+\lceil8(\beta+1)\rceil},\quad
 l'=p'+m+3,\quad K_a=8[d_1(l'+1)+\lceil\log_2(MT)\rceil+16].     \tag{26}
$$
Recall why this lemma does not enumerate marks: it converts fixed-observation TV into a constant-phase character (the one-branch version of §2), uses a mean-one product martingale to bound posterior predictable sine energy, independent synthetic sums to bound high incidences and local-carrier pivot sampling to bound low witnesses, then pays mutual information of the common mark once by the per-slot KL chain rule against unmarked residual injections. The explicit constants and proof are in Phase 24 §§2.1–2.6; no external lower-bound black box is used. The posterior is never replaced by a product law.

Here there are $n'=\lfloor n/b\rfloor$ full groups, w'=bw, and the **first** dense read has fixed queries (arbitrary q-dependent) and bases determined by public data and invariant W. After fixing the full mark, a group contrast is the linear image of its at most $2bR d_v$ archive endpoint value words, plus a possible fixed denominator offset. Thus $s=2bR d_v+1$ suffices and $p'=p+u+\lceil\log_2(2\min(T,bR))\rceil+3$ suffices for magnitude. Actual local row alternatives reconstruct from their own group data, fixed outside and W; the group contains the input records of all its original disjoint clusters. Local basis coefficients may depend on the full marked bank but not actual orientation, exactly as required by (26). The two counterfactual key banks are preserved by fiber sampling; steering is no longer present because the list was computed from the first observation and W alone. (25) supplies the stated good fraction. This verifies all hypotheses, including unmarked uniform injection **before** marking W. It covers arbitrary Boolean parsing of first sums and marks, not just ReLU.

Combining with Theorem B, whenever $e\le(4/3)\varepsilon<2/15$, (21) gives hit $>3/5$. Therefore either n is below one of the displayed small size conditions (including $n<2^{37}s_0l$, $n<128b$, $n-1<128 b L_{\rm list}$, or $n'<128$), or (26) applies. Neither case is an exponential-menu bound. This is the desired two-dense-read capacity theorem in the local cluster setting.

## 5. Explicit thresholds, base closure and the public-copy prefill lift (Theorem D)

### 5.1 Uniform polynomial accounting and conservative base thresholds

Use the same representative ceilings $H_1,H_2,L_s\le8m^7,\ d_v\le5m^5,\ u_w\le512m$ as earlier phases. Arbitrary fixed polynomial resource exponents follow by the explicit equations with corresponding thresholds. At $m\ge2048$, $p\le12m$, $d_kp\le24m^2$, $d\le2^{10}m^{19}$. Both l+1 and l'+1 are $\le2^{10}m$ since R and $\min(T,bR)$ at most T (plus the indicated constant padding). For either rounded or exact finite-basis first feedback, $B\le2^{20}m^{20}$. Indeed exact first sum branch index length $d_1(l+1)$ and actual rounded B both obey this. Catalogue bits $\gamma\le2^{17}m^{15}$ from (5) ($u+2\le2^{10}m$, $L^2\le2^6m^{14}$, $L d_kp\le2^8m^9$). Hence $B_*\le2^{22}m^{22}$, $L_*\le2^{22}m^{20}$, $D_*\le2^{23}m^{22}$, and $K\le2^{30}m^{25}$ because $M+1\le2m^3$. These bounds count **all** possible bases and first words logarithmically. They never bound actual number of distinct second queries by a polynomial.

We have $s_0\le 2^4 R m^5$, $N_s\le2^{37}s_0l\le2^{51} R m^6$, and from (20), $L_{\rm list}\le2^{116}R m^{51}$ (use $4K+1\le2^{33}m^{25}$; the sum of power-of-two exponents before ceiling is $46+33+10+4+20=113$). The locator capacity (26) gives $K_a+1\le2^{14}d_1m$ and, using $s\le4bR(d_v+1)$, $n'\le2^{66}C_\beta bR H_1^2 L^2(d_v+1)^3 m^3$. Multiply by b and account for remainder, with $n\ge128b$, to obtain
$$ n\le2^{67} C_\beta b^2 R H_1^2 L^2(d_v+1)^3m^3
      \le2^{88} C_\beta b^2 R m^{46}.$$
The other small-size alternatives above are subsumed by $2^{126}C_\beta b^2 R m^{51}$, including $n-1<128 b L_{\rm list}$ and $\lfloor n/b\rfloor<128$. Thus the clean all-cases necessary bound under the representative caps is
$$
 \boxed{n\le 2^{126} C_\beta b^2 R\,m^{51},\qquad
        \beta=1+w/M.}                                         \tag{27}
$$
If b>n this is immediate. It is nonvacuous for the stated w scopes. Formulae (5),(7),(13),(17),(20),(22),(26) give the sharper exact dependence on $H_1,H_2,L,u,d_v,R,p,M,B$ without using the cap m-exponents. No rank cap on either receiving matrix occurs.

For static R=1,n=T:
- positional keys: b=2,w=0,$C_\beta=2^{25}$; log RHS of (27) $\le153+51\log_2 m<m$ for all $m\ge2048$ (check $153+51\cdot11=714$).
- arbitrary record-local content keys, including payload-dependent: w$\le2d_kp$, $b=2^{8192}$, $\beta\le49,C_\beta\le2^{409}$. Log RHS $\le126+409+16384+51\log_2 m=16919+51\log_2m<m$ for $m\ge32768$ (check $16919+765=17684$). The collision inequality (22) holds since $128(48+3)=6528<8192$. All thresholds improve thereafter since $m-a\log_2m$ increases on these intervals (derivative $1-a/(m\ln 2)>0$). We make no physical-context claim at the minimum model m=16.

Thus the base exact or rounded TWO-DENSE-READ problem is closed at both growing axis scales, with query-independent OR query-dependent first query, arbitrary finite-word or exact finite-basis feedback steering, arbitrary Boolean output, true full-word carries, all orientation-dependent denominators, and arbitrary receiving rank. In particular the common-bank $2m$ bit key budget enters the **key fiber** charge, not a rank assertion. We have not restricted first read to a label-only summary, to a common global sketch, to small feedback entropy, or to an exact point-copy second read. ReLU is a subclass; no special mask-count assumption. The proof does not infer these conclusions for an unbounded analog exact exponential observation outside (4).

### 5.2 Multi-layer LastKV lift with public functional copy dependencies

Theorem B's concentration used LOCAL source contrast functions; an arbitrary graph over labels cannot be silently fixed. Here is an optional lift in the public-envelopes scope of Phases 30/32. Adopt effective write rounds $\lambda$ within each chunk, only final archive committed, one common $2m$ bank per layer and final. Functional exact/rounded-copy references including residual own state and seam components count toward fan-in F; the actual data dependency graph is public and input-independent. Nonlinear local writer arbitrary but no other information flow, e.g. no dense residual attention leakage. For target chunk of length N=C with lag $\ell$ subsequent commits, a=$\lambda(\ell+1)$, $G=F^a$. Every final row affected by target chunk is in it or a later chunk, and has at most G backward raw ancestors in target chunk (induct on vertical rounds/chunk commits). Total incidence of target raw sources versus final rows $\le(\ell+1) N G$. Discard sources influencing more than $R_*=8(\ell+1)G$ final rows (fraction <1/8). On remaining sources the conflict graph joins vertices sharing any final descendant. Degree at most $R_*(G-1)$: each of at most $R_*$ descendants involves at most G sources. Greedy coloring uses $q_0=8(\ell+1)G^2+1$ colors. Discard color classes smaller than $N/(8q_0)$; mass lost at most 1/8. At least 3/4 target sources eligible.

As in Phase 20, sample seed weighted by eligible fraction and then a color by its size before labels/payloads. Choose target uniformly in the selected class. Error averaged over this public selection and actual record inputs at most $(4/3)\varepsilon$: original joint experiment picks uniform target position and axis, labels/payloads independently of seed, so per-input/query error bound applies; eligibility independent of input records. Conditioning on eligibility costs at most reciprocal 3/4. Fix outside records after class selection. Remaining labels are precisely residual independent permutations on $n\ge N/(8q_0)$ active positions. Final rows outside all their influence clusters fixed; each affected row depends on one active raw record only; $R\le\min(T,R_*)$. Thus §3.1 and (21) apply literally, with public context including outside records. Use the same random regrouping and key-fiber bound on these active positions. For positional archived keys w=0; for own-record (even payload-sensitive) archive keys w$\le2d_kp$ since affected rows outside the selected raw position have their own raw records fixed. For general affected-row content keys w$\le2R d_kp$; choose b satisfying (22) and retain its explicit factor. The entropy ratio can grow so no unconditional general-key claim. No condition on labels after observing a nonpublic graph is used.

All nonvacuity contradictions are uniform in the public data, while the accuracy and list-hit bounds are averaged; we do not claim every seed/class attains the original error. If all classes violate (27) every class satisfies the large-n conditions for (21) and (25); averaging proves the contradiction in (26). Substituting $q_0\le16(\ell+1)G^2$ and $R_*$ into (27) gives the explicit necessary tail-delay law
$$
 \boxed{C\le 2^{136} C_\beta b^2(\ell+1)^2
             F^{3\lambda(\ell+1)}m^{51}.}                       \tag{28}
$$
For J=1 first-half promise use target N=T/2 and the same incidence bound with an extra factor 2 (there are T final rows), so double R bound and conflict bound, costing at most 4 in RHS for N; conservative prefactor $2^{138}$ for N covers it. For full context use last chunk $\ell=0$; penultimate promise $\ell=1$ for J≥2; first-half use latest fully promised chunk $\ell=J/2$ when J≥2. Earlier chunks cannot see active later records, so conditioning on outside records really makes their final archive fixed. The effective-depth exponent is local lag, not just the total number of layers of the entire input.

For $C\ge2^{m/2},G\le2^{m/16},\ell+1\le8m^7$ and positional keys, log RHS in (28) is at most $136+25+2+6+65\log_2 m+3m/16=169+65\log_2m+3m/16$, less than m/2 at $m\ge4096$. For own-record keys it is at most $136+409+16384+6+65\log_2m+3m/16=16935+65\log_2m+3m/16$, less than m/2 at $m\ge65536$. Check exact log inequalities $169+65\cdot12<5\cdot4096/16$, $16935+65\cdot16<5\cdot65536/16$, monotonic thereafter. These thresholds also cover the two-bit correction for the J=1 half-target version with N≥$2^{m/2}$ at these m. For general content mark, (28) is still a valid explicit law but may be vacuous because b grows exponentially in w/M.

For positional/own-record final keys, b and $C_\beta$ are absolute constants at growing M under stated caps. If $\ell+1$,F and all other resources are polynomial m, (28) implies $c=O(\log m+\lambda(\ell+1)\log m)$. Combining with Phase 32's public positional mixed-radix vertical service cycle (used in Phase 33 §2, legal rounded bit-copy prefill and receiving, six-affine-layer page compaction, error $\le1/64$), total available read heads $H_1+H_2$ can batch page fetches; the same order $\lambda_{\min}=\Theta(\max\{1,c/[(\tau+1)\log m]\})$ remains in this public functional copy and matching key/finite-basis scope. The upper is an allowed subcase, not a dense-query necessity. If one insists on physical positive softmax rather than functional copy, the already certified rounded copy logits and quantized exponential/score-level arithmetic suffice in the positive construction. No identical matching claim for unrestricted label-adaptive/nonlocal routing, recurrent hybrid state probes, or general dense nonlinear prefill: those do not automatically supply the public local cluster decomposition.

## 6. Exact scope, remaining frontier, and checks

1. **What actually broke the menu barrier.** The synchronization (11) exploits the identical first-coordinate translation across branches, keeping target phase constant and witness branch mass high. Both lower and upper permutation tails (16) are then essential: using only posterior predictable means along an unknown chronological prefix would produce a HIGH LIST requiring the unknown input labels, so could not reduce to feedback localization. Here local-key conditional means give a list known from W and the actual y. The basis catalogue and the low-mean pivot argument make the huge menu inexpensive in *different* ways. Finally (22)–(26) disallow the proof-oracle key-pair bank from leaking the locator. Merely marking the graph or the first feedback, or granting W for free without the key-fiber entropy calculation, would not prove a wall.
2. **All three requested screens.** Query-independent first round is a strict special case; fully query-dependent first and second are equally covered by (21) and (26). Payload-sensitive first output is allowed (the target coupling for (13) flips payload; the separate locator coupling changes label ordering while payload profile is fixed). Arbitrary deterministic/Boolean steering is included, hence no need to invoke a ReLU approximation or bounded width/number of cuts. Exact finite-basis steering is also covered by finite integer-statistic branch indexing; exact analog injective escape remains outside this scope. Distinct positive orientation-dependent denominators are handled by augmentation, not clearing products of denominators.
3. **More receiving rounds.** The synchronization identity itself extends to a finite adaptive tree: for each fixed integer shift j and a fixed nuisance draw, follow the virtual path using the pair of augmented nuisance sums plus j times each target contrast at that node, using arbitrary consistent parse extensions outside the actual support. There is exactly one virtual root-to-leaf path, so the sum of probabilities of shifted branch cells (now all prefix observations defining a path) over all paths is 1. Bound (11) holds on the path group with dimension equal to total augmented statistics along the path. A candidate can include the full past feedback descriptions; only their logarithmic count enters the energy union. This produces a high-list selector after the first $\delta-1$ reads if all counterfactual bases exist and descriptions/total dimension remain finite. But the key-fiber step here excludes a locator from **one fixed-query** dense read, not from arbitrarily adaptive $\delta-1$ reads. Recursing changes the orientation experiment, local fibers and oracle reconstruction; a general recursive bound is NOT proved. In particular we do not claim closure for $\delta=3$ or $\delta=\Theta(m)$ merely by repeating the two-round result.
4. **Exact remaining arithmetic scope.** We used an integer basis on both key alternatives of each issued query as in Phase 29, not merely polynomial memory storage with exact irrational exponentials on arbitrarily many score levels. Actual rounded weights by score level can use the indicator-count convention; general termwise product/order-dependent accumulator rounding, and models allowing useful strict ultracliffs outside the finite basis, require a separate theorem. Neither arbitrary true-exponential output with unbounded exact-real distinguishability nor large unstructured score-level unions has been reduced by approximation. There is no hidden margin or Gaussian approximation.
5. **Threshold and reproducibility.** The standard-library checker certifies physical dense masking and tiny finite permutations, exact shifted-cell partition and coupling identities (including a three-round virtual tree), catalogue pivot reconstructions, both permutation size-biased precursor counts, local-key mean tower, synthetic entropy/retention constants and pivots, key-fiber posterior independence, group collision/detour and public DAG incidence, exact finite exponents. Fourier and entropy inequalities are analytical proofs above; finite certificates test identities and constants, not replace proof by finite search. Only this report and check_phase34.py are added. No paper, PDF, Study VI, or historical edits.
