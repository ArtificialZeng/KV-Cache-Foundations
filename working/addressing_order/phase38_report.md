# Addressing Order, Phase 38 — one partition, all hyperedges, and the first-hit depth law

**Regime and verdict: EXPONENTIAL ADAPTIVE-DEPTH WALL WITHOUT NESTED REGROUPING, for static positional AND own-record content/payload-dependent receiving keys.** Let $T=2^m$, $m\ge16$, $M=m^2,m^3$ independent permutation axes (also $1\le M\le m^3$ for positional keys), shared or axis-specific binary payloads, $d_k=2m$ ONE common archived key bank, score cap $A=100m$, $p=10m+32$, $\Delta=T^{-4}$, $\delta=L_{\rm dec}\ge2$, $H_r,L_s,d_v=\operatorname{poly}(m)$ with strict $d_vp/(Mm)\to\infty$, full $r_d=T$, per-input/query randomized $\varepsilon<1/10$. Every receiving round has arbitrary steering from the entire actual finite-word or exact finite-basis history and arbitrary Boolean/ReLU parsing, precisely Phase 34–37's counterfactual-union integer-basis arithmetic. Theorems A–D replace the factor $h^{\delta-1}$ by a SINGLE random partition of arity $h$, using all-subset synthetic energy and a first-hit restricted-TV ledger. For $H_r,L_s\le8m^7,d_v\le5m^5,u_w\le512m$, $D=2^{\lceil\log_2\delta\rceil}$, success on $N$ public isolated raw positions with at most $R_0$ affected archive rows per source requires (14) $N\le2^{129}h^4R_0D^7m^{51}$ when $h\mid N$; for general $N$ a factor 2 suffices in the lift. Here $h=2$ for positional keys and $h=2^S$, $S=\lceil64(\chi+2)\rceil$, $\chi=(w+1)/M$, for counterfactual key tags of at most $w$ bits per source (static $w\le2d_kp$). Static $N=T,R_0=1$: all $2\le\delta\le2^{\lfloor m/16\rfloor}$ are excluded for $m\ge2048$ positional, $4096$ content at $M=m^3$, $32768$ content at $M=m^2$; asymptotically necessary $\delta\ge T^{1/7-o(1)}$ under these polynomial caps. Thus ALL polynomial-depth and $T^{o(1)}$ decoders are excluded in these scopes, without a feedback cap. Theorem E lifts to Phase 35's public functional copy-DAG LastKV, $\lambda\ge1$, $C=2^c,J=T/C$, with explicit $C$ law (15); no $C=1$ assumption. The physical scans in §1 achieve $\delta=\lceil T/H\rceil$ with genuinely diffuse antitarget weights, and $\delta=\lceil T/(bH)\rceil$ with $b=\Theta(m)$ packed bits per coordinate, both exact finite-word recovery. No assertion that the exponent $1/7$ is optimal, no closure of the interval to the scan upper, no adaptive (O)/(N) or global-summary lift asserted, no unrestricted real-exponential, ultracliff, order-dependent accumulator-rounding, or arbitrary dense-nonlinear-prefill theorem. Conservative $m_0$ are proof thresholds, not hardware-length claims.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first: physical dense scans and the traps in unnested reasoning

### 1.1 Coordinate peeling really works, but does not invert random permutations quickly

Take a static positional bank of all $m$-bit sign words $c(s)$ and a constant coordinate 1, padded to $2m$. Put all $Mm$ label bits and $M$ payload bits in a common value row, or one shared payload bit; value coordinates are 0 or 1. Choose a query indexed by a position $j$ with sign-query entries $-a c(j)$ and constant-coordinate query $ma$, $a=\sqrt{2m}\ln2/2$. The ideal unnormalized weights are $2^{D_H(s,j)}$ where $D_H$ is Hamming distance. They sum to $3^m$, every weight is positive, max normalized weight $(2/3)^m$, and only the selected weight is odd. Thus for any binary value field, the integer numerator has parity equal to the selected row's bit. Recover that integer by multiplying the rounded observation by $3^m$ and rounding to nearest integer; then parse its parity. The whole read is dense, not a reported one-hot copy.

Legal finite-word query entries use $\widehat a$, a nearest-$\Delta$ version of $a$, and exactly $m\widehat a$ on the constant coordinate. The score is $2\widehat a D_H/\sqrt{2m}$, at most $m+1<100m$, and has $m+1$ levels, pivot basis the score indicators on the entire bank. If $b=\exp(2\widehat a/\sqrt{2m})$, then $|\ln(b/2)|\le\Delta$. Actual normalized weights differ from the ideal ones in total absolute mass by at most $e^{2m\Delta}-1\le4m\Delta$. Since values are bits, the recovered integer error is at most
$$
 3^m(4m\Delta+\Delta/2)<(4m+1)T^{-12/5}<1/2
 \quad(m\ge16).                                             \tag{1}
$$
Use $3^5<2^8$ and the exponential series for the first inequality. Raw value words, keys, query entries all fit p-bit grid units (query magnitude $<m^2$). There is no need for analog packing or a large exact output range. Arbitrary Boolean integer-parity parsing is allowed, not claimed to be a small ReLU parity circuit. The arithmetic also works with sufficiently accurate quantized unnormalized weights. Unused key coordinates may store own-record content/payload bits, with query zero on them: the same scan remains legal on genuinely varying key words, though it does not exploit them.

At $H$ parallel heads enumerate up to H consecutive row indices each round, look at the recovered label bits, and retain the wanted payload when its label is found. The global answer is available after $\lceil T/H\rceil$ dense rounds with error ZERO, width $M(m+1)$ (or padded to fit strict surplus), one bank, no prefill. One can also follow an outgoing permutation pointer, using the same dense read to read the next known position. For a random permutation the cycle through a fixed label has uniform length 1 through T: choosing its other members, ordering them, and permuting the remainder gives $(T-1)!$ choices for each length. Finding that label's predecessor through forward traversals of length k therefore succeeds with probability $\min(k,T)/T$. Sequential position scans similarly visit only k of T possible inverse positions. They do not furnish polynomial-round all-axis inversion.

We tested global unweighted label moments, parity and bit histograms, and position-coded small-T packing. For a complete permutation the label-only unweighted histogram (indeed every symmetric label-only sum) is invariant. Even the unweighted payload count cannot localize the selected payload; e.g. interchange the bits on the target and another row. Including position-dependent value fields can remove these toy coincidences, but binary position packing then needs T bits per label digit (the Phase 34 small example), not p. No efficient inversion follows just by adaptively reading the histogram or peeling known positions. This screen is not an impossibility proof for arbitrary sketches; the theorem below allows them and arbitrary query-dependent adaptive steering.

### 1.2 An improved large-depth positive control: b-record packed scan

A second legal construction reads $b=2^{\lfloor\log_2(m/4)\rfloor}$ consecutive records per head, for $m\ge96$. Let $r_b=\log_2 b$, $d_b=2(m-r_b)$, and group rows into $B_b=T/b$ blocks. There exist $B_b$ sign codes of length $d_b$ and pairwise Hamming distance $>d_b/16$ by elementary greedy packing: the Hamming ball of radius $\lfloor d_b/16\rfloor$ has size at most $(16/15)^{d_b}15^{d_b/16}<2^{d_b/2}$ (multiply each summand by $(1/15)^{j-d_b/16}\ge1$ and sum the binomial series; the final inequality is $16^{16}<2^8 15^{15}$). Greedy deletion therefore permits $2^{d_b/2}=B_b$ words. Use ONE key $(c(a),j,0,\ldots)$ for row j inside block a; $d_b+1\le2m$. Values contain each record's bit fields as above. To read a, use code query $\lfloor40\sqrt{2m}\rfloor c(a)$ and offset query minus the nearest-grid word to $\sqrt{2m}\ln2$. Scores have absolute value $\le80m+b<100m$, all query/key words fit the p-bit range. Same-offset logit gap exceeds $(39/4)(m-r_b)$ because the code-query scale divided by $\sqrt{2m}$ exceeds 39. For $m\ge96$ we have $r_b\le m/8$, so the gap exceeds $273m/32>11m\ln2$ (indeed $\ln2<3/4$ by the exponential series). Scores decrease with offset. Compare to the target block's offset-zero row to bound total non-target normalized mass by $T e^{-(273/32)m}<T^{-10}$. All weights remain positive, but unlike the antitarget construction this scan concentrates onto a block. There are only $(d_b+1)b=O(m^2)$ score levels per query, exactly compatible with finite-basis level indicators.

The ideal block-only observation on any bit field is an integer divided by $D_b=2^b-1$, with numerator the b-bit word in descending significance by offset. Slope perturbation changes the conditional block weight vector in L1 by at most $4b\Delta$ as in (1). After final grid rounding,
$$
 D_b(4b\Delta+T^{-10}+\Delta/2)<1/2
$$
since $D_b<2^{m/4}$ and $b\le m/4$; thus multiplying by $D_b$ and nearest-integer decoding recovers all its bits exactly. Each head yields all b records in that block, no infinite-real information. $H$ heads per round scan B_b blocks and retrieve every queried label's payload after $\lceil T/(bH)\rceil$ rounds, zero error on all contexts, arbitrary Boolean parser, strict value surplus, the same one $2m$-dimensional positional bank. No claim of a small constant-depth ReLU bit-unpacker. This improves the positive benchmark by $\Theta(m)$, still far from the lower exponent below. A query-independent schedule suffices.

### 1.3 Why naive unnested arguments fail

Three finite tests guide the proof.

* If the terminal list may see a fresh pairing, the detour estimate fails maximally. For four positions, let the "list" contain the other member of the pair of a revealed position i. Its size is 1; probability of including the alternate member is 1, not $1/3$. One must construct the list BEFORE exposing the partition, not merely use a fresh random seed in its construction.
* A key tag at position i may contain its raw label (one-axis toy) or the parity of that label together with the payload bit. Swapping labels without preserving tags can change keys and every subsequent score basis. Even when tags have small average bits per slot, independently sampling a tag fiber can put a query label at the same old position in both endpoints. This is not a contradiction to having a very large *global* fiber. In the extreme tag containing the whole label, collision is certain, and charging separately at each read gives an arbitrarily large formal error despite the SAME event. Forcing the conditional labels to be uniform would be wrong.
* First-hit tests must ignore **both** endpoint indices if either is on a previous list. Otherwise a later comparison may produce repeated evidence for an already hit target. For an actual and alternate index with first list-hit times a,b, the signed comparison gated by absence of both at all earlier times has at most one nonzero evaluation, at $\min(a,b)$ if the times differ and are finite. This elementary identity suggests charging a collision at most once. A list which consults the other endpoint's private index in its own construction is not an admissible locator. Side information is only used for the signed test after all actual queries.

These are exact failures on finite permutations, checked below. None imposes a new physical steering restriction: the list and comparison are proof devices; actual read queries never get the tag bank, the partition, or the alternate endpoint. In particular arbitrary nonlinear feedback remains permitted.

## 2. Theorem A — a common orientation experiment and a public path catalogue

### 2.1 Isolated raw positions, persistent tags, one fresh partition

Work first with $N$ public isolated raw positions (static $N=T$). Public data includes seed, selected positions and outside raw records; each residual axis is uniform on its fixed set of N labels. Let $Y_i=(A_i,x_i)$, the local label tuple and independent fair shared payload bit. The archive on a disjoint public cluster of at most $R_0$ rows is an arbitrary fixed function of $Y_i$ and public data; all other archive rows fixed. The static model has $R_0=1$. The lower bound for shared bits also applies to axis-specific payload tasks by restricting to the shared-bit subset. Receiving keys are either entirely positional or given by the local counterfactual pair bank $W_i=(K_i^0,K_i^1)$ (all cluster rows; fixed background keys need not be marked). $H(W_i)$ costs at most w bits in the sense of a padded w-bit description. In the latter case define $Z_i=(W_i,x_i)$ (base bit, not a new orientation), $\chi=(w+1)/M$. For position keys let Z and W be empty and $\chi=0$.

Choose a single uniform partition $\mathcal P$ of these N positions into blocks of h, independently of the raw bank Y. Assume $h\mid N$, h a power of two. For positional keys take h=2: canonical endpoint bank $Y^0$ is drawn from the unmarked prior, endpoint $Y^1$ within each pair swaps the two whole raw records (then recompute position-dependent row maps). For content keys draw $Y^0$ from the same prior. In each block S hold fixed the unordered label set per axis and the tags $(Z_i)_{i\in S}$. Draw $Y^1$ independently from its exact conditional local law in this fiber. A finite nonempty fiber always exists. A block orientation $z_S$ chooses endpoint 0 or 1, independently and fairly over blocks.

Given the block label sets, the prior of ordered labels and payload bits factors across blocks; conditional local tags preserve that product structure. Both endpoint banks share the same conditional law (a deterministic exchange is measure preserving in the positional case). Thus, for EVERY fixed partition, the selected actual Y has exactly its original distribution. The actual tags Z are the same in both endpoints in the content case; all actual receiving keys are consequently fixed on the entire orientation cube. The actual joint law of (Y,Z) is the original one, independent of $\mathcal P$. We can sample this experiment ONCE and use the same endpoints and independent z for all r. We do not condition on a realized feedback history in claiming independence of z. The alternative index $i'$ of q is in the same block as its actual index i; when equal, we call it a collision. All endpoints use the same residual unordered sets, so any mixture is a legal original input. Tags and endpoint data are never given to actual query generators.

For a FIXED candidate subset S of size h, the marginal generative law of canonical ordered labels on S, local bits and alternate samples is the same for every partition containing S. Conditional on canonical ordered labels, alternate samples across actual blocks use independent local tapes. These facts are needed both for unconditional permutation forcing and for the catalogue over *all* subsets, not just the realized partition. Define the singleton experiment separately: on fixed labels each independent payload bit chooses one of the two local endpoint archives, tag W alone fixing the counterfactual key union. Its selected actual (Y,W) law is also the original one. It will generate the final list after $\delta-1$ reads; that list does not see the random partition.

### 2.2 Exact finite-basis statistics

For each issued query/head, as in Phase 34/35, unnormalized positive weights on the counterfactual union have a representation $a(k)=\sum_{\ell=1}^{L}\vartheta_\ell c_\ell(k)$, with $L=L_s$, integer $|c_\ell(k)|\le2^u$, $u=u_w$. Reals $\vartheta$ may depend on the bank and query. A public description catalogue takes independent columns of the integer coefficient matrix, then an invertible minor in their rows. The selected columns still have the original entry cap. Solving the minor on its actual pivot keys determines the real basis. Lexicographically first bounded coefficient representation of each particular key then determines a local function $c(k)$ (0 off the represented support). A padded description of rank, pivot keys, and integer minor costs
$$\gamma=\lceil\log_2(L+1)\rceil+Ld_kp+L^2(u+2).$$
For normalized-weight rounding by exact score level use the level-indicator description. Scores off an invalid branch are clipped to the score cap; a description/basis with no valid extension can use a dummy parse. Actual issued queries and their union satisfy the initial hypothesis, not a new assumption that the basis persists under arbitrary key changes. The singleton experiment uses the actual counterfactual union determined by W. In the partition experiment actual keys are fixed by Z (or public positional keys), so the basis for every reached query is determined from those keys; choose the same canonical basis at a given virtual prefix for every partition.

With $v_{tr}=V_{tr}/\Delta$ integral, the augmented integer statistics are
$$
 \sum_t c_\ell(K_t),\qquad \sum_t c_\ell(K_t)v_{tr}.            \tag{2}
$$
They determine all ratios and hence the exact or deterministically rounded observation, also for distinct payload-dependent denominators. For every virtual path the tuple of these statistics is affine in the independent orientations. Let $H=\max_r H_r$ (padding by zeros), $R=\min(T,hR_0)$, and take the uniform bounds
$$
 d=\delta H L(d_v+1),\quad l=p+u+\lceil\log_2(2R)\rceil+m+6,
 \quad P=2^{l+1},\quad B=d(l+1),\quad B_*=B+\delta H\gamma.    \tag{3}
$$
Use zero padding for shorter paths. The augmentation and offsets fit a cube injecting into $(\mathbb Z/P)^d$, increments bounded by $2R2^{p+u}$ per coordinate. The descriptor of an exact feedback word is the lex first integer augmentation under the canonical basis that parses to that same exact word, not an inaccessible true augmentation. Rounded feedback simply has the finite-word descriptor. At fixed tags, the set of all possible prefixes through r-1 (including virtual paths using a fixed parse extension) has at most $2^B$ descriptors. The public candidate catalogue for each q includes those descriptors and all pivot descriptions, at most $2^{B_*}$; candidate queries computed from reconstructed ACTUAL feedback values, without private tag or endpoint input. For each fixed public candidate the coefficient at a row is local in its key. This permits a union bound at cost $B_*$ IN THE LOGARITHM. No unrolled receiving dimension $2^{B_*}$ appears. Exact observations of unbounded-information analog sums outside this representation are excluded exactly as in Phase 35.

## 3. Theorem B — restricted virtual-path TV and two simultaneous energy transfers

### 3.1 Passband with an arbitrary terminal mask

Fix a cube, q, target block i and r actual reads. Write the r-path augmentation as $C_y+\sum_g z_g D_{qyg}$, with path cells $C(y)$ determined by the prefix r-1 observations. Let $\mu_y$ be its additive law with $z_i=0$, $v_y=D_{qyi}$. Let $\tau_v$ denote translation by v. For any terminal signed test $\psi\in[-1,1]$ of the transcript (also depending on FIXED endpoint data and tags), its orientation advantage is
$$
 {1\over2}\sum_y\sum_a 1_{C(y)}(a)\psi(y,a)
       (\mu_y(a)-\tau_{v_y}\mu_y(a)).                           \tag{4}
$$
This includes tests that abstain on arbitrary subsets of paths or final words. At each compatible shared prefix the chosen basis/descriptor and parsing is identical. For any integer j, executing a virtual tree with the j-times target increment added at each visited node gives exactly one path for each nuisance orientation vector. Thus $\sum_y\Pr_{\mu_y}(a+jv_y\in C(y))=1$. The identity holds for arbitrary virtual shifts and not just actual bits.

For completeness the Phase 35 synchronization estimate has the following stronger-use formulation. Set $D=2^{\lceil\log_2\delta\rceil}$, $t_*=2^{-13}/D$, $\tau=2^{-14}/D$. The even periodic trapezoid $\phi_\tau$ is 1 within distance $\tau$ of an integer, 0 outside distance $3\tau$, linear between. For its Fourier coefficients $k_j$, integration by parts on its finitely many linear pieces gives absolute summability; the continuous function equals its series by the nonnegative finite geometric-sum Fejer approximate identity. The function $g(x)=(1-e^{2\pi i x})\phi_\tau(x)$ has $\|g\|_1\le96\tau^2$, $\|g''\|_{TV}<112$: use support width $6\tau$, integral $4\tau$, derivative integral 2 and second-derivative variation $2/\tau$ in the product rule. Therefore $|k_j-k_{j-1}|\le\min(96\tau^2,4/j^2)$ for nonzero j, the first bound at zero. Sum up to $1/\tau$ and bound the tail by an integral to get $\sum_j|k_j-k_{j-1}|<256\tau=1/(64D)$. Define the signed kernel $K_y=\sum_j k_j\delta_{jv_y}$, whose multiplier is $\phi_\tau(\langle\xi,v_y\rangle)$.

A path is certified if some character $\xi\in(\mathbb Z/P)^d/P$ has target torus distance $>\tau$ and Fourier magnitude $|\widehat\mu_y(\xi)|>1/(128D\,2^B P^{d/2})$. On noncertified paths, Parseval (finite geometric-sum orthogonality) and Cauchy-Schwarz give $\|\mu_y-\mu_y*K_y\|_1\le1/(128D2^B)$, likewise translated. Summing over paths costs $1/(64D)$ in L1. Restrict smoothed shift differences to path cells, and use the virtual-path identity for each j; their summed L1 is bounded by $\sum_j|k_j-k_{j-1}|<1/(64D)$. Consequently the TOTAL noncertified contribution to (4), in absolute value even with the arbitrary mask, is $\le1/(64D)$. On certified paths its absolute contribution is at most the actual fair-orientation probability of a certified path with $\psi\ne0$. Thus
$$
 |\operatorname{adv}(\psi)|\le{1\over64D}
     +\Pr[\text{actual path certified and }\psi\ne0].           \tag{5}
$$
The statement for a masked test follows by domination by the restricted L1 measure, not by conditioning orientations on the mask. Independence is used in $|\widehat\mu_y|^2=\prod_{g\ne i}(1-f_g)$ with
$$
 f_g=\sin^2(\pi\langle\xi,D_{qyg}\rangle),\qquad
 f_i\ge t_*^2,\qquad
 \sum_{g\ne i}f_g\le L_*=d(l+1)+2B+14+2\log_2D.               \tag{6}
$$
The last inequalities use $\sin(\pi v)\ge2v$ for $0\le v\le1/2$, $1-a\le e^{-a}$, $\ln2<1$. They do not require a constant-TV fixed path.

### 3.2 First transfer: actual blocks to local conditional means

For fixed q, candidate y, and character, the quantity $f_S\in[0,1]$ on each block S is a local function of its canonical labels and local auxiliary tape. Define $m_S(Z_S)=\mathbb E[f_S\mid Z_S]$ under its ONE-block marginal (with W instead of Z for singletons); no assertion that actual labels conditioned on all the tags are uniform. For fixed partition the following size-biased bound is valid for any such local functions $a_S\in[0,1]$. Write $X=\sum_{S\in\mathcal P}a_S$, $\nu=\mathbb E X$, $c_h=Mh+1$. To size bias, select S proportional to $\mathbb E a_S$, force its ordered label lists sampled from its tilted law by successive swaps in each residual permutation, apply the same independent tapes at other changed blocks, and use the chosen tilted tape in S. For each forced entry the residual swap has exactly one precursor per available old entry, giving uniform conditional residual permutations. The number of changed blocks is at most $Mh+1$. Thus $X^s$ has the size-biased law and $|X^s-X|\le c_h$. For the negative mgf $a(t)$, $-a'(t)=\nu\mathbb E e^{-tX^s}\ge\nu e^{-tc_h}a(t)$. Integrate to $t=1/c_h$ and apply Markov; using $e>8/3$ gives $\Pr[X\le\nu/2]\le e^{-\nu/(8c_h)}$. Likewise positive mgf derivative $b'(t)\le\nu e^{tc_h}b(t)$ gives $\Pr[X>4K]\le e^{-2K/c_h}$ when $\nu\le K$ (use $e<3$). Zero mean is trivial.

Take
$$
 D_*=d(l+1)+B_*+\lceil\log_2(MT)\rceil+\log_2D+16,
 \qquad K=16c_h(L_*+D_*+1).                                    \tag{7}
$$
For every fixed partition, unconditional in all labels and tapes, with probability failure at most $1/(128D)$ simultaneously for all q, candidate descriptions and characters,
$$
 \sum_{S\in\mathcal P} f_S\le L_*+1\quad\Longrightarrow\quad
 \sum_{S\in\mathcal P} m_S(Z_S)\le4K.
$$
Indeed if the expectation exceeds K the first tail applies; otherwise the mean functions are local with that expectation and the second tail applies. The catalogue count is at most $2^{D_*-\log_2D-16}$; the exponents absorb it with slack. This is the first transfer and equals the fixed-partition reasoning of Phase 35, applied only once per tested depth. We next remove dependence on the partition itself.

### 3.3 Second transfer: random partition to the complete h-uniform hypergraph

For the actual tag bank (fixed for this paragraph) let
$$
 Q_h=\binom{N-1}{h-1},\qquad
 \bar m(q,y,\xi;Z)=Q_h^{-1}\sum_{|S|=h} m_S(Z_S).
$$
The expected sum of these deterministic weights over a fresh uniform partition is $\bar m$, since each block occurs with probability $1/Q_h$. Here partition and actual Z are independent by Theorem A. A separate size-biased concentration holds for **arbitrary** deterministic weights $a(S)\in[0,1]$ on all h-subsets. Generate a random ordered partition from a uniform permutation of N positions. Select S proportional to a(S), force its elements into the first h positions in a uniformly random order using the same sequential-swap operation, and take the resulting unordered partition. The first block is uniform conditional on being S in a uniformly ordered partition. For a sum over its blocks this is exactly the size-biased law: the expected contribution of the first block is the total expectation divided by $N/h$, and symmetry of the ordering gives the size-bias identity. Only the first block and at most h donor blocks are changed. Therefore the preceding negative mgf estimate holds with $h+1\le c_h$. If $\bar m>8K$, the probability of partition sum $\le4K$ is at most $e^{-K/(h+1)}$. Union over the SAME public catalogue, conditional on this fixed tag bank, costs $<1/(128D)$. Averaging over tags and combining the two transfers,
$$
 \boxed{\sum_{S\in\mathcal P} f_S\le L_*+1
   \quad\Longrightarrow\quad \bar m(q,y,\xi;Z)\le8K}           \tag{8}
$$
simultaneously over the catalogue except probability $<1/(64D)$. We have NOT conditioned label allocations on a label-dependent graph or on a feedback transcript; the second forcing is on an independent random partition, not on actual labels in their tag fibers. For singletons the partition is deterministic and the same implication holds, with the first transfer alone ($4K$ suffices). This complete-hypergraph normalization is essential: a raw sum over all subsets without $Q_h^{-1}$ would have the wrong scale.

## 4. Theorem C — partition-independent vertex lists and a small low-witness probability

Fix a candidate q,y, actual tag bank and all its local marginal laws. Call S high if SOME character $\xi$ satisfies $m_S(Z_S)\ge\theta$ and $\bar m(q,y,\xi;Z)\le8K$. No actual partition is used in this definition. Although there are $\binom Nh$ possible S, the definition is finite and is an analytic terminal parser, not a complexity-bounded physical read. Set
$$
 s_0=2hR_0d_v+1,\quad
 \theta={2^{-42}\over D^3s_0 l},\quad
 N_s=\left\lfloor {1\over8\theta}\right\rfloor,\quad
 \alpha={1\over256D}.                                         \tag{9}
$$

### 4.1 All-subset synthetic information

Draw one independent artificial vector for EACH h-subset S from its one-block law given $Z_S$, and retain it independently with probability $\rho=1/[8(8K+1)Q_h]$. These are artificial independent draws even when S overlap completely: no claim of independence for real overlapping blocks. For each high S, choose its witnessing character before draws. Condition on retaining S. Expected total nuisance energy at its character is $\le\rho Q_h 8K\le1/8$; hence probability of nuisance energy $\le1/2$ is at least $3/4$, independently of S's own vector. Consider the sum modulo P of the retained vectors with independent fair Bernoulli multipliers. At the chosen character the target shift-TV is at least $\sqrt{f_S/2}$ on that event, by the product of cosines and $\prod(1-f_j)\ge1-\sum f_j$. Binary entropy curvature $1-h_2((1-s)/2)\ge s^2/(2\ln 2)$ (differentiate twice) gives information about its Bernoulli bit at least $f_S/4$. Indeed TV is the expectation of the absolute posterior bit bias, so Cauchy-Schwarz yields the stated curvature bound on mutual information. Conditional on all artificial vectors and retain flags, independence of bits and conditional entropy subadditivity bound the sum of their individual informations by the entropy of their common sum. The MODULAR sum always has at most $P^d$ values, even with exponentially many artificial subsets: no precision growth or assumption about the entropy of an unmodded exponential sum. Taking expectations yields
$$
 |\mathcal H(q,y,Z)|\le {64(8K+1)Q_h d(l+1)\over\theta}.        \tag{10}
$$
The constant uses $\rho\cdot(3/4)\cdot\theta/4$ information per high S. Now declare an original position high if it belongs to at least $\alpha Q_h$ high subsets, and let $\mathcal L_{r-1}$ be these vertices for the candidate consisting of the actual prefix through read r-1 and its next queries (canonical basis from actual Z). By summing degrees,
$$
 |\mathcal L_{r-1}|\le K_*={64h(8K+1)d(l+1)\over\alpha\theta}. \tag{11}
$$
The list depends on q, the actual prefix, Z and public laws, not the drawn partition, not endpoint data, and not target location. It does not steer any read. A different list is computed for each r, always using the same h and local laws. For singleton initial payload orientations use W, h=1 and declare a high singleton itself the listed vertex; its bound is no larger than (11) with the displayed common caps (or simply pad the caps). That list after $\delta-1$ reads is denoted $\mathcal L_{\delta-1}$.

### 4.2 Low witness, uniformly over the catalogue

Condition on ONE local tag $Z_S$ (or W for the singleton experiment). Stack increment arrays for ALL q and ALL public candidate paths. The keys of both endpoints are fixed; every array is linear in at most $2hR_0d_v$ integer endpoint value coordinates with fixed denominator contrasts, so lies in a real carrier of dimension $\le s_0$. Denominators themselves are included in the augmented coordinates; the +1 covers a fixed contrast. Choose an injective coordinate projection of at most $s_0$ integer coordinates by independent rows of a carrier basis. Every query-character evaluation on a contrast is a real linear functional of those pivots. (No rational basis assumption.) Draw $N_s$ independent copies of this local distribution including a uniform one of its Mh label slots; if a copy has any witness $f_S\ge t_*^2$ with $m_S(Z_S)<\theta$, select one using that copy alone. On other copies its nuisance mean sum $\le1/8$, so the same information argument applies to the ordinary integer sum of pivot vectors (not reduced modulo P, since pivot linear functionals need not be integer). If $N_s\le N/h$, then each pivot's support in the sum is at most $2^l$, by the increment bounds in (3), $N_s\le T$, and the slack in l. Hence expected bit information $\le s_0l$ total. Since $N_s\ge1/(16\theta)$ for $\theta<1/16$, the probability of a low witness conditional on the tag is at most
$$
 128\theta s_0l/t_*^2\le1/(512D).
$$
This is a probability under the true local slot marginal, even after the tag, not uniform labels in a tag fiber. The low-witness event includes ANY catalogue query/character available for that slot. It follows for uniform q and its actual block in our experiment by first sampling the partition, then canonical labels and slot. The actual chosen endpoint has the same unordered label sets, so this event and averaging are compatible with the actual q. No union over individual low-witness target slots is used.

### 4.3 A certified path misses the preceding list only rarely

A certified actual r-path has a witness (6). If the energy transfers (8) and low-witness bound hold, its target block S is high. Conditional on the actual Y bank and q, all actual prefix words, Z and canonical basis for the fixed actual keys are determined, and the random partition is still uniform; this uses the **whole-bank marginal** from §2.1. Its block containing i is a uniformly random h-subset containing i. If $i\notin\mathcal L_{r-1}$, probability that this block is high is $<\alpha$. Integrating, for $1\le r\le\delta-1$,
$$
 \Pr[\text{actual r-path certified and }i\notin\mathcal L_{r-1}]
 \le {1\over64D}+{1\over512D}+{1\over256D}.                  \tag{12}
$$
This is UNCONDITIONAL: one must not claim that the block is uniform *given certification*. The possible dependence of certification on the partition is immaterial because we bound its intersection with the high-block event by the latter. For the singleton experiment with r=δ, the orientation predictor is the actual binary payload predictor with mean advantage $1-2e$, where e is error averaged over the selected raw positions, axes, payloads and seed. By (5) with no mask, the certified actual path mass is at least $1-2e-1/(64D)$. The same first transfer and low-witness bound in the singleton experiment (with the common caps) ensure its actual target is in $\mathcal L_{\delta-1}$ except probability $<1/(64D)+1/(512D)$. Thus
$$
 \Pr[i\in\mathcal L_{\delta-1}]\ge 1-2e-1/(16D).
$$
The law of (actual Y,W) is exactly the same in the partition experiment, so this lower bound on terminal list hit holds there too. Nothing recursive has happened to the physical prefix or its feedback; all lists live at the original N positions.

## 5. Theorem D — first-hit TV ledger, single collision charge, and depth law

### 5.1 Signed first-hit ledger

Let $\mathcal C_r=\bigcup_{t=0}^r\mathcal L_t$, $0\le r\le\delta-1$. Each union is known after the first r actual reads (and terminal Z; W is contained in Z for the final list). For a FIXED partition cube and query q, let $i^0,i^1$ be its two endpoint positions in its target block. At each r=1,...,δ−1 define the terminal test on the r-read transcript as follows. Abstain if $i^0=i^1$, or if EITHER endpoint lies in $\mathcal C_{r-1}$. Otherwise if exactly one endpoint is in $\mathcal L_r$, predict that endpoint's orientation; otherwise abstain. Use signed values +1 for 0, −1 for 1, 0 for abstention. The test may see the fixed endpoint indices *after* r actual reads. Its queries remain precisely the original queries; the list definition uses neither endpoint index. Crucially, whenever the test does not abstain, the actual index i is absent from $\mathcal L_{r-1}$. Therefore (5) and (12) bound its averaged signed advantage by
$$
 {1\over64D}+{1\over64D}+{1\over512D}+{1\over256D}
 <{1\over16D}.
$$
The mask is a function of transcript and fixed endpoints; it is NOT additional conditioning on the nuisance coins.

Compute these tests on the SAME actual bank, alternate endpoints, partition and orientation. For first-hit times a,b of actual and alternate index in the common sequence of lists (infinity for no hit), the sum of signed correctness indicators has at most one nonzero term: +1 if $1\le a<b$ with a finite; −1 if $1\le b<a$ with b finite; otherwise 0. In particular, pointwise the sum is at least
$$
 1_{i\in\mathcal C_{\delta-1},\ i\notin\mathcal L_0}
 -1_{i=i'}-2\,1_{i'\ne i,\ i'\in\mathcal C_{\delta-1}}.
$$
Taking expectations and summing the restricted-TV bounds, using δ−1≤D, gives the **unnested first-hit inequality**
$$
 \boxed{\Pr[i\in\mathcal L_{\delta-1}]
 \le\Pr[i\in\mathcal L_0]+P_{\rm coll}
      +2{(h-1)\delta K_*\over N-1}+1/16.}                      \tag{13}
$$
For the detour term, condition on actual Y and q, NOT the partition: the union $\mathcal C_{\delta-1}$ is now fixed of size $\le\delta K_*$, and each other index is in i's block with probability $(h-1)/(N-1)$. Regardless of the conditional law of alternate endpoint labels, a distinct alternate index in that union implies this co-membership. This is why a list of vertices selected using the complete hypergraph, rather than the realized pair/block, is indispensable.

There is no factor δ on $P_{\rm coll}$. We charged a single event in one experiment, not a sum of error bounds over δ separately regenerated banks. Nor was a previous-round list hit conditioned on when generating the next experiment. Arbitrary terminal key oracles never contaminate actual queries. The inequalities use the original marginal uniformly for ALL lists, and do not need a nested entropy deficit telescope.

### 5.2 Baseline and one collision budget

Positional: $P_{\rm coll}=0$ by pair exchange, and $\mathcal L_0$ depends only on public data and q, so its hit probability $\le K_*/N$.

Content: under all block unordered label sets and persistent Z, the two endpoint indices within the query block are iid from their conditional marginal distribution on h positions. Average entropy deficit from the uniform h-point law is at most $\chi+\log_2 e_{\rm Euler}$. Indeed the entropy of the full ordered residual labels given all sets before Z is $M(N/h)\log_2(h!)$. Subtract at most $N(w+1)$ bits for Z, and bound the sum of individual inverse-position conditional entropies below by this remaining joint entropy. The integration lower bound $\log_2 h!\ge h\log_2 h-h\log_2e_{\rm Euler}$ proves the assertion. For a distribution P on h slots, let a be its max atom, S=log2 h. If $a\le h^{-1/2}$ collision $\sum p_j^2\le a$ is small. Otherwise log-sum at the maximum atom gives deficit $\ge a S-h_2(a)\ge a(S/2-\log_2e_{\rm Euler})\ge aS/4$ for $S\ge8$ (use $-(1-a)\ln(1-a)\le a$). Thus average collision $\le h^{-1/2}+4(\chi+\log_2e_{\rm Euler})/S$. Choose $S=\lceil64(\chi+2)\rceil$, h=2^S, before labels. Then $P_{\rm coll}<1/8$, regardless of δ. This is not a claim of uniformity after marking.

For $\mathcal L_0$ the oracle Z is allowed but there is no feedback. Full inverse permutation entropy before Z is $M\log_2 N!$. The same subadditivity gives average deficit of inverse positions conditional Z at most $\chi+\log_2e_{\rm Euler}$. If a list has at most K_* entries, for its hit probability b, conditional entropy is bounded above by $1+b\log_2 K_*+(1-b)\log_2N$ after averaging (first encode success, then index within or outside the list). Thus
$$
 \Pr[i\in\mathcal L_0]\le {\chi+\log_2e_{\rm Euler}+1\over
                                 \log_2(N/K_*)}
$$
when K_*<N. If $N\ge256hDK_*$, this is $<1/16$ by our h choice, and also the detour term in (13) is $\le1/64$ (use N−1≥N/2). The positional baseline is smaller. Under this size condition and $N_s\le N/h$, the upper bound on the terminal list hit in (13) is $<1/16+1/8+1/64+1/16=17/64$. But the singleton-derived list hits with probability $\ge1-2e-1/(16D)>0.68$ for $e\le7/50$, δ≥2. Contradiction. This gives an explicit general-parameter wall: at least one of $N<256hDK_*$ and $N_s>N/h$ must hold (if the h-block partition exists). All auxiliary constants are defined in (3),(6),(7),(9),(11); when h>N the size bound is already trivial. This proof is entirely finite-basis, with no margin, approximate rank, or conditional permutation-uniformity assumption.

### 5.3 Non-asymptotic bit arithmetic and conservative thresholds

For $m\ge16$, $H,L\le8m^7$, $d_v\le5m^5$, $u\le512m$, and $2\le\delta\le T$, use $D\le T$, $p\le12m$, $l+1\le2^{10}m$, $d\le2^9 Dm^{19}$, $\gamma\le2^{16}m^{15}$, $B_*\le2^{20}Dm^{22}$, $L_*\le2^{21}Dm^{20}$, $D_*\le2^{22}Dm^{22}$. All ceilings fit these slack budgets, including $\log_2(MT)\le m+3\log_2m$. Since $c_h\le2hm^3$, $K\le2^{28}hDm^{25}$, and $s_0\le2^4 hR_0m^5$, we have
$$
 \theta^{-1}\le2^{56}D^3 hR_0m^6,
 \quad N_s\le2^{53}D^3 hR_0m^6,
 \quad K_*\le2^{121}h^3 R_0D^6m^{51}.
$$
For the last exponent use $8K+1\le2^{32}hDm^{25}$, $d(l+1)\le2^{19}Dm^{20}$, $\alpha^{-1}=2^8D$, and 64. The exponents are 6+32+19+56+8=121 and $1+1+1=3$ powers of h (outer h, K, reciprocal theta). The large-size alternative in §5.2 dominates $hN_s$ and h itself. Thus for $h\mid N$ any successful model with averaged error $e\le7/50$ satisfies the announced necessary law
$$
 \boxed{N\le 2^{129}h^4R_0D^7m^{51}.}                         \tag{14}
$$
If δ>T the inequality holds trivially. The singleton list uses the same bounds, no need to choose its own D or looser caps. Resource ceilings are representative of the earlier phases; for other fixed polynomial exponents use the exact general-parameter law above, which retains polynomial dependence on D and h, and hence exponential-in-m depth exclusion when $\chi=O(1)$.

Static $N=T$, $R_0=1$, no trimming. For M quadratic/cubic, $w\le2d_kp$, $\chi\le49$ at $m\ge16$ and $\chi\le1$ at $m\ge64$ for cubic. Positional S=1; for cubic take uniform S=192 and for quadratic S=3264. Using a larger S than the required bound is harmless. Strict exclusion if
$$
 129+4S+7\lceil\log_2\delta\rceil+51\lceil\log_2m\rceil<m.
$$
For $\delta\le2^{\lfloor m/16\rfloor}$, sufficient at $m_0=2048,4096,32768$ respectively: even increasing $\log_2m_0$ by 1, the left-side constant apart from $7m/16$ is $745,1560,14001$, below $9m_0/16=1152,2304,18432$. On each interval $[2^k,2^{k+1})$ bound the ceiling by $k+1$; the constant increases only by 51 per octave while the right doubles. This certifies every larger m, not just tested samples. More sharply (14) and D<2δ give $\delta\ge (T/(2^{136}h^4m^{51}))^{1/7}$, hence exclusion of any fixed $\delta=T^a$ with $a<1/7$ at sufficiently large m under bounded χ, and of all polynomial m or subexponential-in-m δ. The theorem does not identify the sharp exponent: §1's packed-scan upper is $O(T/(mH)+1)$. In particular no escape at $\delta=\Theta(m)$, $m^k$ or $T^{o(1)}$ within the stated primary scopes.

## 6. Theorem E — public-copy multi-layer LastKV lift

Use exactly Phase 35's public functional copy-DAG: $\lambda\ge1$ effective vertical rounds per chunk, C length, $J=T/C$, F fan-in including own state and any fixed seam dependencies, only final rows committed. For a target chunk with ℓ subsequent commits, every affected final row has at most $G=F^{\lambda(\ell+1)}$ backward raw ancestors in the target chunk. Total incidence from C target positions to final rows is $\le(\ell+1)CG$. Discard positions of influence greater than $R_0=8(\ell+1)G$ (at most C/8). Conflict degree $\le R_0(G-1)$, greedy color with $q_0=8(\ell+1)G^2+1\le16(\ell+1)G^2$, discard classes of size $<C/(8q_0)$ (another C/8). Remaining positions ≥3C/4. Size-weighted seed/class selection BEFORE labels, with target uniform within selected class, raises mean error to at most $(4/3)\varepsilon$, not a claim uniform conditional accuracy on every class. Freeze outside records; disjoint fixed influence clusters depend only on their own remaining raw tuple and public data. This is exactly the model of §2.1 (no restriction on nonlinear local writer).

If class size N is not divisible by h, pretrim by independent public uniform selection to $N'=h\lfloor N/h\rfloor$. For $N<128h$ the eventual bound is trivial; otherwise loss ≤1/128 and error after trimming $\le(4/3)(128/127)\varepsilon<7/50$. Freeze the extra outside labels (residual permutations uniform). This single trim costs at most factor 2 in N, not an exponential depth factor. Use uniform public caps for h: positional 2, own-record final keys $w\le2d_kp$ (other affected rows' own data fixed), arbitrary affected-row key maps $w\le2\min(T,R_0)d_kp$ with resulting χ, not silently constant. Combining (14) with $N\ge C/(8q_0)$ yields, conservatively,
$$
 \boxed{ C\le2^{141}(\ell+1)^2G^3h^4D^7m^{51}.}              \tag{15}
$$
For J=1 first half, target length $T/2$ and incidence factor at most 2 because suffix rows can also be affected; multiply RHS by 4 for this target length (use $2^{143}$). For full context take ℓ=0 last chunk, penultimate promise ℓ=1 for J≥2, first-half promise J≥2 use the latest fully promised chunk with ℓ=J/2. It is a necessary law on the target lag, not an average result over omitted queries.

For example target length at least $2^{m/2}$, $G\le2^{m/32}$, $\ell+1\le8m^7$, $\delta\le2^{\lfloor m/64\rfloor}$, the stronger log bound $149+4S+65\lceil\log_2m\rceil<19m/64$ excludes even the doubled incidence case. This holds at and above $m_0=4096,8192,65536$ in the positional, cubic own-record, quadratic own-record scopes respectively: with ceilings increased by 1 at those powers of two, constants $998,1827,14310$ are strictly below $1216,2432,19456$; same octave argument. The exact inequality (15) is more general. For bounded key charge, polylog F and ℓ+1 it replaces the former additive term $\delta(1+\chi+\log\delta)$ in the logarithmic chunk bound by $O(\log\delta+\chi)$:
$$
 c\le O(\log m+\lambda(\ell+1)\log m+\log\delta+\chi).
$$
In particular every polynomial-depth decoder preserves Phase 32's matched order $\lambda_{\min}=\Theta(\max\{1,c/[(\tau+1)\log m]\})$ in the matched public functional routing scopes, where τ is promise lag; use its existing mixed-radix upper, not an unproved new construction. For growing key charge retain the actual h factor; no universal closure of large affected-row marks. We have NOT extended this proof to (O) state-dependent adaptive routing or (N) nonlocal keys: the Phase 37 signed-packet good-bank equality, bounded average carriers, and its local support/tag reconstruction must be made compatible with the complete-hypergraph local tape construction and first-hit masks. The present lift needs fixed disjoint clusters and uses no such unproved compatibility.

## 7. Scope and verification ledger

The main mathematical changes are (8), a second forcing on an independent random partition, (10)–(11), independent synthetic sums over ALL subsets reduced modulo P and their normalized incidence, and (13), a restricted-TV FIRST-hit sum on one common joint law. (13) is not the formal iteration of a one-step hit-probability inequality; doing that would pay collision probabilities δ times. The actual per-round state remains the original feedback, the terminal oracle remains terminal-only, and all candidate energy bounds are pre-branch. No h^{δ−1}, no menu-dimensional unrolling, no recurrent enlargement of carriers, no reduction of the physical finite-word model. The cost h is exponential only in the *fixed per-slot tag charge*, not in δ. The new law gives a genuine exponential lower depth for static positional and own-record content/payload-dependent keys (including all poly(m) depths), and a public LastKV triple-parameter lower bound, not an exact optimal exponent or unrestricted LastKV theorem. Distinct denominators are handled by (2), not by multiplying them into a high-degree PTF. Initial counterfactual-union finite basis, arbitrary nonlinear integer parsing, exact accumulation then rounding (or the previously justified score-level variant) are essential to the stated scope; true exponentials without finite basis, useful ultracliffs, termwise/order-dependent accumulator rounding, label-adaptive prefill beyond the public lift, and general dense nonuniform prefill remain unresolved here. All proof thresholds are deliberately explicit and conservative.

The standard-library checker certifies the physical dense numerator recovery bounds, permutation-pointer and scan screens, partition-aware-list and key-tag pitfalls, whole-bank marginal and tag-fiber rectangle identities, exact partition forcing size-bias, complete-hypergraph incidence, modular-product/Fourier and virtual-path identities, restricted TV and signed first-hit ledger, entropy/collision constants, and all displayed resource/threshold inequalities with exact integer or rational checks. These finite certificates complement, never replace, the analytic arguments above. Only these two Phase 38 files are added.
