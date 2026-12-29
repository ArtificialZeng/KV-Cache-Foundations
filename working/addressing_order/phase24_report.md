# Addressing Order, Phase 24 — unbounded-wrap torus characters and sequential marked entropy

**Regime and verdict: PARTIAL + EXACT OBSTRUCTION for the fully omniscient abstract allocation problem; FULL INTEGER-LATTICE R-ARB CLOSURE for the specified physical record-local and Phase 19/20 causal interfaces; BEYOND-SQRT-T BRIDGE for unrestricted abstract marked spaces with a short residue alphabet.** Let $T=2^m,m\ge16$, $1\le M\le m^3$ including $m^2,m^3$ and fixed M, independent permutation axes, shared or axis-specific binary payloads, $d_k=2m,A=100m,p=10m+32,\Delta=T^{-4}$, $H=H_{\rm dec},H_{\rm pre},d_v=O(\operatorname{polylog}T)$, strict surplus $d_vp/(Mm)\to\infty$, randomized per-input $\varepsilon<1/10$, unrestricted $r_d=T$. Base $L_{\rm prefill}=0,L_{\rm dec}=1$; acyclic causal $C=T,J=1,L_{\rm prefill}=L_{\rm dec}=1$ with arbitrary joint finite-word raw maps and arbitrary nonlinear writers in Phase 20's colored sparse/rounded-copy + lattice-state-probe interface (including Phase 19 uniform/semiseparable lattice prefill). Archive keys are payload-independent, with the actual full orientation-independent normalization, and may depend on labels; position-only keys cover even $M=1$. **Integer-aligned** means exact grid-valued observations on the oriented cube, or a separately established integer-affine functional representation of the rounded words with marked linear carriers. R-Arb is arbitrary Boolean decoding of all p-bit words, including every carry/modulus; integer-aligned R-ReLU is a subclass. General real-to-nearest-grid is NOT assumed additive. Theorem A (§2–3) proves an unconditional sequential marked-entropy torus allocation law, avoiding both wrap and modulus restrictions without assuming conditional permutation independence. It closes the physical integer-aligned model at unrestricted rank, including joint dense label+payload lattice-state prefill, and does not require local map linearity or bounded nonlinear decoder complexity. At Phase 20 caps a conservative sufficient $m_0=2048$ for position keys or own-record keys ($M\ge m^2$), $8192$ for general content keys when $F\le4m,M=m^3$. Theorem B (§4) treats the fully omniscient abstract adversary at any polynomial-size prime power when each useful character has a short nuisance residue alphabet, with arbitrary huge wraps and outliers; for alphabet size at most 3 and at most $m^4$ outliers the sufficient thresholds are $4096,8192,32768$ respectively. Each $T_0=2^{m_0}$ is enormous, not a physical-context claim. §1 gives a legal designated-query witness for which **NO** small-wrap or small-denominator character works, and exact finite adversarial rank-one screens. The omniscient distinct-space problem with arbitrary polylog local dimension and no compressible dependence on all labels, general real-to-rounded observations, distinct payload-dependent denominators and general dense nonuniform prefill remain open. No unrestricted rounded-all-model chunk separation or new all-query escape is claimed.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first: both large modulus AND large wrap are necessary

### 1.1 An exact simultaneous-frontier witness

Use binary increments (twice the signed contrasts in grid units), $B=2^{p+1}$. Let $Q=4T^2$, $C_0=T^2$. For a SINGLE designated public label query let i be the record carrying that label and choose
$$
 d_i=Q/2,\qquad d_g=QC_0+g\quad(g\ne i,\ 1\le g\le T).
$$
For every input the integer sum $S=\sum_g x_g d_g$, $x_g\in\{0,1\}$, has remainder
$$
 S\bmod Q=(Q/2)x_i+\sum_{g\ne i}g x_g.
$$
Since the low sum is at most $T(T+1)/2<Q/2$, the two target-conditioned residue supports are disjoint. Shift-TV is exactly 1, and the character $1/Q$ has target distance $1/2$, nuisance distance-energy at most $1/(16T)$ and sine-energy at most $\pi^2/(16T)$. All residues of the nuisances are distinct, not merely nonzero. At least one pair of consecutive positions survives removal of i, so the nuisance gcd is 1. Every nonzero scalar real direction has clipped squared nuisance interference $T-1$.

This is not just one unfortunate choice of frequency. Any real representative $\xi$ of any character whose unwrapped phases all have magnitude at most W must satisfy $|\xi|\le W/(QC_0)$, and hence target distance at most $W/(2C_0)$. Constant target phase forces $W\ge2\tau T^2$. For ANY nontrivial rational character with reduced denominator $q'\le T/2$, the consecutive sequence $QC_0+1,\ldots,QC_0+T$ contains complete periods of length $q'$. The average of $\sin^2(\pi a j/q')$ over a complete period is $1/2$ by the geometric series (a coprime to $q'$). Removing i costs at most 1. Thus
$$
 \sum_{g\ne i}\sin^2(\pi\xi d_g)\ge(T-q')/2-1\ge T/4-1.       \tag{1}
$$
Distance-squared energy is at least this divided by $\pi^2$. The trivial character has target phase zero. This rules out **all** small-denominator reductions in the required energy regime, not just replacement of Q by one divisor. No exact-annihilator, bounded-wrap, or small-modulus certificate exists. A small number of residue centers also cannot cover this witness for its natural character.

Physical finite-word realization: use one uniform head (zero keys and scores), exact grid values $T\Delta d_g x_g$, recognizing the designated label record-locally, and output $\Delta S$. Positions are public; no inverse-permutation oracle is required. $d_g\le4T^4+T<B$, $S<5T^5<2^p$, and raw magnitudes $<5T^5\Delta=5T$ are inside the ordinary polynomial range and the common grid. R-Arb reads the residue bit of the aligned integer word, with zero error; padding to surplus width is legal. This is strictly ONE query, not M-axis retrieval. Storing a second aligned word carrying the high sum allows an affine subtraction, but then introduces a genuine selective real direction; it is not a proof of a general all-query R-ReLU escape. The original one-dimensional aligned witness needs arbitrary high-bit decoding.

### 1.2 Multilinear/CRT and finite rank-one screens

With an unlimited word budget there is a simple *all-permutation*, rank-one, common-carrier counterexample. Use T distinct primes $p_u$ and $d_{qg}=a_g=\prod_{u\ne\pi(g)}p_u$. Choose frequency $\ell_q/p_q$ with $\ell_q a_{i(q)}$ equal to $\lfloor p_q/2\rfloor$ modulo $p_q$. All nuisances have zero phase, target distance at least $1/3$. The price is $\log_2 a_g\ge T-1$, already exponential in m. Thus polynomial words cannot be silently replaced by arbitrary integers. In the restricted rank-one exact prime-row strategy with arbitrary fixed integer $W$ and distinct prescribed query primes, write $d_{qg}=a_g W_{qg}$. For any selected good set S and active column g, if $p_q\nmid W_{qg}$ and q is not its true label, $p_q$ must divide $a_g$. If g is actually assigned a selected target, $a_g\ne0$ and its target row has $p_q\nmid W_{qg}$. Hence among selected rows the column can serve only one of at most $1+\lfloor\log_2B\rfloor$ eligible labels. Fix S and its assigned columns G, both of size k. Conditional on these sets their bijection is uniform; at most $(1+\lfloor\log_2 B\rfloor)^k$ of the $k!$ allocations can be certified (if a column's eligible set is larger, it cannot be certified at all). Union gives
$$
 \Pr(\ge k\text{ such good rows})\le {T\choose k}^2
 \frac{(1+\lfloor\log_2B\rfloor)^k}{k!}.
$$
For $k=\lceil\gamma T\rceil$ with fixed $\gamma>0$ this tends to zero at polynomial B, using $k!\ge(k/e)^k$ by integrating $\ln x$. This is exact-zero, fixed-distinct-prime screening, NOT a theorem for approximate residues or adaptive primes.

The standard-library script also exhausts all scales $a_g\in\{1,2,3,4\}$ and all 128 frequencies at T=4, $\tau=1/4,L=1/64$, using integer residues (no floating tolerance). For each of the 24 permutations it maximizes the number of certified queries over the same four column scales. Counts with maximal good count 2,3,4 respectively: binary match kernel $(2^{2-\operatorname{Hamming}(q,g)})$: (8,4,12); positive Vandermonde $((g+2)^q)$: (5,19,0); dense $1+(7q+11g+3qg)\bmod31$ with zero-based indices: (0,11,13). Thus small-scale global choices can look very successful; this is not an asymptotic obstruction nor a record-local encoder. Phase 23's exact sine-rank explosion remains valid; polynomial words alone do not supply a low-rank sine lift. No all-query asymptotic omniscient countermodel was obtained.

## 2. Theorem A — sequential marked entropy instead of periodic linearization

### 2.1 Finite-character reduction and the exact hypotheses

We prove a law for dependence through a finite global mark, not the fully omniscient abstract choice with unlimited dependence. It uses no tensor sine lift, no low-rank receiving matrix and no bound on unwrapped phases.

Fix public data (seed, selected eligible class, fixed outside records). There are n groups each with b true slots per axis. Their labels are independent uniform bijections of the $nb$ residual labels of each axis to the slots, and local auxiliary variables may be generated independently conditional on each group's own labels. Write $X_g$ for the entire local data including the alternative payload endpoints; in this **unmarked** experiment labels of group g, conditional on $X_{<g}$, are uniform ordered samples without replacement from the remaining labels, independently across axes. Let J be ANY finite, query-independent global mark computed even from all X (and any auxiliary randomness), with
$$
 H(J\mid\mathrm{public})\le n w_*,\qquad
 D_g=(d_{qg})_{q}\in\mathbb Z^{Mnb\times d},\quad |d_{qg,r}|\le B.
$$
Here $D_g$ must be reconstructible from $(J,X_{\le g})$ and public data; in fact the architectural application uses only $(J,X_g)$. Once $(J,X_{<g})$ are fixed, the possible $D_g$ lie in a fixed real subspace of dimension at most $s_0\ge1$. It may depend on this history. The integer requirement is on the actual normalized increments, not on a choice of basis. We permit the mark to reveal all of the archive key bank or checkpoints, and do NOT assert independence or uniformity of the labels after revealing it.

Let $P=2^{p+m+4}$, $l=p+m+3$, $d=H d_v$ for the application, with $n\le T$. $P$ exceeds the length of the union of both conditional supports in each coordinate of an aligned Bernoulli subset sum because $2nB+1<P$. All frequencies can be taken from $(\mathbb Z/P)^d$ (divided by P), with exact shift-TV on this injective finite group embedding. Define
$$
 L_*=d(p+m+4)+8,\quad t_*=2^{-10},\quad
 K=8\big[d(p+m+4)+\lceil\log_2(MT)\rceil+16\big].              \tag{2}
$$
A good query is one whose actual target i has a character with target sine $\ge t_*$ and total nuisance squared sine at most $L_*$. Such a character may depend on **every** label, endpoint and the mark.

For clarity, the Phase 23 flat-passband argument giving these constants can be reproduced in brief. In $\mathbb Z_P^d$, for a probability $\mu$ with shift-TV $\delta\ge1/4$, take $\tau=\delta/512$. The even periodic trapezoid equal to 1 at distances $\le\tau$, zero at distances $\ge3\tau$, linear in between, has Fourier coefficients $k_j$. Its Fourier series converges absolutely by its piecewise linearity (two integrations by parts); it equals the function by the geometric-sum Fejer approximate identity. For $g(x)=(1-e^{2\pi i x})\phi_\tau(x)$ we have $\|g\|_1\le96\tau^2$, $\|g''\|_{TV}\le112$: use support length $6\tau$, integral $4\tau$, first derivative variation 2, second derivative variation $2/\tau$, and $\pi<4$. Consequently $|\hat g_j|\le\min(96\tau^2,4/j^2)$ for nonzero j; at zero use the first bound. Sum up to $\lceil1/\tau\rceil$ and the inverse-square tail to get $\sum|k_j-k_{j-1}|<256\tau$. The signed kernel $\sum k_j\delta_{ja}$ on the shift a has shifted L1 difference $<\delta/2$. If every frequency with target phase-distance $>\tau$ had $|\hat\mu|\le\delta/(4P^{d/2})$, Parseval and Cauchy-Schwarz would give convolution error at most $\delta/4$ in L1 (the flat passband is exactly 1). Triangle inequality contradicts $\|\mu-\mu(\cdot-a)\|_1\ge2\delta$. Parseval here is just the finite geometric-series orthogonality of the characters. Thus some such frequency has larger Fourier magnitude. For a Bernoulli subset sum, $|\hat\mu|^2=\prod_{g\ne i}(1-\sin^2(\pi\xi\cdot d_{qg}))$; using $1-x\le e^{-x}$ bounds nuisance energy by $\ln(16P^d/\delta^2)\le L_*$. Target sine $\ge2\tau\ge2^{-10}$. Conversely if nuisance squared-sine energy is $\le1/2$, product magnitude is at least $1/\sqrt2$ by the elementary product lower bound $\prod(1-x)\ge1-\sum x$. Testing the character, whose absolute value is one, gives shift-TV $\ge|\sin(\pi\xi\cdot d_i)|/\sqrt2$. These arguments require no subset-sum regularity theorem.

We assume mean good-query fraction $>.42$ in the eligible experiment. It follows in the architectural model from correct prediction on complementary orientations (§3), and it also follows directly from a $(\ddagger)$ certificate with constants after replacing L by $\pi^2 L$ and adjusting t. For any constant target threshold t and squared-sine nuisance bound L, replace $L_*$ by L and choose $K=8(L+1+d\log_2P+\lceil\log_2(MT)\rceil+16)$; the same proof replaces $2^{30}$ in (7) by $1024/t^2$. For a different fixed positive good fraction the fixed retention, early-tail and KL constants are rescaled accordingly. In particular the $(\ddagger)$ formulation with distance energy $O(pd)$ uses $L=\pi^2 L_{\ddagger}$ and $t=2\tau$, without any wrap assumption. The following proof uses the above definite constants.

### 2.2 Posterior-predictable energy: an exact rational martingale

For every fixed query q and character $\xi$, put
$$
 f_{qg}=\sin^2(\pi\xi\cdot d_{qg}),\qquad
 \mu_{qg}=\mathbb E[f_{qg}\mid J,X_{<g},\mathrm{public}].
$$
Both are in $[0,1]$. The product
$$
 \mathcal M_j=\prod_{g=1}^j\frac{1-f_{qg}/2}{1-\mu_{qg}/2}     \tag{3}
$$
is a nonnegative mean-one martingale with respect to the marked filtration. Denominators are at least $1/2$. This uses measurability and conditional expectation only, not independence, a permutation concentration inequality, or a union over the possible marks. Since $\ln(1-x/2)\ge-x$ and $-\ln(1-x/2)\ge x/2$ for $0\le x\le1$, it is at least $\exp(\sum\mu_{qg}/2-\sum f_{qg})$. By Markov, a character with $\sum f_g\le L_*+1$ but $\sum\mu_g>K$ has probability at most $\exp(L_*+1-K/2)$. Union over **only** the at most $MT P^d$ public query-frequency pairs, using $e>2$ and (2), gives failure probability $<1/32$. This calculation is uniform in public data and conditional on J. No conditioning of the permutation probabilities has been used. On the complementary event, all good characters have predictable energy $\sum\mu_g\le K$.

### 2.3 Online common-carrier lemma: the high-mean positions

Fix a realized marked history and a query q. For group g call it high if some character satisfies $\mu_{qg}\ge\theta>0$ and $\sum_{h<g}\mu_{qh}\le K$. This is measurable **before** $X_g$ is revealed. The following bound holds for every history, even a highly atypical one:
$$
 \#\{g:\text{high for q}\}\le \frac{64(K+1)d l}{\theta}.       \tag{4}
$$
Proof: for this history take independent artificial draws $Y_g$ from the corresponding conditional laws of $d_{qg}$, and independent retention flags of probability $\rho=1/[8(K+1)]$. Also take independent fair Bernoulli coefficients $B_g$. Conditional on the sampled vectors and flags, define $S_j=\sum_{g\le j,\mathrm{retained}}B_gY_g$. A high group's witnessing direction is fixed before these artificial draws. Conditional on its retention, expected retained past sine-energy is at most $1/8$; with probability $\ge3/4$ that energy is $\le1/2$. This event is independent of the sampled target vector. Conditional on all draws and flags, the entropy increment for a retained group is exactly $H(S_g)-H(S_{g-1})=I(B_g;S_g)$, since shifting by its known vector preserves conditional entropy. For a target sine s on the good energy event, Bayes error is at most $(1-s/\sqrt2)/2$, so the increment is at least $s^2/4$ bits. Indeed conditional entropy is at most the binary entropy of the Bayes error by the error-bit argument; twice differentiating $h_2$ gives $1-h_2((1-v)/2)\ge v^2/(2\ln2)$. Expecting over retention and independent draws yields at least $\rho(3/4)\theta/4\ge\theta/[64(K+1)]$ bits per high group. Entropy telescopes even though each witnessing character is different. The entire final artificial sum is in $[-nB,nB]^d\cap\mathbb Z^d$, hence entropy $\le d l$. This proves (4). Crucially only **past** expected noise is needed. Bounding only the number of high positions conditional on total FUTURE energy would not give predictability.

### 2.4 Low-mean positions: the local-carrier sampling lemma

Fix $(J,X_{<g})$. Draw one $X_g$ from its actual posterior and a uniform true slot (axis and within-group position) of that draw. The low event is that some character has target sine $\ge t_*$ on this drawn group and $\mu_{qg}\le\theta$. Its probability $r_g$, conditional on the history, obeys for $0<\theta<1/16$ and $N=\lfloor1/(8\theta)\rfloor\le n$:
$$
 r_g\le 128\theta s_0 l/t_*^2.                                \tag{5}
$$
Proof: choose at most $s_0$ coordinate projections injective on the fixed local carrier (a nonzero basis minor suffices). Project its stacked integer increment array to $Y\in\mathbb Z^{s_0}$, padding zeros, with $|Y_r|\le B$. Evaluating any query and then any character pulls back to a real linear functional on this integer vector. Take N independent artificial copies of $X_g$ and their true slots from the SAME posterior. For each low copy choose its witness using that copy alone. Conditional on that copy, total expected squared sine over the other N-1 copies is at most $N\theta\le1/8$. With probability $\ge3/4$ the nuisance energy is at most $1/2$. For independent fair Bernoulli coefficients on all N projected vectors, the same shift-TV calculation gives mutual information at least $t_*^2/4$ for that target on the good event. The sum of the N individual mutual informations is at most the entropy of their common sum: this is conditional entropy subadditivity and independence of the N Bernoulli bits. Sum entropy is at most $s_0 l$. Therefore $N r_g (3/4)t_*^2/4\le s_0 l$; using $N\ge1/(16\theta)$ proves (5). This is an argument among independent posterior **copies**, not an assertion about independence of the real groups inside a checkpoint fiber. It works for irrational carrier bases and arbitrary real query directions.

### 2.5 Paying for mark leakage ONCE, not by conditioned forcing

We next bound the probability that the actual target slot is high. Set $\beta=w_* /(Mb)+1$. Let early groups be $g\le\lfloor7n/8\rfloor$, so the remaining labels per axis number $N_g=(n-g+1)b\ge nb/8$. Compare two query experiments with identical law of $(J,X_{<g},g,j,\ell)$, where g, axis j and within-group slot $\ell$ are uniform. In the actual experiment q's label is the true slot. In the reference experiment for early groups choose its label uniformly from the residual labels regardless of J; for late groups keep the actual law. The KL divergence (bits) of the actual experiment to this reference is at most $\beta$.

Here is the full justification. Without the mark the local labels conditional on $X_{<g}$ are uniform ordered residual samples on each axis. By the chain rule,
$$
 \sum_g\mathbb E D_{\rm KL}(\mathcal L(X_g\mid J,X_{<g})
          \Vert\mathcal L(X_g\mid X_{<g}))= I(J;X_1,\ldots,X_n)\le n w_*.
$$
This holds even when J depends on future data and reveals payload information. Dropping local auxiliaries decreases KL by the log-sum inequality (which follows from convexity of $x\log x$). Conditional on any marked history, the sum of the KL divergences of the Mb individual label marginals to uniform residual labels is at most the KL divergence of the joint ordered label list to the uniform injection law plus $M[b\log_2N_g-\log_2(N_g)_b]$, by entropy subadditivity. Here $(N)_b=N(N-1)\cdots(N-b+1)$. In early groups this correction divided by Mb is at most $\log_2(N_g/(N_g-b+1))\le1$ for $n\ge128$. Averaging establishes the stated divergence. The reference experiment is a proof-side change of the queried label only, not a change of the actual marked history distribution. There is no conditioning-based permutation forcing or multiplication of a block-forcing constant by the total checkpoint length.

Under the reference experiment, along every marked path the sum over groups of early high incidences for any q is bounded by (4). Averaging over the at most $Mnb$ residual queries and dividing by the residual label count, using $N_g\ge nb/8$, gives reference probability of early-high at most
$$
 q_{\rm hi}\le 512(K+1)d l/(n\theta).
$$
For actual probability $p_{\rm hi}$, the binary log-sum inequality gives $\beta\ge p_{\rm hi}\log_2(1/q_{\rm hi})-1$. Pick
$$
 C_\beta=2^{9+\lceil8(\beta+1)\rceil},\quad
 \theta=C_\beta(K+1)d l/n.                                    \tag{6}
$$
Then $p_{\rm hi}\le1/8$. If J reveals no information about X, we need no KL transfer and can instead use $C_\beta=4096$. This is where the proof defeats the Phase 18 ratio barrier: the rare reference event is per target slot, and the information price is **per label slot**, not a global tail on a G-term clipped sum.

### 2.6 Capacity conclusion

For $n\ge128$, if $\theta\ge1/16$ the following bound is immediate from (6) since $s_0,l\ge1$. Otherwise $N=\lfloor1/(8\theta)\rfloor\le n$ as required above. The mean good fraction is $>.42$. Drop late groups (at most $17/128$ of target slots), the failed uniform martingale event (at most $1/32$), and early-high slots (at most $1/8$). More than $1/8$ of all target slots then admit a low witness. Equation (5) and (6) imply the unconditional **Theorem A**:
$$
 \boxed{2^{30} C_\beta(K+1)d\,s_0\, l^2\ \ge\ n.}            \tag{7}
$$
Here $t_*^2=2^{-20}$ and $8\cdot128=2^{10}$. The proof permits full-word integer-aligned R-Arb, not merely residue decoding or bounded-cut ReLU. It treats any approximate character, including every carry window, and does not enumerate the strict-surplus value words. With $K=O(dm+m+\log M)$, $l=O(m)$ and bounded $w_* /(Mb)$, it is a near-linear PRODUCT law: for $s_0,d$ polylog and $n=T/\operatorname{polylog}T$ it is impossible. For example at base with $s_0=d_v,d=Hd_v$ it forces $d_v^3 H^2\,O(m^3)\gtrsim T$ when the mark ratio is bounded. The law also works for $w_* /(Mb)=o(m)$. For variable public classes, apply these estimates conditionally on each public realization and average the good-slot bounds; if all classes satisfy the same strict reverse inequality of (7), mean good fraction cannot exceed .42. No single favorable seed or small class is assumed to inherit the original error.

## 3. Full carry closure for the specified integer-aligned physical interfaces

### 3.1 Base record-local and arbitrary shared key bank

For position-only keys J may be empty. For payload-independent content keys, reveal the ENTIRE key bank as J, including all position keys needed by the decoder: cost at most $T d_kp$. With $n=T,b=1$ this is $w_* /(Mb)\le d_kp/M$, bounded at $M=m^2,m^3$. Conditional on J we do not assert independent labels. Every query/head denominator is now fixed. Each group increment is the true difference between the two local archive values, sent through this fixed normalized linear read, and lies in a fixed real carrier of dimension at most $d_v$, whether archived values are real or grid-valued. On the integer-aligned model these normalized increments are integers bounded by B. Given its local label and endpoints, each contrast is reconstructible from J. This verifies every hypothesis of Theorem A. No restriction on number of integer cells crossed, on the function of the p-bit output, or on the receiving rank has been used. For the shared-bit restriction of an axis-specific model, set all axis payloads at a record equal; any per-input solver must also solve this subset.

### 3.2 Phase 20 full hybrid causal lift: one compressed mark, NOT one mark per snapshot

We give details because a chronological argument ignoring future *label* dependence of a past group's contrast is false. Fix Phase 20's exact functional interface: each archive writer sees at most F positional references including own raw record, sparse raw reads and past endpoints of exact lattice prefix states $Z_e=\sum_{s\le e} b_s\otimes V_s^{(0)}$. Total lattice dimension r stacks all state types; raw finite words and coefficient word bound $p_b$ give per-b-record increment alphabet of at most $2^{B_0}$ where
$$
 B_0=r d_v(p+p_b+\log_2 b+2),\quad
 b\ge2^{16}B_0\quad\text{(power of two dividing T)}.
$$
For pure copy use b=1,B0=0. This treats the exact functional class, including certified rounded physical point copies and the state-probe examples, not arbitrary dense nonuniform weights. Each block's influence set contains all writers with a raw reference or state endpoint inside that block. Total incidence $\le TF$. Discard high influence blocks (size $>8bF$, fewer than $G/8$ with $G=T/b$); conflict degree at most $8bF(F-1)$ because each receiving row has at most F source blocks. Greedy coloring with $q_0=8bF(F-1)+1$, restrict to any promised prefix with at least $7G/8$ complete blocks, discard color classes smaller than $G/(8q_0)$, so eligible mass is at least 5/8. Select seed weighted by its eligible fraction and then color class proportional to number of eligible blocks, and fix outside raw data. This selection is independent of labels and payloads before query selection, conditional error is at most $(8/5)\varepsilon$, and the n active groups satisfy
$$
 n\ge n_{\min}=T/(8b q_0),\qquad R_*\le8bF                      \tag{8}
$$
affected rows per group. Influence clusters are pairwise disjoint. Conditional on this public selection and fixed outside data, the unmarked labels on active slots are exactly independent uniform residual permutation axes.

For each active block, conditional on its local labels, pick two payload vectors in the same exact increment fiber by the Phase 17 complementary coupling, independently across blocks conditional on labels. Recall the proof: sequential maximal coupling of a fiber law with a uniform b-cube costs expected Hamming error at most $\sqrt{b D\ln2/2}$ when its entropy deficit is D, by binary entropy curvature and Cauchy-Schwarz. Draw a uniform cube and its complement and sample the two endpoint couplings to the SAME fiber with their correct marginals. Mean disagreement loss averaged over a fiber chosen with its original probability is at most $\sqrt{2b B_0\ln2}$ since the increment alphabet has entropy at most $B_0$. Divide by b and use $b\ge2^{16}B_0$ to get disagreement fraction $>.99$. Orientation coins are independent fair and leave every block's increment unchanged. Pure copy flips the one bit exactly. The endpoint pairs are local auxiliary variables in X, generated using ONLY each group's own labels and public data, before exposing any mark.

**Reveal just the n active increments** as the first component of J, total at most $nB_0$ bits. Do NOT reveal every state snapshot at every future archive receiver. Because outside raw records are fixed, this mark determines every state at a past endpoint OUTSIDE the interiors of active blocks, including future checkpoints relative to a given group. An endpoint inside an active block can be reconstructed from its start state (already determined) and the block's own local endpoint payload variant. Consequently a writer in the disjoint influence cluster of g depends, once this mark is fixed, only on $X_g$ and the sign of g. Its raw references outside g are fixed; every state reference inside another active block would violate the disjoint-cluster selection. A writer outside all clusters is determined by the increments and fixed outside data. This proves reconstructibility even for a nonlinear writer reading a much later state endpoint together with a raw record of g, or reading multiple state endpoints. It does not use chronological independence after revealing checkpoints. The verification includes an explicit future-snapshot example where ignoring this mark would be incorrect.

For payload-independent archive keys also reveal all keys of the affected rows, at most $nR_*d_kp$ bits (position-only cost zero; own-record content keys require only $nbd_kp$). All other keys are determined by the increment mark and outside data. Thus the ENTIRE frozen bank and its exact positive denominators are known after J. Key banks are constant over orientations by the hypothesis on keys. Each group's normalized increment array now lies in a fixed real space of dimension $s_0=R_*d_v$, and is reconstructible using J and $X_g$ alone. All p-bit aligned outputs have integer group increments bounded by B. For the fully specified physical model the actual mark budget is
$$
 \frac{w_*}{Mb}\le\frac{B_0+w_{\rm key}}{Mb},\qquad
 w_{\rm key}=0,\ b d_kp,\ \text{or }R_*d_kp,                  \tag{9}
$$
respectively. The sum of label information revealed by this mark is charged via the KL chain in §2.5, not a permutation-forcing union bound, and NOT by pretending the fibers retain uniform permutations.

Conditional on the augmented data, the unrounded aligned response is $c_q+\sum_g x_g d_{qg}$. On target endpoint disagreement its two shift laws have optimal success $(1+\mathrm{TV})/2$ by choosing the larger likelihood; averaging the per-input accuracy and disagreement gives mean $\mathbf1_{\rm disagree}\mathrm{TV}>.99-2(8/5)\varepsilon>.67$. Hence the mean fraction of queries with disagreement and TV $\ge1/4$ is greater than $(.67-.25)/.75=.56$, in particular $>.42$. (The looser .42 used in the proof also follows merely from $\mathrm{TV}\le1$.) This proves the premise of Theorem A and closes **all** unrestricted joint finite-word raw maps and arbitrary nonlinear writers in this integer-aligned payload-independent-key interface. No decoder slope/width assumption is involved. For base the same calculation has disagreement 1 and the original error. The average uniform-query interpretation for the indexed prefix follows by using the eligibility mass of that prefix; it is not a per-input guarantee on its omitted tail.

### 3.3 Explicit thresholds and exact matching limits

Use the conservative Phase 15/20 ceilings $F,H\le8m^7$, $r\le m^2,p_b\le p,d_v\le5m^5$. For $m\ge2048$, as in Phase 20 take $b\le2^{25}m^9$, $R_*\le2^{31}m^{16}$, $q_0\le2^{35}m^{23}$, $n_{\min}\ge T/(2^{63}m^{32})$. For example choose a power of two between $2^{24}m^9$ and $2^{25}m^9$ in the lattice case: $\log_2b\le25+9\log_2m\le4m$, $p\le12m$, hence $B_0\le145m^8$ and $b\ge2^{16}B_0$; the upper bound divides T because the chosen b is a power of two below T. Then $s_0\le2^{35}m^{21}$, $d\le2^6m^{12}$, $l\le14m$, $K+1\le2^9dm$. The necessary ratio in (7) is at most
$$
 \frac{2^{157} C_\beta m^{80}}{2^m}.                           \tag{10}
$$
Position keys: $\beta\le2,C_\beta\le2^{33}$; own-record keys with $M\ge m^2$: $d_kp/M\le24$ and $\beta\le26,C_\beta\le2^{225}$. Both ratios are <1 at $m=2048$. General content with $F\le4m,M=m^3$: $R_*d_kp/(Mb)\le768$, $\beta\le770,C_\beta\le2^{6177}$. Ratio <1 at $m=8192$. The log inequalities strengthen thereafter because $m-80\log_2m$ increases for these m. They imply $n_{\min}\ge128$. Fixed M content keys need not have bounded mark ratio; fixed M position keys are covered. These finite thresholds remain far beyond current physical context lengths.

Phase 15's recurrent positive examples operate with rounded-copy prefill and rounded bit-reading decode; the latter is functionally integer-affine when its exact point-copy certificate is available. Our negative theorem has the matched prefill and resource ceilings and makes NO bounded-cut restriction on integer-aligned decode. But a general acyclic reader may use nonadditive rounding, e.g. the exact carries of Phase 22, while the recurrent example merely happens to admit an aligned functional decoder. We do NOT promote that to an unrestricted both-stage-rounded chunk-size separation. The exact distinction is the **aligned integer-affine subclass**, not the full rounded class with arbitrary real contrasts. Likewise payload-dependent denominators do not preserve this block-additive integer representation.

## 4. Theorem B — omniscient abstract subspaces: arbitrary huge prime powers with short residue alphabets

Theorem A makes a major architectural advance but is not a proof for the adversary in the question who sees ALL labels and freely selects arbitrary vectors in distinct subspaces. Here is a separate theorem for that fully omniscient quantifier. It genuinely crosses the square-root modulus frontier, without imposing a bound on the size of any integer quotient or on the magnitude of the polynomial coefficients.

### 4.1 A prime-power root polynomial with unequal multiplicities

Let $Q=P_*^r$ be any prime power; P_* need not be small. For one query suppose an integer coefficient $c_g=\ell_q^\top d_{qg}$ has target residue $a\bmod Q$ distinct from each of J_0 nuisance residues $a_1,\ldots,a_{J_0}\bmod Q$. Apart from at most E outlier groups, all nuisances have one of those residues. These roots and the character may depend arbitrarily on all labels. Use integer representatives in $[0,Q-1]$. For a prime modulus the ordinary product of the J_0 roots is nonzero at the target and zero at the nuisance roots modulo P_*. For a prime power the ordinary product can FAIL after valuation division: e.g. Q=16, target 0, roots 1, 8, 12, target valuation 5 but the lift 17 of root 1 has product valuation only 4.

Here is a general exact repair. Order the roots so that $v_j=\nu_{P_*}(a-a_j)$ is nonincreasing, $0\le v_j<r$. Define
$$
 F(z)=\prod_{j=1}^{J_0}(z-a_j)^{2^{j-1}},\qquad
 e=\sum_j2^{j-1}v_j.                                         \tag{11}
$$
At $z\equiv a\pmod Q$ the valuation of this polynomial is exactly e. At $z\equiv a_j\pmod Q$ the jth factor gains at least $r-v_j$ units of valuation; factors with $v_l\le v_j$ lose none; a factor with $v_l>v_j$ can lose at most $v_l-v_j\le r-v_j$. This is the elementary ultrametric equality $\nu(u+v)=\min(\nu(u),\nu(v))$ for unequal valuations, proved by dividing the smaller power of P_* and reducing modulo P_*. Hence net gain is at least
$$
 (2^{j-1}-\sum_{l<j}2^{l-1})(r-v_j)=r-v_j\ge1.
$$
If a factor is exactly zero the assertion is immediate. Therefore $F(c_g)/P_*^e$ is integer on the target and every non-outlying nuisance, nonzero modulo P_* at the target, zero modulo P_* at all these nuisances. Degree $D\le2^{J_0}-1$ (prime modulus: $D\le J_0$). Empty nuisance alphabet uses degree zero and can be handled by padding D to one. This is NOT high-bit extraction by a low-degree polynomial on arbitrary residues; the short alphabet is the stated extra condition. In particular one cannot replace the proof by merely doing field algebra over $\mathbb Z/P_*^r$.

### 4.2 Tensor allocation after removing outliers

Retain each group independently at rate $\rho=1/[16(E+1)]$ on the allocation side, after choosing a witness for each good slot. Suppose mean fraction of slots admitting the above alphabet certificate is at least $2/5$ (the extra alphabet property is NOT supplied by the shift-TV lemma). On conditional retention of its target the probability all at most E outliers are absent is at least 15/16. Let $n'=\#$retained and $Y=\#$good isolated retained slots divided by Mb. Then $\mathbb E[Y/n_0]\ge3/8$, $n_0=n\rho$, $Y\le n'$. Binomial variance at most $n_0$ gives outside probability $\le4/n_0$ for $n'\notin[n_0/2,2n_0]$; Cauchy-Schwarz bounds $\mathbb E[(n'/n_0)\mathbf1_{\rm outside}]\le6/n_0$. Thus if $n_{0,\min}=n_{\min}/[16(E+1)]\ge128$, the event in the band with $Y\ge n'/16$ has probability at least $(3/8-6/128-1/16)/2>1/8$. No claim is made about solving the original input after deleting groups. Retention is independent of label permutations and the global mark choices.

On this event put $a=\lceil Mb/32\rceil,k=\lfloor n'/32\rfloor$. At least $n'/32$ groups have a or more good slots, so select k such groups and exact masks of a slots. Then $k\ge n_{0,\min}/128$, $n'/k\le64$. Use (11) on each selected query for the common prime P_* of the prescribed Q. Coefficients $c_g(q)$ before the polynomial are real directions on the unnormalized local carriers (any query-specific normalization absorbed in the direction), integer by the alignment assumption. Expand the divided polynomial in scalar powers, using the constant tensor and all tensor powers of the original local carrier up to degree D. The lifted local dimension and direction dimension are respectively bounded by
$$
 s'=(D+1)s_0^D,\qquad h'=(D+1)h^D,
$$
where $h\ge1$ is the original query direction dimension (e.g. $H d_v$). Indeed each evaluated power is the linear image of the corresponding tensor power of the fixed local space; the degree-zero vector contributes dimension one. Each direction (including arbitrary root choices and valuation division) is common across the groups for its query. No added marks for roots or directions, and no rationality assumption on the original spaces.

For completeness, condition ONLY on the unordered selected label sets of the fixed slots within each axis. For $N_j$ selected labels in axis j and $n_{gj}$ selected slots in group g and axis j, the uniformly distributed allocations have cardinality
$$
 |\mathcal F|=\prod_j N_j!/\prod_g n_{gj}!\ge(ka/(eMb))^{ka}.
$$
The bound follows from $N_j!\ge(N_j/e)^{N_j}$, $n_{gj}!\le b^{n_{gj}}$, and convexity of $x\ln x$ over M axes. For each candidate local mark tuple (w bits per group), the integer vector indexed by allocations, with coordinates
$$
 Y_\phi=\prod_{q\ \mathrm{selected}}[F_q(c_{\phi(q)}(q))/P_*^{e_q}],
$$
lies in a fixed real tensor evaluation image of dimension at most $(s'h')^{ka}$. One tensor copy per selected slot at each group and one direction tensor per query suffice, because each candidate allocation assigns exactly a slots to each group. Mark choices may depend on all labels; we union over them, not condition on them. At the true allocation the coordinate is nonzero modulo P_*; each alternative allocation has at least one factor divisible by P_*. Vectors certifying different allocations are linearly independent over the reals: restrict to their indicated coordinates, obtaining an integer square minor diagonal with nonzero diagonal modulo P_*. Its determinant is nonzero. Thus at most $(s'h')^{ka}$ allocations are certifiable for fixed marks and masks. This is a characteristic-P_* integer-minor argument, not Euclidean domination of oscillatory sine vectors.

Union over groups, masks and marks gives the upper probability
$$
 {n'\choose k}{Mb\choose a}^{k}2^{wk}
   [32e\,s'h'/k]^{ka}.
$$
Use $\binom{n'}k\le(64e)^k$, $\binom{Mb}a\le(32e)^a$, $e<3$, and $k\ge n_{0,\min}/128$. Per selected slot the probability base is bounded by
$2^{21}256^{1/a}2^{w/a}s'h'/n_{0,\min}$.
If that is below $1/16$, the upper probability is at most $1/16$, contradiction. Hence the necessary **Theorem B** wall is
$$
 \boxed{s'h'\ge\frac{n_{\min}}{2^{29}(E+1)}
                       256^{-1/a}2^{-w/a}.}                   \tag{12}
$$
The proof does not count checkpoint tuples and does not require any reconstructibility of the omniscient adversary's choice of u_g from local labels. It has no Q^2 thinning loss. For prime powers Q of arbitrary polynomial size it excludes alphabet size $J_0\le(1-\eta)\log_2m$ for fixed $\eta>0$, polylog s0,h, $E\le T^{1-\eta'}$ for fixed $\eta'>0$, and bounded w/(Mb); for prime Q it suffices $J_0=o(m/\log m)$. These statements use $\log_2(s'h')=O(D\log m)=o(m)$. The hypothesis is genuinely stronger than small torus energy; the distinct-residue simultaneous-frontier witness in §1 defeats it.

For $J_0\le3$ and $E\le m^4$ take $D\le7$; at the caps in §3.3, $h\le2^6m^{12}$, so $s'h'\le2^{293}m^{231}$. The ratio of left to required right in (12) is at most
$$
 2^{394}m^{267}2^{w/a}/T.                                      \tag{13}
$$
With position marks w=0 it is below 1 for $m\ge4096$; own-record marks $w/a\le768$ at $M\ge m^2$ give $m\ge8192$; general content $F\le4m,M=m^3$ gives $w/a\le24576$ and $m\ge32768$. The ratio decreases thereafter. The band-size condition is also satisfied by (8). Theorem B applies to an arbitrary Boolean full-word decoder only **if** its successful shift-TV certificates obey this alphabet condition; it is a theorem of torus allocation, not an assertion that arbitrary integer carries are short-alphabet. For composite Q one may apply it if one common prime-power factor separates the target from the nuisance roots after reduction; two distinct residues modulo a composite Q can agree on one prime-power factor, and no such factor is guaranteed simultaneously for all roots.

## 5. Exact scope and remaining mathematical question

* The fully omniscient subspace problem is not equivalent to the physical local encoder problem. Theorem A requires a mark with bounded average bits per true slot, making actual integer arrays reconstructible sequentially with a fixed local carrier. In the physical hybrid model the n increments and key bank provide that mark, irrespective of their correlation with labels. In the omniscient abstract problem a group can encode information about future labels in its coefficient choices even when its own label is unchanged. Revealing arbitrary global vector choices is not free: for fixed normalized spaces one can encode a vector by its at most $s_0$ bounded integer pivot coordinates, giving the restricted diagnostics $w_*\le w+s_0(p+3)$ per group (plus any normalization data if needed). This closes the clean rank-one *fixed normalized space* adversarial problem at growing M, since the per-slot ratio is small, but is generally vacuous for strict-surplus polylog dimensions or M=1. We do NOT use that enumeration for the physical theorem. Marking the entire permutation costs order m bits per slot and can make the true target deterministic; a reference-event probability $1/T$ then has KL cost m. The exponent in (6) is not removable by claiming the posterior is still uniform.
* Theorem A's key/normalization mark is valid for all parallel payload-independent keys in the specified total shared key-bank model; distinct payload-dependent denominators are still outside the additive increment representation. Finite-word arbitrary raw maps and arbitrary nonlinear writers are allowed, because the mark reconstructs the exact state probes, not approximations to them.
* For abstract unnormalized marked subspaces with unknown label-dependent row normalizations and unbounded omniscient coefficient choices, neither the reconstructibility condition nor the short residue alphabet follows from $(\ddagger)$. The simultaneous huge-Q/huge-W witness proves small-denominator and bounded-wrap alternatives are not exhaustive even for legal finite words; it is not a random-permutation all-query counterexample. Full abstract allocation with arbitrary such choices (including the clean fixed-M scalar rank-one case) remains open. The new architectural theorem sidesteps, rather than proves, that stronger mathematical conjecture.
* General real-to-rounded observations can fail exact addition even for record-local values; Phase 23's physical superpolynomial tiny-shift witness still rules out assuming a polynomial Fourier band on the unrounded signal. The next unobstructed target is a finite-word analogue of the sequential entropy argument that handles those nonadditive pushforward laws, not another claim of full rounded closure from integer alignment. General dense cross-cut-full-rank nonuniform prefill remains open.

The contribution is a new sequential posterior-energy / entropy-increment law plus a prime-power polynomial capacity bridge. It closes arbitrary integer carries for actual position/label-key shared attention in the base and stated causal interfaces, while precisely isolating the stronger omniscient and nonadditive rounding problems. No paper, Study VI, or prior file is revised.
