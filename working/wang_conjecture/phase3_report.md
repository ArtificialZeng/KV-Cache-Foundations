# Wang Phase 3 — a response-table lower bound beyond row rectangles

**Regime and verdict: RESPONSE-TABLE LOWER BOUND PROVED; logarithmic optimality gap explicitly remains for growing cache.** We retain Phase 1's Model R and Controller B ($c=0$), with $n\ge16$, $1\le k\le\lfloor n/4\rfloor$, $1\le s\le n$, positive integers $H,m,p$, $b=Hmp$, $a=\lceil\log_2 n\rceil$, $B=\lceil a/b\rceil$, wide persistent state $D=p\lceil(4a+4b+16)/p\rceil$ bits per token, and constant randomized per-input error $0\le\varepsilon<1/3$. Every non-query token can participate, retain its state, and attend to the same selected cache; continuous softmax is rounded only at the head output. Write $R=b2^{mp}$ for the whole shared response-table bit bound. The principal case is $s=n$ (also mandatory full attention $S^{(\ell)}=[n]$, not merely an available budget), $H=m=1,p=4$, $k=\lfloor n/4\rfloor$; we also cover $s=\lfloor\sqrt n\rfloor$ and $s=2$. For ordinary order-preserving scalar rounding as in finite-precision arithmetic, the new explicit all-cache lower bound is $8RL\ge(\lfloor k/4\rfloor-7)(1-2\varepsilon-1/16)$ for $k\ge64$, i.e. $n_0=256$ in the dense case. This gives $\Omega(n)$ for fixed $b$, independent of $s$, improves Phase 2 at growing $s$, and excludes polylogarithmic or $O(\sqrt n\,\mathrm{polylog}\,n)$ depth even at full cache. We also give a weaker $\Omega(n/\log(s+1))$ bound if the term “rounding” is interpreted as an arbitrary nonmonotone alphabet-valued map, without imposing monotonicity on that enlarged model. Whole-array pointer doubling itself needs $\Omega(n\log n/R)$ layers even to obtain the first squared-pointer array at fixed constant per-token error (exact inequality for $n\ge16$, explicit factorial scaling for $n\ge144$); it does not prove that lower bound for a single endpoint. Combining the new proof with Phase 2 gives $\Theta(n\log n)$ for bounded $s$ and $\Omega(n\max\{1,\log n/s\})\le L_B^*\le O(n\log n)$ for all $s$ at fixed $b$ and ordinary rounding. No $o(n\log n)$ all-input endpoint algorithm was found. All thresholds and constants are stated below; no astronomical input scale, oracle, increased key dimension, or hidden bandwidth is used.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample hunt: full cache is not an addressable parallel memory

The primary definition is [Wang v1, Def. 2.1 and Def. 2.4](https://arxiv.org/html/2604.17935v1), together with the query-only restriction in Remark 4.13 and the state-width repair in [Phase 1](phase1_report.md). We do not change R. In particular every head computes ordinary shared-set softmax of query/key inner products, followed by coordinatewise rounding; public positions and time may enter local projections. There is no recipient-specific additional private mask, position-pair score oracle or direct access to an unrounded score vector. These are precisely the shared-response-table premises in [Phase 2, §4](phase2_report.md). The full cache contains the $n$ permutation rows; the separate public-start query is not an extra input row.

Fix independent random tapes. Let $\mathcal A=\mathcal Q_p^m$, of size at most $2^{mp}$. For head $h$ in layer $\ell$, define the entire table
$$
T_{\ell,h}(q)=\operatorname{round}\left(
\frac{\sum_{i\in S^{(\ell)}} e^{\langle q,K_{\ell,h,i}\rangle/\sqrt m} V_{\ell,h,i}}
{\sum_{i\in S^{(\ell)}} e^{\langle q,K_{\ell,h,i}\rangle/\sqrt m}}
\right),\qquad q\in\mathcal A.
$$
Empty cache produces the fixed zero. Public head-specific scales are immaterial. The tables of all heads have at most $R=b2^{mp}$ bits per layer (fixed public enumeration and padding). Given the whole table transcript $\tau_{<\ell}$, each token state is a function of its own original row and that transcript, by induction: it computes its own query, reads the corresponding entries, then locally updates. This holds even with unrestricted local memory. The query token starts public, so the selector, its state, all later selected sets, and the final output are determined by the transcript. No cache index carries independent data. In particular **16 distinct queries with 4-bit outputs do not constitute $n$ independent words of communication**.

### 1.1 Actual mandatory-full-cache upper: one bit without a dominant softmax weight

It would be wrong to say that full attention with fixed precision cannot even do one exact data-dependent lookup. Here is a zero-error construction without evicting any token at all. It also works if exactly $s$ rows must be selected. Use $H=m=1,p=4$, the alphabet $\{0,1,\ldots,15\}$, all keys and queries zero, and ordinary nearest rounding (either convention at ties).

All tokens preserve their raw records and keep the same broadcast pointer $u$ (initially 1) and partial word accumulator. Both fit with the raw record in the prescribed $D$ bits. To read bit $j$ of $\pi(u)-1$, select a deterministic set of size $s$ containing $u$ (for $s=n$, this is always the full set). Let $P$ consist of its first $\lfloor(s-1)/2\rfloor$ indices in numeric order. Each selected token $i$ emits the value
$$
V_i=\mathbf1_{i\in P}+2\,\mathbf1_{i=u}\,\mathrm{bit}_j(\pi(i)-1).
$$
The selected set and $P$ are computable locally from common $u$, $s$ and public indices; selection is query-only. The unrounded response is exactly
$$
\frac{\lfloor(s-1)/2\rfloor+2\,\mathrm{bit}_j(\pi(u)-1)}s.
$$
It is strictly below $1/2$ for bit 0 and strictly above $1/2$ for bit 1, for both odd and even $s$ (including $s=1$). The rounded response is zero if and only if the desired bit is zero. Each token, including the query, can decode that same bit and append it to its accumulator, replacing $u$ after a public $a$-layer word boundary. This uses only values 0,1,2,3 and no intermediate high-precision stored message. It exploits the stipulated continuous softmax before final rounding; it is not robust to an additional rounding of the average before the stated output quantizer. There are exactly $ka$ layers and no early termination. The at-most-$s$ model also retains the faster singleton upper $kB$ from Phase 2. Thus full cache does not by itself create a logarithmic-depth algorithm, nor does dilution alone prove an impossibility of exact reading.

### 1.2 All-token pointer doubling: a strong but different impossibility

Test the natural attempted shortcut “each row uses the broadcast table to update its successor to its successor's successor, then double repeatedly.” For $M=\lfloor n/2\rfloor$, take disjoint row sets $U=\{u_1,\ldots,u_M\}$ and $W=\{w_1,\ldots,w_M\}$, and the family
$$
\pi(u_i)=w_i,\qquad \pi(w_i)=u_{\sigma(i)},\qquad \sigma\in S_M,
$$
with the possible leftover vertex fixed. For every $i$, the original row at $u_i$ is fixed independently of $\sigma$, while $\pi^2(u_i)=u_{\sigma(i)}$. Therefore, at any fixed tape and fixed shared-table transcript, the entire array of proposed squared successors at the $M$ tokens of $U$ is fixed. Even if a token is allowed to hold an encoding and decode its own squared successor locally, this argument applies to the decoded output.

If all these positions are correct simultaneously with probability $>2/3$ on each input, uniform $\sigma$ and transcript counting give $2^{RL}\ge (2/3)M!$. We can even require only each position's own error $<1/3$ on each input. Averaged over the uniform permutation and network coins, the expected number of erroneous positions is $<M/3$. Markov gives probability $>1/2$ of at least $r=\lfloor M/3\rfloor$ correct positions. For a fixed predicted vector, at most $\binom Mr(M-r)!=M!/r!$ permutations agree at $r$ or more positions (specify an arbitrary set of $r$ correct coordinates; an inconsistent prediction only reduces the count). Union over at most $2^{RL}$ transcripts for each tape; average the resulting upper bound over tapes. Hence
$$
\boxed{RL>\log_2(r!)-1.} \tag{Double}
$$
For example $n\ge144$ implies $r\ge n/8$ and $\log_2(r!)\ge (r/2)\log_2(r/2)$, proving the claimed asymptotic lower bound with a finite, nonastronomical threshold. The exact counting inequality works already at $n=16$ (where it may be weak).

This rules out bit-serialized parallel pointer doubling with a locally recoverable squared pointer at every row in $O(\log^2 n)$ layers for fixed $b$. It does not rule out algorithms that avoid ever constructing that array. The task in this memo remains a **single** output $\pi^k(1)$; (Double) is explicitly not its lower bound.

### 1.3 Why the previous row-product proof still cannot simply be reused

Take two selected rows, zero keys, values $2x,2y$ for independent local bits $x,y$. The rounded mean equals 1 exactly when $x\ne y$. Its fiber includes $(0,1)$ and $(1,0)$ but excludes the cross pairs. For $s=n$ even, pad remaining rows with constant value 1; the mean may round to 1 in more cases, so that padding is not a valid general separation. A full-cache separation for every $n\ge16$ uses instead the threshold at $1/2$: take two independently swappable pairs of permutation rows, one designated row in each emits its bit as 1, all other rows have fixed values summing to $\lfloor(n-1)/2\rfloor$ (achievable using fixed 0/1 values on the other $n-2$ rows). For odd $n$, mean rounds to 0 exactly when both bits are 0, and rounds to 1 otherwise. For even $n$, choose tie-down and baseline $n/2-1$: mean rounds to 1 only when both bits are 1 (the output-0 fiber is nonrectangular); for tie-up the output-1 fiber is nonrectangular. The two independent bit choices are implemented by disjoint swaps and every combination is a permutation. There is no product posterior from the rounded table, including complete-table conditioning when all keys are zero. Thus substituting $R$ for $2sb$ in the Phase 2 determinant argument would be invalid.

## 2. New reduction: expected constant communication for one rounded aggregate comparison

Rather than trying to restore row rectangles of the network's table, construct a **different**, refined transcript, in which two parties actually communicate. The refinement cost is small in expectation under a product input distribution, using comparisons rather than raw K/V disclosure.

### 2.1 Median comparison lemma (elementary proof)

Suppose Alice knows a finite-support real random variable $U$ as a function of her private input, Bob similarly knows $V$, and their private inputs are conditionally independent given the public protocol history. They know the functions and their conditional distributions but not the other party's actual variable. There is a deterministic interactive comparison protocol revealing the trichotomy of $U$ and $V$ using at most 8 bits of **expected** total communication under this conditional law, uniformly over support sizes and real magnitudes.

Choose a public median $t$ of the half-mixture of the two conditional distributions. Thus each strict side of $t$ has half-mixture probability at most $1/2$. Both parties report their relation to $t$ (<, =, >), each in two bits. If relations differ, the order is known. If both equal, equality is known. Otherwise, recurse on the common strict side, using the newly conditioned laws. At any reached history the private inputs are still independent: all deterministic local messages refine the current rectangular fiber by a constraint on just one party. Both conditional distributions and the selected median are in principle computable publicly by enumerating the finite possible inputs. Computation is uncharged in this **proof simulation**, not added to Model R.

Write $a_-,a_+$ and $b_-,b_+$ for the two laws' strict-side probabilities. Since $a_\pm+b_\pm\le1$, we have $a_\pm b_\pm\le1/4$. Thus the continuation probability is $a_-b_-+a_+b_+\le1/2$ at every history. The expected number of stages is at most $\sum_{j\ge0}2^{-j}=2$, each costing four bits, hence the claimed 8. This protocol terminates on every input because the median may be chosen at a support point and the common strict-side branch discards it from the finite union support. Atoms, ties, equal variables, and highly unbalanced supports are included. The lemma does not claim constant worst-case communication.

### 2.2 Simulating the *whole* softmax response table, including all collaboration

Let the original permutation rows be partitioned publicly between Alice and Bob (public rows may be assigned to either), with each row determined by only that party's private input. Assume these two private inputs have an independent prior and the network uses independent random tapes. Fix a tape. Both parties reconstruct the current query state and the selected indices from the already reconstructed tables. Each party computes precisely the current representations, all selected K/V and all local queries for its own rows using the same tables. This induction allows arbitrary nonlinear layers and arbitrary persistence; no non-query state is left uncharged or treated as if it were fixed.

For any possible head query $q\in\mathcal A$ and output coordinate, write $w_i=\exp(\langle q,K_i\rangle/\sqrt m)>0$. For a public scalar threshold $t$, deciding whether the unrounded head output is above, equal to or below $t$ is exactly deciding the sign of
$$
\sum_{i\in S} w_i(V_{i,j}-t)
 = \underbrace{\sum_{i\in S\cap A}w_i(V_{i,j}-t)}_{U}
 -\underbrace{\left(-\sum_{i\in S\cap B}w_i(V_{i,j}-t)\right)}_{V}.
$$
Denominator positivity is the only algebraic fact needed. Each sum is a finite-support real function of one party's input, given the protocol history. This does not quantize exponentials or pretend that addition of private key/value vectors is free. Compute the trichotomy by §2.1. The comparison history, unlike the mere quantized response table, **is a rectangle** on the two private input spaces, and conditional independence is maintained even across layers and adaptive cache choices.

Ordinary rounding to an ordered alphabet (nearest, with fixed ties, or standard directed rounding) partitions the line into ordered intervals with known endpoints. Binary search identifies the output symbol with at most $p$ comparisons, even for an irregular alphabet of at most $2^p$ scalars. Each comparison gives equality information too. Across $H$ heads, $m$ coordinates and up to $2^{mp}$ queries, at most $pHm2^{mp}=R$ threshold comparisons are needed per layer. Empty caches have no cost. All comparisons are run serially in the proof; their outcomes are public. Condition on the entire actual comparison transcript, not merely the tables. The lemma applies at every comparison, so the simulated two-party protocol has
$$
\boxed{\mathbb E[\text{total bits}]\le 8RL.} \tag{Sim}
$$
This is independent of $s$, the width of retained state, and the magnitude of the real logits. Every head table is computed exactly before the next simulated network layer. It is not a simulation charging only the one query output or relying on any row-product property of attention. It does use genuine ordered rounding, rather than a completely arbitrary (possibly oscillatory) map from a real number to an alphabet label.

**Quantizer robustness check.** If the wording of Definition 2.1 were interpreted to permit arbitrary deterministic alphabet-valued maps, then a different simulation sends, for each head, both parties' histograms of selected joint K/V symbols. There are at most $2^{2mp}$ bins per head; each count is in $\{0,\ldots,s\}$. This determines every unrounded query response exactly and hence any fixed quantizer's result. It costs at most $2H2^{2mp}\lceil\log_2(s+1)\rceil$ bits per layer in the worst case, independent of any order property. Below the same argument gives the stated weaker lower bound for this enlarged alphabet-map variant. The main result is for actual arithmetic rounding, not for unmentioned nonmonotone quantizers. Under both interpretations the table is shared; arbitrary private recipient-specific quantizers are not part of R.

## 3. Dense single-endpoint lower bound: an inner-product gadget on the original permutation promise

It remains necessary to exhibit a hard product distribution whose answer is one pointer endpoint, not all squared pointers. We give one from scratch.

### 3.1 Four lanes, four stages per independent bit pair

Set $q=\lfloor k/4\rfloor$ (here $q$ is a bit-count, not a head query). Use $4k\le n$ rows arranged as vertices $(t,j)$, $0\le t<k$, $0\le j<4$, with numeric labels $4t+j+1$; the start is $(0,0)$, label 1. Every stage maps its four vertices bijectively to the next stage modulo $k$, and unused rows are fixed points. Alice has $x\in\{0,1\}^q$, Bob has $y\in\{0,1\}^q$, independently uniform. Let the involutions on lane labels be
$$
A=(0\ 1)(2\ 3),\qquad B_\mathrm{lane}=(0\ 2).
$$
At stages $4i,4i+1,4i+2,4i+3$ use respectively $A^{x_i}, B_\mathrm{lane}^{y_i}, A^{x_i}, B_\mathrm{lane}^{y_i}$. Leftover stages use the identity. These transitions give a permutation for every $(x,y)$, with every private row controlled by just one party and the partition publicly known. No row contains a precomputed mixed predicate. If either bit is zero, the four-stage map is the identity. If both are 1, the map is $(0\ 2)(1\ 3)$, as one verifies on the four lanes. Thus after exactly $k$ hops the orbit returns to stage 0 at lane 0 or 2 according to
$$
\boxed{\pi^k(1)=1+2\left(\sum_{i=0}^{q-1}x_i y_i\bmod 2\right).} \tag{IP-embed}
$$
Padding here is only the at most three identity **stages inside the input permutation**, not additional generated tokens, larger depth or a modified problem. It works for every $n\ge4k$. A purported correct endpoint algorithm also predicts this binary inner product; map output 3 to bit 1 and every other output to bit 0, so its bit error cannot exceed its original endpoint error.

### 3.2 Signed rectangle bound including variable-length communication and constant error

For the uniform independent $q$-bit inputs define the sign matrix $F(x,y)=(-1)^{\sum_i x_i y_i}$. Its rows are orthogonal with squared norm $2^q$: summing the product of two distinct rows over $y$ cancels by flipping one coordinate where the rows differ. Thus for any rectangle $E=P\times Q$,
$$
|\mathbb E[F\,\mathbf1_E]|
\le 2^{-q/2}\sqrt{\Pr(E)}. \tag{Rect}
$$
Indeed the unnormalized sum is $\mathbf1_P^\top F\mathbf1_Q$, bounded by $2^{q/2}\sqrt{|P||Q|}$ by Cauchy–Schwarz, and normalization is $2^{-2q}$.

Consider any deterministic interactive protocol with public output bit, on this product input. Its leaves are disjoint rectangles, since each message is local given the previous history. Let $C$ be its total bit cost; its tree uses a public binary encoding (fixed two-bit trits in the comparison procedure), so leaves are prefix-free. Among leaves of length at most integer $T\ge0$, there are at most $2^T$. On each leaf the output sign is fixed. By (Rect) and Cauchy–Schwarz on the sum of square roots of their masses (whose sum is at most 1), the signed agreement contribution of short leaves is at most $2^{(T-q)/2}$. The long leaves contribute at most their probability, which is at most $\mathbb E[C]/(T+1)$. Therefore the overall correctness probability $P_{\rm ok}$ obeys
$$
2P_{\rm ok}-1\le2^{(T-q)/2}+\frac{\mathbb E[C]}{T+1}.
\tag{Cost}
$$
This is valid also when the protocol incurs huge communication on a small event. Fixing network coins and applying (Cost) to the resulting exact deterministic simulation, then averaging over the independent tapes, preserves this inequality. No independence of the *network's own table fibers* is asserted. No fixed-depth two-party lower bound, no zero-error-only theorem, and no theorem from Wang is used.

Since correctness is $>2/3$ on each original input and thus on the hard product prior, taking $T=q-8$ for $q\ge16$ and substituting (Sim) yields
$$
\boxed{8RL\ge(q-7)(1-2\varepsilon-1/16)
>\frac{13}{48}(q-7),\qquad q=\lfloor k/4\rfloor\ge16.} \tag{RT}
$$
The weak inequality accommodates the exact stated per-input error bound; the strict final inequality follows from $\varepsilon<1/3$. For example, at $k=\lfloor n/4\rfloor$ and $n\ge256$, $q=\lfloor n/16\rfloor\ge n/32$ and $q-7\ge q/2$, so
$$
L>\frac{13 n}{24576R}.
$$
For $H=m=1,p=4$, $R=64$, the explicit coefficient is $13/1572864$. It is a lower-bound constant, not a claimed tight empirical threshold. For $16\le n<256$, at least one layer is necessary by the output range (see Phase 1), which stitches the order bound uniformly if desired. This proof includes non-query collaboration and works even when every row is in the selected set at every layer. The same proof in the arbitrary-alphabet-map variant yields
$$
2H2^{2mp}\lceil\log_2(s+1)\rceil L\ge(q-7)(1-2\varepsilon-1/16),
$$
by the histogram simulation. Even that variant excludes a polylogarithmic-depth or square-root-depth shortcut at full cache for fixed $b$.

### 3.3 Independent checks on what was actually improved

At fixed $b$ (so $R\le b2^b$ is constant), combine (RT) in the dense regime with Phase 2's proved $\Omega(\lceil k/s\rceil B)$ for query-only B (which disclosed projected K/V and had no order restriction). Phase 2 is a self-contained earlier proof in this repository; no external lower bound has been substituted for the response-table argument. We obtain the following order bounds under arithmetic rounding:

| Dense cache regime, $k=\lfloor n/4\rfloor$ | Lower | Deterministic upper | Verdict |
|---|---:|---:|---|
| $s=1$ | $\Omega(n\log n)$ | $O(n\log n)$ | Phase 2 matching |
| $s=2$ or any bounded $s$ | $\Omega(n\log n)$ | $O(n\log n)$ | Matching even with all-token collaboration |
| $1\ll s\ll\log n$ | $\Omega(n\log n/s)$ | $O(n\log n)$ | Possible factor-$s$ gap |
| $s\gtrsim\log n$, including $\lfloor\sqrt n\rfloor$ | $\Omega(n)$ | $O(n\log n)$ | New lower, logarithmic gap |
| $s=n$ (full set mandatory as well as budget) | $\Omega(n)$ | $O(n\log n)$ | New lower, logarithmic gap |

For arbitrary $n,k,s,H,m,p$ in the Phase 2 range the extra bound is proportional to $k/R$ once $k\ge64$, not a universal bound independent of head precision. At fixed $b$ it eliminates the proposed $O((n/s)\operatorname{polylog} n)$ depth on polynomially growing $s$, including $O(\sqrt n\log n)$ at $s=n$ or $s\asymp\sqrt n$. The result is not a proof that decreasing $s$ never matters; the bounded-$s$ lower is stronger by a logarithm. In contrast, the charged controller's Phase 2 optimum is $\Theta(n/s+B)$ for fixed $b,c\ge1$ in the same dense regime. In particular at $s=n$ the repaired Model R separation B versus C is now at least $\Omega(n/\log n)$ in depth ratio (linear lower for B versus logarithmic upper for C). This comparison does not permit the extra controller to leak information directly into the query output.

## 4. Exact remaining barrier and verdict

The new mechanism avoids rather than assumes the missing row factorization: an expected-cost, product-prior comparison refinement explicitly pays for joint softmax and all local-state cooperation, and the four-lane embedding plus signed rectangles translates the cost into depth. The comparison lemma is elementary distributional communication, not a new general greater-than worst-case theorem. The primary-source scope remains [Wang v1](https://arxiv.org/html/2604.17935v1); the unrestricted two-party pointer-chasing setting of [Fischer–Oshman–Rosen–Roth, arXiv:2508.19158](https://arxiv.org/abs/2508.19158) is a different model. Their paper's reported dense-scale lower is linear, but no result from it is used. Nor is the two-round graph connectivity lower of [ITCS 2026](https://drops.dagstuhl.de/storage/00lipics/lipics-vol362-itcs2026/html/LIPIcs.ITCS.2026.110/LIPIcs.ITCS.2026.110.html) imported: our comparison simulator allows unlimited rounds. The proof derives the cost directly, not via a transplanted literature theorem. No priority claim is made for elementary orthogonality or median comparison.

Three tempting claims have been separated:

* A finite response table constrains all-token communication. It does **not** make its fibers row rectangles; §1.3 gives a literal full-cache counterexample. Nor is the bit cap alone a lower bound: an abstract centralized oracle allowed to choose arbitrary tables from the full permutation could simply broadcast successive $b$-bit slices of the endpoint through every table entry in $B$ rounds. That is not legal softmax. Thus the additive comparison structure in (Sim), not the raw capacity number alone, is essential.
* A collectively materialized squared-pointer array has $\Omega(n\log n)$ bits of incompressible broadcast information at fixed $b$. It is **not** a necessary intermediate result for a single endpoint. In fact on the family in §1.2 the endpoint of the original walk can be computed without outputting that array; one must not transfer its lower bound without a reduction.
* A product-prior communication lower for an embedded binary inner product gives a genuine $\Omega(n)$ single-endpoint barrier. It cannot itself supply the missing logarithm: the embedded input has only $2q=O(n)$ private bits, and sending both inputs is already an exact $O(n)$-bit protocol. Increasing the number of constant-lane gadgets without increasing the number of rows does not change this fact. The two-party comparator reduction is one-way (network to communication); no efficient reverse implementation is established.

Thus the unresolved question has been narrowed to whether **joint rounded aggregate response tables** permit an $o(n\log n)$ *single-endpoint* algorithm between the linear barrier and the singleton serial upper for growing $s$, or whether a sharper dense single-output lower holds. Candidates must either avoid materializing arbitrary all-token successor words, or prove that sufficiently hard single-endpoint inputs force the equivalent information. A mere entropy bound on the final answer, a row-local determinant argument with a falsely cheap transcript, or an external few-round pointer-chasing lower does not settle it. This is not a proof of impossibility of every $O(n)$ algorithm. We found neither such an algorithm nor a matching $\Omega(n\log n)$ proof for growing cache. Consequently there is no justified new precise accuracy threshold for an untested trained model, and no experimental prediction is fabricated.

**Final verdict: RESPONSE-TABLE LOWER BOUND PROVED.** The growing-cache dense gap improves from a factor $s$ to at most a factor $\min(s,\log n)$ in order at fixed $b$, and the extreme full-cache narrow-head case has a rigorous linear barrier. Phase 2's full-controller refutation and query-only product conjecture lower remain intact; exact query-only dense optima for growing $s$ are explicitly open. A later paper may accurately present the proved theorems and this remaining gap, not claim full optimality. No Study VI, PDF, or root README edits.

Reproduce the finite certificates with `python3 check_phase3.py`. It checks the full-set threshold construction on explicit permutation instances, the global nonrectangle, the independent-input lane gadget and orthogonality, the exact median recursion (including skew distributions and ties), adaptive rectangle refinement on product inputs, two actual nonuniform-key multi-token layers with all 16 query entries and rigorous exponential enclosures, and the squared-pointer count on small permutation families. The analytic proofs, not the finite checks, establish the asymptotic bounds.
