# Addressing Order, Phase 30 — horizontal chunk-count and tail-latency law

**Regime and verdict: MATCHED CHUNK-SIZE C LAW / MULTI-CHUNK WALL + SHARPER ESCAPE for the public sparse/rounded-copy LastKV interface; qualified hybrid extension.** Let \(T=2^m,m\ge16,1\le M\le m^3\), independent permutation axes, shared or axis-specific binary payloads, \(C=2^c,J=T/C\), \(L_{\rm prefill}=L_{\rm dec}=1\), one common \(d_k=2m\) key bank, \(A=100m,p=10m+32,\Delta=T^{-4}\), polylog \(d_v,H_{\rm pre},H_{\rm dec}\), strict \(d_vp/(Mm)\to\infty\), per-input/query error \(\varepsilon<1/10\), unrestricted receiving rank. Within chunks attention reads raw current positions, committed earlier chunks and the preceding seam, all writes commit only at chunk end. Theorem A (§2) constructs a mixed-radix horizontal directory with \(R=2^{\lfloor\log_2m\rfloor}\), \(q=\lceil(m-3)/\log_2R\rceil\), public positional common keys, \(H_{\rm pre}\le Rq,\ d_v\le5m^5\), small ReLU bit writer, error ≤1/64, both-stage rounded or exact. Entire first half indexed with **four receiving heads** at \(J=2^{\lceil\log_2(16q)\rceil}=\Theta(m/\log m)\), i.e. \(C=\Theta(T\log m/m)\), \(m\ge96\). More generally ready prefix leaves tail at most \(2qC+3R\); full-context direct tail cover succeeds for every polylog C with corresponding polylog head budgets (in particular Phase 15's \(C=\Theta(m^6)\)). Seam dependence is removed by an explicit two-chunk service gap. Theorem B (§3–5) proves a quantitative tail-delay wall on any fully promised target chunk with \(\ell\) subsequent commits, in the matched public reference-envelope model (arbitrary nonlinear writes within those references). Backward ancestry \(G=F^{\ell+1}\), not worst-case forward fan-out; lower bound (11) for all-polylog-H finite-basis/score-level rounded or exact arbitrary readout (including payload-dependent keys per Phase 29), and (13) for exact constant-depth ReLU receiving with payload-independent archive keys or one payload-dependent head. At position keys or growing M with own-record keys these yield \(C\le\mathrm{poly}(m)(\ell+1)^2F^{3(\ell+1)}\) for pure copy. Consequently full-context C must be polylog (and every polylog size is achievable with suitable polylog resource exponents), promised prefix \([0,T-C)\) also fails for superpolylog C, while first-half promised prefix requires \(J=\Omega(m/\log m)\) and Theorem A matches order. General content keys carry the displayed influence-dependent mark penalty; no unrestricted small-J claim for them. Theorem C (§4) extends to arbitrary Phase 20 raw lattice probes in a frozen final chunk and to recurrent hybrid copy+state probes with a bounded public catalogue of archive-dependent state summaries, using exact interactive transcript rectangle fibers and complementary coupling. Arbitrarily many distinct archive-dependent endpoints or content-adaptive unbounded reference envelopes remain open. Explicit sufficient examples at \(m\ge4096\) rounded / \(m\ge32768\) exact ReLU (balanced last chunk, position/own-record keys), and first-half few-chunk wall at \(m\ge16384\) under displayed ceilings; enormous, not practical thresholds. No dither, margin, approximate rank reduction or within-chunk post-commit read. No claim about full-context average error <1/10 when final chunk is a vanishing fraction, exact optimum polynomial exponent with fixed head ceilings, unrestricted dense prefill, or a new Study.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first audit: which way does the dependency DAG point?

### 1.1 Fan-in is not a bound on forward influence

A single row of chunk 2 can copy F earlier records; every other row of chunk 2 can copy the **same** first-row record. Even with one reference per receiver, a fixed source may influence C later rows, not \(F^J=1\). Counting the own record as a reference gives F=2, still C can far exceed \(2^J\) at J=2. With more chunks a broadcast can influence all later rows. On the other hand, if each row has at most F input references, each committed reference can bring at most the previous layer's F-fold ancestors. Thus \(F^j\) bounds **backward ancestry**, not maximum forward outdegree. The corresponding total incidence across all receiving rows is bounded by the sum of those backward sizes, giving useful average, pruning and conflict coloring. We use this correct direction in §3. The test script includes both a broadcast and an actual F-ary ancestry tree with exact union-of-leaves size.

Another subtlety: a single-layer chunk can read an earlier raw record inside itself, but not that record's newly written archive. A purported within-chunk butterfly that reads earlier writers in the same chunk is an invalid extra horizontal round. A seam reading of a preceding raw record must also be counted; retaining the own raw source in every ancestry set accounts for it. Our positive schedule skips all seams entirely.

### 1.2 Frozen last chunk, not a frozen future archive

Freeze all raw records before chunk J. By induction over actual chunk commits, **every earlier raw and committed entry** is fixed independently of the remaining permutation and payloads in chunk J. The preceding seam's two entries are fixed as well; its ordinary learned coefficient is fixed given parameters/seed. If a local coefficient is computed from allowed local references, it is a function of those same data, not a channel supplying another current record. In the last chunk, an entire earlier bank is fixed, but a query to that bank can depend on the receiver's local raw tuple: we never drop a locally varying side-bank response merely because the bank is fixed. Current-chunk prefill uses exclusively raw rows, so final-chunk causal writes have one round of dependency. The final decoder may still read ALL T rows, including the fixed earlier archived bank and its actual denominator contributions. All of this is compatible with phase 29's additive augmentation or exact score comparisons.

For a target from a previous chunk k, freeze **all other RAW records** (including later chunks), not their later committed entries. Those entries can depend transitively on data in chunk k. Freezing those entries or their state summaries without an independent-orientation argument is incorrect. The test script exhibits this difference on small exact causal systems, including half-blends across a seam.

### 1.3 Why a final tail matters even with many total chunks

For promise \([0,T-C)\), the latest promised chunk is \(J-1\), so the available number of subsequent commits is **one**, not J. Any bound that uses total depth J for every target misses this hard case. Likewise a first-half promise has latest promised block \(J/2\) (J is a power of two), so its useful available future depth is \(J/2\). A full-context promise has latest promised block J with zero subsequent commits. These facts motivate the tail-dependent lower law rather than a blanket J-only bound.

At a tiny J=2 instance, a direct suffix directory DOES work if each second-half writer can read C first-half raw records; the small script tests this. This does not scale at fixed polylog F when C=T/2. The lower proof tests F explicitly, and does not claim every finite two-chunk network fails. Conversely Phase 15 A' already has a service delay of \(mC\), so its binary construction can be retuned to \(J=\Theta(m)\) for a constant-fraction prefix, without choosing balanced C. A true mixed-radix generalization with larger-but-polylog fan-in improves the depth order and gives a sharper four-page first-half escape next.

## 2. Theorem A — mixed-radix horizontal service with arbitrary seam blend

### 2.1 Resources, code and page semantics

Set \(r_b=\lfloor\log_2 m\rfloor,\ R=2^{r_b}\) and \(q=\lceil(m-3)/r_b\rceil\) logical levels for \(m\ge96\). Logical lengths
\[
 B_l=2^{\min((l+1)r_b,m-3)},\quad l=0,\ldots,q-1;\qquad
 b=B_0=R,\quad B_{q-1}=T/8.
\]
Every ratio \(R_l=B_l/B_{l-1}\) is an integer power of two in [2,R]; the last may be shortened. This is a mixed-radix grid, not an assumption these logical intervals align to physical chunks. Every length divides T. For each aligned interval \(I=[u,u+B_l)\), assign one page per hash bucket \(v=0,\ldots,B_l-1\) to a service row specified below. A page is a capped list of actual tuples \((j,a_s^{(j)},y_s^{(j)})\) from I with hash low \(\log_2 B_l\) bits equal v. Packet width \(w=m+\lceil\log_2 M\rceil+2\le2m\) (axis, label, payload, valid). Use one raw field carrying all M local labels and payloads, \(M(m+1)\) bits, and one page field of \(K w\) bits per level in the shared value bank. Fields zero when no job, original raw field retained exactly.

Choose public 3-wise independent binary affine hash \(h:\mathbb F_2^{m+\lceil\log_2 M\rceil}\to\mathbb F_2^m\). For distinct three inputs, their two difference vectors are independent over \(\mathbb F_2\), giving uniform independent outputs by random matrix and offset. Put
\[
 K=M+1+\lceil\sqrt{64 M q}\rceil.
\]
For a fixed input and query in an interval, conditional on target hash, other labels' membership indicators are pairwise independent with mean \(1/B_l\), hence their count has mean ≤M and variance ≤M. Chebyshev gives overload of its true bucket probability ≤\(1/(64q)\). This holds without assuming a random input permutation; all input labels are distinct query pairs. No simultaneous guarantee of all buckets needed.

For actual attention use Phase 15's public binary linear positional code \(c(t)\in\{-1,1\}^{2m}\) with pairwise Hamming distance \(>2m/16\). To recall construction, uniform binary generator has for each nonzero difference a binomial weight; Markov at 1/16 bounds probability of small weight by \(2^{-2m}(17/16)^{2m}16^{2m/16}<2^{-5(2m)/8}\), using \((17/16)^8<2\). Union over \(2^m-1\) differences gives existence, fix it before input. Both raw and committed keys **equal** this same positional code. Read prescribed present position u with integer query \(\lfloor48\sqrt{2m}\rfloor c(u)\), score within ±96m, match gap >11m. For any legal causal bank containing target, non-target mass ≤\(Te^{-11m}<T^{-10}\) (use \(e>8/3\)). Value coordinates read in [0,1] when they are stored bits, so exact unrounded reads differ from intended bit by ≤\(T^{-10}\), and nearest-\(\Delta\) rounding recovers bit exactly. Also if normalized weights are rounded to \(2^{-8m}\) before exact accumulation, total additional component error ≤\(T2^{-8m}/2\), still \(<\Delta/2\) together with the first error. Bit recovery by \(2[x-1/4]_+-2[x-3/4]_+\) is exact even if unrounded. Scores have at most \(2m+1\) levels per head on the entire key bank; this matches Phase 29's finite-basis/score-level arithmetic subclass. Quantization of exponents after subtracting the actual largest score (when intended target present) to grid \(2^{-8m}\) gives exact target exponent 1 and all others 0. Thus both ordinary rounded and these finite-word variants qualify. Even deterministic termwise product rounding to Δ on the bit-valued channels preserves each copy: the matching term rounds to its bit, each other term rounds to zero; with post-normalized 2^-8m rounding the same strict inequalities hold. Exact accumulation of these grid terms suffices. This fits Phase 29's finite value-alphabet class. We do not need to grant independent key slices to different heads.

### 2.2 The exact delayed service schedule

For every aligned interval length \(B_l\), page/bucket v is written at position
\[
 t(I,v)=u+D_l+v,\qquad D_l=2B_l+2(l+1)C.                  \tag{1}
\]
If the row is beyond T, that job is not performed. At any one physical row and given level there's at most one job: service windows are shifted intervals of length \(B_l\), disjoint at that level. A base worker reads all b raw source fields (raw fields of committed entries are preserved exactly). The last such source is \(u+b-1\); the first service row exceeds it by \(b+2C+1>2C\).

At a higher level parent interval has \(R_l\) children of length \(B_{l-1}\), starts \(u+iB_{l-1}\). For parent bucket v gather child page \(v\bmod B_{l-1}\) from each child. The latest possible child service row is \(u+B_l+D_{l-1}-1\). Subtract from parent's first service:
\[
 D_l-B_l-D_{l-1}+1
 =B_l-2B_{l-1}+2C+1\ \ge\ 2C+1.                         \tag{2}
\]
For equal physical chunks, a position gap ≥2C places child in a chunk at least two earlier, regardless of the within-chunk offsets. Therefore NO read of a just-written row in the same chunk or even a seam-blended preceding chunk is used by a directory job. This is true if logical intervals cross arbitrary actual chunk boundaries. Any fixed/learned seam coefficient is immaterial. Future writer can gather exactly the child's already committed page bits; no need to recover an erased page from a zero blend.

Filter child entries by additional hash bits for the parent's bucket, then copy the first K valid matches in a public deterministic order, padding zeros. A page can lose entries, never invent them. If a fixed target exists in source I and none of its actual buckets along its ancestor path overflow, induction from the base shows it appears at every ready parent. Union over at most q levels gives per-input/query failure ≤1/64. This is the mixed-radix counterpart of Phase 15, not extra vertical layers. No complete prefix analog decoding is used.

### 2.3 Small ReLU writer and exact resource counts

At most b base copies plus \(R_l\) child reads for one job at each retained higher level: \(H_{\rm pre}\le b+(q-1)R\le Rq\le m^2\). Unused heads may read current raw row. Candidate count at a row \(N_*\le bM+(q-1)R K\). Phase 15's explicit six-affine-layer ReLU bit circuit works verbatim with this candidate list; for completeness:
1. Recover bits, including valid flags (base raw entries use public axis ID).
2. Compute binary affine hash via parity of integer input-bit sums, spline \(S+2\sum_{v=1}^{n-1}(-1)^v[S-v]_+\) on integer S. Each hash-coordinate ≤2m input bits.
3. Membership AND on valid and equality of required hash bits: \([1-\sum \mathrm{mismatch}-(1-\mathrm{valid})]_+\).
4. Count prefix ranks \(r_i=\sum_{j\le i}f_j\) of members; test rank k with \([r_i-k+1]_+-2[r_i-k]_++[r_i-k-1]_+\).
5. Gate each bit by membership and rank (sum of three bits minus two, ReLU).
6. Sum singleton gated fields at each slot; carry own raw bits and fixed code, zero unused fields.

Conservative width \(64[H_{\rm pre}d_v+N_*(m^2+K(w+1)+w)+d_v]\) suffices as in Phase 15; all gains/counters polynomial in m, ordinary p-bit range and grid operation on rounded reads. For \(m\ge96,M\le m^3\), \(K\le2m^3,\ w\le2m,\ q\le m,\ d_v=M(m+1)+q K w\le5m^5\) (use \(q\le m/2\) for generous slack). Thus strict surplus holds even for fixed M. Width O(polylog T) does not require \(d_v=o(J)\); such an extra requirement would contradict growing M at \(J=O(m/\log m)\) by itself. The question decouples the chunk count from value width.

### 2.4 FIRST HALF with just four receiving heads at \(J=\Theta(m/\log m)\)

Take
\[
 J=2^{\lceil\log_2(16q)\rceil},\qquad C=T/J.                \tag{3}
\]
This is an attainable power-of-two J, \(16q\le J<32q\), \(C\) huge, not C=1. At \(m\ge96\) \(T\) greatly exceeds J. Four length-\(T/8\) roots partition \([0,T/2)\). For the final row of any of their service windows (exclusive end),
\[
 u+D_{q-1}+B_{q-1}
 =u+B_{q-1}+2B_{q-1}+2qC
 \le T/2+T/4+T/8=7T/8.
\]
All needed child pages are earlier by (2); all four roots ready. Given late query \((j,u)\), take its public hash bucket modulo \(T/8\), read one page in each root via four parallel heads on the **same** frozen position-key bank. Each carries a list of up to K entries. Compare query bits and valid bit, score signed payload only on exact equality; one true matching entry on successful target path, no false entries on any path. Formula for matching \(f\) as above, followed by \(2[f+y-1]_+-f\) on recovered bits and sum/threshold, suffices depth ≤4. No adaptivity or extra token. This proves per-input error ≤1/64 for every target in the first half (no promise on the other half), in both exact and rounded arithmetic.

Consequently \(J=\Theta(m/\log m)\) and \(C=\Theta(T\log m/m)\) suffice, exponentially larger C than the earlier balanced \(\sqrt T\) escape, and only constant receiving heads for this prefix. For any power-of-two \(J\ge16q\) the same four-root result holds, so asymptotic \(J\) of order m also succeeds (e.g. J≥m for sufficiently large m). This is a genuine change of horizontal service depth versus the binary scheme, not merely changing the logical packet size.

### 2.5 General tail and full-context upper bound

For any physical C, define shortened horizon \(T'=T-2qC\), and for \(T'\ge3b\) the b-aligned prefix
\[
 P=b\left\lfloor (T'-2b)/b\right\rfloor.
\]
Every aligned interval in \([0,P)\) of any logical size B that also satisfies \(u+3B\le T'\) has all its pages ready: actual service end ≤\(T'+2qC=T\). Every base b-interval in that prefix is ready. Take maximal (under inclusion) such aligned ready intervals inside the prefix. Nested radix tree ensures they partition \([0,P)\). Top level contributes at most 8. For a maximal child interval of length B at any lower level, its parent length \(B'=R_lB\) intersects the prefix but fails containment or readiness. Its start lies in \((P-3B',P)\): if fails containment, end>P; if fails readiness, start+3B'>T'≥P. At most four aligned parent starts per level satisfy this, hence at most \(4R\) children per level. Thus at most \(8+4R(q-1)\) page heads decode all promised queries in P. The tail length is
\[
 T-P\le2qC+3b.                                            \tag{4}
\]
The page heads and membership decoder use only public query and position/seed. For \(C\) a fixed polylog power of m (and hence \(T'\ge3b\) eventually), add direct raw heads for **all** remaining tail positions. Earlier raw fields identical to originals, so this is full-context per-input retrieval with
\[
 H_{\rm dec}\le8+4R(q-1)+2qC+3b.
\]
In particular \(C=2^{\lceil\log_2(m^6)\rceil}\le2m^6\) yields \(H_{\rm dec}<8m^7\) from m≥96; \(T/2>4m^7+3m\), true at threshold and monotone. For arbitrary fixed polylog exponents head caps can be increased correspondingly; no assertion of optimal fixed polynomial degree. For \(C=T^\alpha,\alpha\in(0,1)\) when admissible powers of two, \(O(C m/\log m)\) uncovered tail is o(T); this improves the prior \(mC+2b\) tail order by log m (at the cost of larger polylog fan-in than binary). The upper law does not promise every query whose target is as late as \(T-C\) when C is superpolylog. That target-lag distinction is essential below.

## 3. Theorem B setup — tail-dependent exact copy-DAG envelope

Fix a fully promised target chunk index k (latest fully covered chunk is strongest), and write \(\ell=J-k\) for the number of subsequent physical chunks, including \(\ell=0\) for full-context last chunk. Use the **public exact reference-envelope** model of Phases 15/20: each writer has at most F prescribed references including its own raw record and any listed state endpoint; sets depend on position/independent seed, not labels/payloads. It may apply arbitrary nonlinear functions of these references or choose adaptively within the same envelope. A genuine raw softmax that is rounded to exact point-copy qualifies by the physical margin above; a dense unrounded head is not declared sparse merely because its biggest weight is near one. If content-based selection can choose arbitrary positions not in any polylog public envelope this bound does not apply; this is the matched functional restriction. All blends fixed/trainable parameters or local functions within specified references; no outside global side channel. Let F≥2 by padding unused references.

Freeze all raw records outside target chunk. Earlier commits and their seam already fixed by causality, later raw inputs frozen but their writes can propagate target information. For pure copy let raw groups be individual positions in the chunk (b=1). For hybrid probes use contiguous analysis blocks of b, a power of two dividing C, and initially preserve raw lattice increments (see §4). For fixed seed, define backward group sets \(D_t\) ignoring the already fixed earlier data and treating any archive-dependent global summary as a public transcript constant (for pure copy there are none). In target chunk each writer references at most F raw positions/inside-block state endpoints, each meeting at most one group once raw increments are fixed. Its own position included in envelope. A later writer can reference earlier committed rows or their raw/seam alternatives; their group sets already include their own raw position if in target. Current-chunk raw values of later chunks are frozen. Therefore each later layer obeys exactly the induction
\[
 |D_t|\le F^{j+1}\quad\text{for } t\in B_{k+j},\qquad
 G_{\rm anc}=F^{\ell+1}.                                  \tag{5}
\]
Users may retain a smaller actual bound, but (5) suffices. No post-output edge inside a chunk. For earlier-dependent state probes with bounded summary catalogue, \(\ell+1\) levels refer only to the copy/partial-raw-state graph with the global summaries fixed; proof of legitimate exact fixing in §4.

For each of the \(C/b\) original groups g let \(I_g=\{t:g\in D_t\}\) across all \((\ell+1)C\) potentially affected rows. Thus
\[
 \sum_g |I_g|\le(\ell+1)C G_{\rm anc}.
\]
Discard groups with \(|I_g|>8(\ell+1)bG_{\rm anc}\) (fewer than one eighth). Conflict graph among remaining groups (join if their influence sets intersect) has max degree at most \(8(\ell+1)bG_{\rm anc}(G_{\rm anc}-1)\), since per output row at most \(G_{\rm anc}-1\) other ancestors. Greedy color with
\[
 R_*=8(\ell+1)bG_{\rm anc},\quad
 q_0=1+8(\ell+1)bG_{\rm anc}(G_{\rm anc}-1)
 \le16(\ell+1)bG_{\rm anc}^2,\quad
 n_{\min}=\frac C{8bq_0}.                                 \tag{6}
\]
Every surviving class has disjoint influence sets; discard classes with size \(<C/(8bq_0)\). Eligible target mass at least 3/4; we conservatively use 5/8 throughout to match previous constants. Initial selection is seed-weighted by eligible fraction, then class by number of groups, then freeze all remaining outside records, including the nonselected blocks within target chunk. For fixed seed/class, the label distribution on the active groups is independent residual permutation axes; each axis is uniform without replacement on its missing set of nb labels. This is BEFORE any transcript or key marks. Original uniform query conditional on target chunk is equivalent to uniform target slot in C and axis. No error loss for conditioning on target chunk (independent of seed given input), and eligibility conditioning increases mean error at most 8/5. This applies also if one assumes only mean error <1/10 in that target-chunk experiment instead of per-input accuracy. It does not condition on the actual archive or payload.

If C smaller than chosen analysis block b, it is already bounded by that b. If n_min<128 or an allocation floor fails, the lower formulas below become trivial inequalities bounding C by the corresponding resource product. No silent asymptotic assumption on large active sample.

For pure copy, after freezing outside records and choosing a class, every final row is a function of at most one active raw group's own label tuple and sign. This is exact for arbitrary nonlinear writes, even with changing intermediate archived keys and arbitrary seam blend of that row's raw and committed fields: both field ancestries were included. Thus all Phase 20/29 arguments apply with newly computed \(R_*,q_0,n_{\min}\), not with F as if there were only one commit. For hybrid it is necessary to justify the same one-orientation dependence even of each actual state query, which is the subject of the next section.

## 4. Theorem C — recurrent hybrid state probes via local transcript rectangles

### 4.1 Nontrivial state-probe obstruction

Preserving raw-block sums alone does not preserve future sums of committed nonlinear writes. Example: two disjoint raw pairs each have payload alternatives (1,0)/(0,1), both raw sums one. In target chunk let an archive row in each pair copy just the first coordinate. Their committed sum is now \(\omega_1+\omega_2\) in binary orientation units, variable even though both raw increment fibers preserved. A later state probe of this exact aggregate followed by e.g. squaring has nonzero mixed difference across the two groups. Tagging every archive-dependent state probe with an ancestry bound F as if it were a single copy would falsely discard that interaction. The small script explicitly verifies it. Thus graph coloring of only raw state contributions is insufficient for unrestricted multi-chunk hybrid.

### 4.2 Exact hybrid scope and a new transcript mechanism

Raw-only lattice prefix-state queries use the Phase 20 public r-stack of additive finite-word contributions; an endpoint inside an active contiguous block can depend on that block, and all completed raw blocks will have preserved increments. Earlier state probes of already committed archive entries (including seam-blended contributions) need an additional mechanism. We analyze the following precise class: after fixing the target chunk, there are at most E distinct public **archive-dependent additive summary requests** over earlier committed banks with potential influence from target records, judged from the fixed envelope rather than actual label-dependent execution. Use a uniform public upper bound E for selecting b. Each is a finite vector sum over specified past rows, of integer-lattice contributions with bounded word lengths (e.g. the prefix state \(\sum_{s\le e} b_s\otimes V_s^{\rm visible}\) plus analogous key coordinates if used). All requested types, endpoints/row sets, and chronology fixed independently of input; repeated requests may share one summary. Requests precede the writes in their receiving chunk (all source archived rows already committed); any current raw suffix part can be evaluated from raw state handling. State coordinate count per request ≤\(r(d_v+d_k)\), common lattice per coordinate and entry/coefficient word bounds p,p_b as in Phase 20 (if using seam blend in an exact lattice probe, require actual lattice contributions or separate finite component sums with known blend factors). Merely finite real-valued sums with no finite common lattice are not in this scope.

Every archive-dependent summary is treated as an external transcript scalar/vector in the graph (5); all other dependencies counted, including own raw, local partial raw states, and committed copy/seam references. This class includes **all** Phase 20 raw-state probes at \(J=1\), **arbitrary raw-state and earlier fixed archived-state endpoints for the last chunk** (E=0), and across many chunks e.g. a common prefix summary at each chunk boundary, or a polylog public catalogue of earlier archive-state endpoints/types. If E scales T because every writer probes a different earlier archive position, the new bound may be vacuous. We explicitly do not pretend that E≤F; per-row F is not a bound on distinct shared global summaries. The following transcript proof works with arbitrary nonlinear finite-word writes and arbitrary interaction between summaries across time within this E budget.

Let
\[
 W_s=r(d_v+d_k)(p+p_b+m+4),\quad B_{\rm msg}=(E+1)W_s.       \tag{7}
\]
Use an analysis block length b, power of two, \(b\ge2^{16} B_{\rm msg}\), dividing C; if no state, b=1 and B_msg=0. \(W_s\) generously bounds the bits needed for a single active group's contribution to one finite state vector: sum over at most T bounded lattice terms, per coordinate integer magnitude ≤\(T2^{p+p_b}\) up to signed slack (also accounts for b raw increments). If an actual implementation has other finite contribution coordinates, take its actual uniform bit bound in (7). At m≥2048 with \(r\le m^2,p_b\le p,d_v\le5m^5\), \(W_s<2^8m^8\), so one may choose \(b\le2^{25}(E+1)m^8\) by taking next power of two of \(2^{24}(E+1)m^8\), if C large enough. This is polynomial if E is. If C smaller, C already has that polynomial bound. Use graph, class choice and outside freezing of §3 with this b, which is positional and input independent.

### 4.3 Causal transcript rectangle and entropy lemma

Fix labels of all active blocks temporarily, outside records and seed. Initially sample independent fair b-bit payload vectors \(z_g\) for each active group g. There is a deterministic interactive protocol producing actual state summaries with **per-group messages** as follows.

1. Each active block sends its exact raw lattice increment. All raw-state endpoints not in an active interior now known, partial endpoints inside active group use local input. For every group, this is one vector message of ≤W_s bits.
2. Compute earlier fixed archive rows, and target- and later-chunk rows in chronological commit order. For each archive-dependent summary request, suppose prior messages fixed. Given those, graph disjointness after coloring implies each committed row in the request depends on at most one active group (the only surviving ancestry in (5)). Rows in no active cluster are known from outside raw data and earlier summaries. A group's contribution to this sum is a deterministic function of its own entire local tuple \(A_g,z_g\), previously fixed summaries and outside records. If using the seam, use the same known raw/committed data functions. Send that per-group contribution as one message of ≤W_s bits; sum together with known outside contributions to obtain the actual requested state. Messages for a common request may be ordered arbitrarily, each a function of its own local data and prior transcript. Continue before committing the chunk.

Let \(\tau\) be the FULL transcript of individual group messages, not merely aggregate summaries. It is query-independent. It has ≤\(n B_{\rm msg}\) bits and each group sends ≤B_msg. Every actual full transcript fiber, at fixed labels, is a rectangle \(\prod_g \mathcal F_g(\tau)\) in the initial independent bit blocks: fixing each preceding message, the next message restricts only the sender's local input via its deterministic local function. Inductively the fibers after each message are products; conversely any product choices satisfying all the local message constraints reproduce that transcript by induction and hence all actual state summaries. In particular conditional on transcript, with labels fixed, the original group bits are independent uniform on their local fibers. This is **not** a claim that labels remain uniform after observing the transcript.

For each group define entropy deficit \(D_g(\tau)=b-\log_2|\mathcal F_g(\tau)|\). Then, averaging over initial independent payloads at fixed labels,
\[
 \mathbb E_\tau D_g
 =I(z_g;\tau\mid\text{labels, public})
 \le B_{\rm msg}.                                         \tag{8}
\]
Proof by the information chain rule over messages: conditional on every preceding transcript the original group inputs are independent by the rectangle property. A message from any other group is a deterministic function of their own input and fixed history, conditionally independent of \(z_g\). Its conditional mutual information contribution is zero. A message from g reduces entropy by at most its word length, all such lengths ≤B_msg. This bound would not be true from a generic global conditioning argument; it uses causal local senders and exact transcript.

Now draw two alternatives of each group inside \(\mathcal F_g(\tau)\) with correct uniform marginals via complementary coupling: for a cube fiber with entropy deficit D, sequentially couple its uniform draw to a uniform b-cube with expected mismatch ≤\(\sqrt{bD\ln2/2}\), by binary entropy curvature and Cauchy–Schwarz (derive by summing the conditional maximal matching errors). Couple the two extensions from a uniform cube and its complement. Their expected Hamming disagreement at least \(b-\sqrt{2bD\ln2}\). Averaging (8) by Jensen gives fraction disagreement \(> .99\) for chosen b. Draw endpoints independently across groups conditional on labels+transcript, then independent fair orientations. By the rectangle property **every** choice of endpoints reproduces the exact same transcript and all summaries. The resulting actual payload bank has the original independent-fair marginal conditional on labels after averaging τ; so the original error guarantee applies to both alternative orientation worlds. All state and copy interactions are now genuinely fixed or within disjoint influence clusters, not approximated.

A critical local-reconstruction detail for Phase 29: endpoint data are NOT assumed independent across groups conditional only on labels after this adaptive transcript. Instead define \(X_g\) to contain the local label tuple, its original independent uniform payload bits used to generate τ, and a fresh independent random tape for the local coupling. This is the unmarked local law. Fixing \(\tau\), local constraints/functions and fiber \(\mathcal F_g(\tau)\) are determined by \(X_g\)'s local labels, public frozen outside records and transcript (the local simulation only uses those data). The tape can sample the exact pair, e.g. by finite probability-table enumeration of this fiber conditional on that data. Therefore both actual endpoints and induced writer values are reconstructible from \((\tau,X_g)\), not from independent residual permutations conditioned on τ. Mark τ globally (≤\(n B_{\rm msg}\) bits), and both possible keys of each affected archive row when needed (see §5). Keys may be arbitrary local nonlinear computations of payloads/labels through any interacting prior summaries. By construction the mark is pre-orientation and all output pairs reconstruct from J and X_g once the other messages fixed. The unmarked process has residual uniform labels and independent local auxiliary inputs; sequential marked entropy charges J once. This exact interactive-rectangle extension is why the state information budget costs bits **per group** rather than naively trying to preserve only raw sums or conditioning on arbitrary nonproduct aggregate fibers.

## 5. Quantitative lower bounds on C and J

### 5.1 Theorem B1: all-polylog-H integer finite-basis/score-level readouts (Phase 29)

Under pure copy or §4 hybrid reconstruction, write the active group's ordered pair of actual final influenced key/value banks. Mark both key alternatives, cost \(w_{\rm key}=2 R_*d_kp\) per group for general affected keys, \(2b d_kp\) for own-record keys, zero for position-only keys. Include transcript cost \(B_{\rm msg}\) if present. Put
\[
 w_*=B_{\rm msg}+w_{\rm key},\quad
 \beta=w_* /(Mb)+1,\quad C_\beta=2^{9+\lceil8(\beta+1)\rceil}.
\]
Position and own-record keys here mean throughout the **final archive** (own-record keys can be payload-dependent); intermediate committed keys/values may have arbitrary dependencies within envelopes. Earlier frozen raw/archived bank, later unaffected rows and any state constants are known after the transcript mark; even when exact receiving normalization uses them they are offset contributions to the augmented sums. Values and keys of each affected cluster depend only J, local \(X_g\), and its independent orientation. The full dense receiver over all T rows is unrestricted.

Apply Phase 29's augmented numerator/denominator statistic (no H-degree clearing): for every q,h write the actual endpoint unnormalized weights in a known exact real basis of length L with integer coefficients bounded by \(2^{u_w}\), using both marked endpoints. This covers common-denominator rational weights/quantized exponentials with exact normalization and accumulation (L=1), actual irrational score-level alphabet L, and post-normalization weight quantization by level, all including arbitrary full-word Boolean readout. Values grid-integer in Δ units. Augment counts and value sums per score basis as Phase 29; exact quotient parsing is an arbitrary function of these additive integer sums. Each cluster contrast reconstructible from J,X_g, in a known real linear space of dimension \(s_0\le2R_*d_v+1\) because count offsets fixed by key mark and numerator terms linear in two value banks. This holds even for fully payload-dependent keys and H distinct denominators. Earlier freeze does not fix actual normalization; augmentation recovers it exactly. Offset known on a fixed oriented cube for analytic Bayes decoding, no leakage of orientation. Use
\[
 d=H L(d_v+1),\quad p_a=p+u_w+\lceil\log_2(2\min(T,R_*))\rceil+3,\quad
 l_a=p_a+m+3,\quad
 K_a=8[d(p_a+m+4)+\lceil\log_2(MT)\rceil+16].
\]
For termwise product rounding with public finite value alphabet \(J_v\), use score/value-level counts of Phase 29, replacing \(d_v\) in d and s0 by \(d_v J_v\). This is proof-only dimension, not extra physical value width. Order-dependent accumulator rounding remains open. If merely exact true exponent with unrestricted distinct levels, exact basis is not automatic.

Conditional on actual endpoint pairs, mean target discrepancy of true payload endpoints \(>.99\) in hybrid and one in pure. Original predictions correct at averaged error \(<(8/5)\varepsilon\) per orientation world, thus mean target-disagreement-weighted shift-TV of augmented integer sums \(>.99-2(8/5)\varepsilon>.67\), and good-query fraction with TV≥1/4 >.42. The pre-mark local permutation/auxiliary law and finite common mark verified in §§3–4 satisfy **exactly** Phase 24 marked entropy theorem (7), as lifted to payload keys by Phase 29 (5). Recall its proof uses finite-group torus characters for large shift-TV, posterior-energy martingale, synthetic independent conditional samples and local integer pivots, and pays mutual information once via per-slot KL, no conditioned permutation forcing. It requires
\[
 n_{\min}\ \le\ 2^{30} C_\beta(K_a+1)d s_0 l_a^2.           \tag{9}
\]
More precisely use actual n for a fixed public class; if all classes satisfy strict reverse inequality with n_min and uniform upper bounds, average good fraction cannot exceed .42. For n_min<128 the displayed right side is larger than 128, so (9) can still be stated as a resource bound. This is a new application to the causally transitive graph and interactive transcript, not repetition of the J=1 hypothesis.

From (6), \(C\le8bq_0 2^{30}C_\beta(K_a+1)d s_0 l_a^2\). In particular at \(m\ge2048,\ u_w\le512m\), since actual cluster size ≤T, \(p_a\le540m,\ l_a\le2^{10}m,\ K_a+1\le2^{14}d m\). Inserting
\(q_0\le16(\ell+1)bG_{\rm anc}^2,\ s_0\le32(\ell+1)bG_{\rm anc}(d_v+1)\)
gives an explicit necessary law:
\[
 \boxed{C\ \le\ 2^{76} C_\beta\, m^3\,H^2 L^2(d_v+1)^3
       (\ell+1)^2 b^3\, F^{3(\ell+1)}.}                   \tag{11}
\]
For value alphabet refinement include \(J_v^3\) on the right, sufficient bound. No receiving-rank factor appears. It quantifies tail latency, not any bound on supremum outdegree. The log of C must be paid by log fan-in growth, transcript block size, head/width polynomials, and explicit mark information.

Own-record/base content keys with \(M\ge m^2\), \(d_kp/M\le24\), \(B_{\rm msg}/(Mb)\le1\), imply \(\beta\le50,\ C_\beta\le2^{417}\). Position keys permit fixed M as well (\(\beta\le2\)). Under ceilings \(F,H,L\le8m^7,d_v\le5m^5\), (11) becomes
\[
 C\le2^{514} m^{46}(\ell+1)^2 b^3 F^{3(\ell+1)} .
\]
If \(J_v\le m\) substitute \(m^{49}\). Pure copy b=1. This holds for arbitrary nonlinear writes and exact or rounded unrestricted decoder in the stated arithmetic, full-rank all polylog heads and two distinct counterfactual key banks. For general affected keys keep \(\beta\le2+16(\ell+1)F^{\ell+1}d_kp/M\), using \(R_*\) from (6). That exponential price can destroy nonvacuity even when F-ancestry is sublinear. In the **final chunk** (\(\ell=0\)) and \(F\le4m,M=m^3\), \(\beta\le1538,C_\beta\le2^{12321}\) as Phase 29. More generally the displayed exact inequality applies whenever key charge permits. No universal content-key lower bound replacing that factor by a constant.

For true-exponential real-to-rounded or exact continuous-score readout with no finite basis, Phase 29's augmented fine-lattice simulator similarly extends: use precisions based on \(\lambda=2^{\lfloor\log_2 C/8\rfloor}\) if its overhead dominates \(O(m+\log s_0)\), or its exact u formula with C replaced by T in the upper error count. Contrasts reconstruct from the same transcript mark. Denominator positive ≥\(T^{-400}\) after scaling, exact ties repaired as Phase 29; apply (9) with fine-word \(p_a'\) rather than p_a if simulator prediction disagreement ≤1/20. If strict reverse inequality holds, a useful strict-cliff/prediction discrepancy must occur >1/20 in eligible experiment. This is ONLY the transferred necessary dichotomy, not treating arbitrary true exponent as finite basis. The main unconditional matched law (11) is for the disclosed finite-basis arithmetic, including actual score-level exponentials of the positive construction.

### 5.2 Theorem B2: exact ReLU final comparisons in the specified key scopes

For parallel **payload-independent** archive keys (position, own-record, or general content with mark cost), or one payload-dependent head, the exact orientation statistics are as in Phase 19: all heads' unnormalized numerator half-contrasts linear in local paired values given the keys, and per-query denominator directions fixed on the orientation cube; in the one-head payload-dependent case clear its single positive denominator through the entire ReLU network by homogeneity (biases multiply Z). Use \(s_0\le2R_*d_v+1\), first-layer auxiliary dimension \(h=H k_1+1\) in the parallel case (one-head h=k1+1), \(w_{\rm key}\) bits for actual key pairs (one bank sufficient for payload-independent). Marked tensor allocation allows local contrast values even if all label-related checkpoint messages correlated, no need local law after mark. For exact final depth \(D_{\rm dec}\le5,k_\nu\le m^{30}\), let \(P_*=\prod(200 l k_\nu)^2\) over l=Ddec−1 hidden layers, \(L_0=(200(\sum k_\nu+1))^2\), \(D_*=2 M b L_0+1\). An affine score embeds with two hinges. Use Phase 19's independent nested reference masks of final decode only and exact clipped small-ball, no freezing writer masks: target flip probability >.67, stability/interval loss ≤.025, good conditional retention mean >.64. Retained mean at least \(n_{\min}/P_*\), middle binomial band and ≥quarter good event probability >1/8 under floor conditions. Its allocation proof (Phase 20 Eq. (6)) gives upper base per selected slot
\[
 \frac{8e(1+L_0)s_0h}{k_*}
    (en_{\rm ret}/k_*)^{1/a}2^{(Mb+w_{\rm key})/a},
 \quad a=\lceil Mb/8\rceil,\quad
 1/k_*\le32D_* P_*/n_{\min},\quad n_{\rm ret}/k_*\le16D_* .
                                                                    \tag{12}
\]
Recall the proof: prune groups with larger-than-target interference using at most Mb L0 edges each, retain independent rich groups, condition on unordered label sets of chosen slots (not marks or their transcript), products of directional coefficients lie in fixed tensor image of dimension (s0 h) raised to selected-slot count, squared norm bounded by (1+L0) per slot times true coordinate, leverage trace counts allocations. This remains valid because each row belongs to at most one orientation cluster; all nonlinear internal writes have already been handled. For hybrid transcript coupling the good-query event averages labels before any marks, which this adversarial-value tensor proof explicitly permits. No query-uniform denominator approximation.

Under \(H\le8m^7,d_v\le5m^5\), \(P_*\le2^{80}m^{240}, h\le2^4m^{37}, L_0\le2^{22}m^{60},D_*\le2^{24}b m^{63}\). With (6), \(s_0\le2^8(\ell+1)bG_{\rm anc}m^5\), the base (12) is at most
\(2^{186}m^{468}(\ell+1)^2 b^5 F^{3(\ell+1)}2^{(Mb+w_{\rm key})/a}/C\).
For own-record at \(M\ge m^2\), both-key mark factor exponent ≤392 (position keys zero mark also cover fixed M). Floors or insufficient n_min/P* give weaker necessary resource inequalities already absorbed by the following generous bound:
\[
 \boxed{C\le2^{600}m^{470}(\ell+1)^2 b^5 F^{3(\ell+1)}} .   \tag{13}
\]
If reverse strict, base <1/16 contradicts good-event probability >1/8. For general keys keep actual mark factor in (12) (e.g. at final chunk F≤4m,M=m³, exponent ≤12296, so replace \(2^{600}\) in (13) by \(2^{12504}\)). No claim for parallel arbitrary payload-dependent true-exp exact ReLU outside Phase 21/29 scopes; their established conditional readout laws can be plugged into the same reconstructed clusters, but (13)'s unconditional scope is as just stated. For all-polylog-H actual finite-basis payload-dependent keys even exact unrestricted ReLU is already covered by B1, stronger than this comparison bound.

## 6. Consequences: sharp order in pure copy, exact limits on tail promises

### 6.1 Full-context per-input guarantee, all physical chunk sizes

Use target chunk J so \(\ell=0\). No varying archive-dependent state probes from earlier chunks exist for this hard restriction (E=0) even if the allowed hybrid uses arbitrary earlier endpoints: simply freeze the past. Pure copy (11) gives \(C\le2^{523}m^{67}\); for termwise product rounded small value alphabet use exponent 70. For raw-lattice hybrid, \(b\le2^{25}m^9\) (conservative Phase 20 choice), so \(C\le2^{598}m^{94}\) (97 with bounded value-level products). If C smaller than b it already satisfies these polynomial bounds. Exact ReLU (13) gives \(C\le2^{609}m^{491}\) pure or \(C\le2^{734}m^{536}\) hybrid. These are conservative not optimal exponents, but establish **no superpolylog chunk** under fixed polylog resource exponents, for position keys or own-record keys at growing M with the respective receiving scope. Conversely Theorem A achieves full context for every polylog C if resource exponents chosen accordingly; at C=Θ(m⁶) it fits the displayed caps. Thus the sharp asymptotic class is polylog C vs genuinely superpolylog \(C=m^{\omega(1)}\), NOT a single exact maximum \(m^6\). There is no maximum polynomial exponent when all polynomial resource exponents may be chosen afresh.

For balanced admissible \(C=2^{\lfloor m/2\rfloor}\), rounded hybrid bound (including value-level products) contradicts success from \(m\ge4096\) since \(m/2-1>598+97\log_2m\); exact ReLU hybrid from \(m\ge32768\) since \(m/2-1>734+536\log_2m\). General affected archive keys with \(F\le4m,M=m^3\) are also excluded at balanced full context: for rounded add \(12321-417=11904\) to constant 598 (threshold \(m\ge32768\)); for exact comparison add 11904 to 734 (threshold \(m\ge65536\)). Other content-key caps retain (11)/(12), not an uncharged conclusion. For arbitrary fixed \(\alpha>0\), admissible \(C=2^{\lfloor\alpha m\rfloor}\) fails when \(\alpha m-1>K+E_0\log_2 m\) for the corresponding explicit constants K,E0 above; e.g. \(m\ge\max(2048,\lceil[2(K+E_0+2)/\alpha]^2\rceil)\) suffices by \(\log_2m\le\sqrt m\) for m≥16. This strictly separates full context at Phase 15 C=Θ(m⁶) versus polynomial-in-T sizes, within identical disclosed key/read arithmetic class. The positive score alphabet satisfies L≤2m+1. A larger proof-only basis L, e.g. the full Phase 29 T^{1/4} allowance, must be charged explicitly in (11); it is not a polylog-L full-context conclusion. It does not say every query fails at those sizes; it says uniform per-input/query guarantee is impossible. Phase 15 A' balanced prefix escapes are wholly consistent.

Average caveat: our proof also prohibits mean error <1/10 **conditional on target chunk** in a uniform permutation/fair-payload hard experiment. Thus unconditional average over all q is lower bounded by at least \((C/T)/10\) from this last chunk alone, which may vanish for balanced C. It does not refute <1/10 average error with an ignored small tail. If a promised prefix includes several late chunks violating the appropriate lag law, each contributes its fraction to the conditional promised-query average. Per-input guarantee is distinctly stronger.

### 6.2 Promised prefix \([0,T-C)\), \(J\ge2\)

Choose chunk \(J-1\) (completely in promise), freeze other raw data, and set \(\ell=1\), not total J. For pure copy (11) gives \(C\le2^{534}m^{88}\) at the capped own-record/position key budget (91 exponent with finite value alphabet product rounding). Exact ReLU (13) similarly imposes only polylog C. So for **every** superpolylog C, having one commit after the last promised chunk cannot suffice in this matched model even if total J is enormous. In particular neither J=2 nor J=m nor J=Θ(√T) can claim uniform per-input correctness all the way to \(T-C\) when C is huge. For hybrid with polylog E catalogue and thus polylog b the same conclusion via the interactive transcript. Unrestricted recurrent state queries at many different earlier archived endpoints, unlike pure copy, remain open on this penultimate-chunk promise. General influenced-row key marks also retain their explicit factor; not all such models are excluded. At J=2, first-half promise IS this all-but-last promise. Exact toy J=2 with F=C (or fixed C finite) remains legal, not a contradiction to the superpolylog bound.

### 6.3 First-half promise: matching horizontal complexity order

For \(J\ge2\), first-half latest target chunk \(k=J/2\) has \(\ell=J/2\) later commits. If \(J\le m/(100\log_2m)\) and \(F\le8m^7\), \(\log_2F\le8\log_2m\), so
\[
 3(\ell+1)\log_2 F\le .12 m+24\log_2m.
\]
Also \(\log_2C=m-\log_2J\ge m-\log_2m\) and \(\log_2(\ell+1)\le\log_2m\). For pure copy, (11) (even with m⁴⁹ value-level refinement) would give \(\log_2 C\le .12m+514+75\log_2m\), impossible at \(m\ge4096\) since \(.88m>514+76\log_2m\), then monotone. Exact ReLU (13) gives bound .12m+600+496 log m, impossible at \(m\ge16384\) (and monotone). For E≤8m⁷ in the hybrid catalogue, \(b\le2^{29}m^{15}\), add \(87+45\log_2 m\) rounded / \(145+75\log_2m\) exact; same conservative 4096 /16384 suffice. This proves no J=O(1), no \(o(m/\log m)\) horizontal escape for first half under these matched public-envelope key/readout scopes. In particular it handles the required J=2 screen quantitatively, no post-commit leakage inside a chunk.

Theorem A achieves first-half promise at \(J_*=2^{\lceil\log_2(16q)\rceil}<32q\) with \(q=\lceil(m-3)/\lfloor\log_2m\rfloor\rceil\), same common positioning, actual finite score-level arithmetic or exact ReLU, \(F\le Rq+1\le8m^7,d_v\le5m^5\), Hdec=4. Thus within the matched pure sparse/rounded-copy class at position-only archive keys (and broader own-record-key lower scope for growing M):
\[
 \boxed{J_{\min}^{\text{first half}}=\Theta(m/\log m),\qquad
 C_{\max}^{\text{first half}}=\Theta(T\log m/m).}           \tag{14}
\]
The constants in upper/lower need not be optimal. This is a genuine matched horizontal complexity **order**, exponentially larger feasible C than balanced \(\sqrt T\). No appeal to \(F^J\) worst-case forward influence. Explicit Fan-in tradeoff upper \(F\gtrsim Rq,\ J\gtrsim q=\Theta(m/\log R)\) for any fixed-power polylog radix R with b small enough; lower (11)/(13) pays \(3(\ell+1)\log F\) and explicit width/transcript factors. Exact optimal tradeoff for e.g. fixed Hpre=O(m) not determined. We state order-match under the common generous polylog ceilings, not every individual F.

### 6.4 General tail-lag tradeoff

Let latest fully promised chunk have \(\ell\) subsequent commits; for a partial chunk promise use the latest completely promised one, not blindly all tokens of the partial chunk. Formula (11) gives
\[
 3(\ell+1)\log_2F \ \ge\
 \log_2 C -76-\log_2 C_\beta-3\log_2 m
 -2\log_2 H-2\log_2 L-3\log_2(d_v+1)
 -2\log_2(\ell+1)-3\log_2 b .
\]
For product counts also subtract \(3\log_2 J_v\). Exact ReLU analogue follows (13). At \(C=T^\alpha\) fixed \(0<\alpha\le1\), position/own keys, F polylog, b polylog, bounded mark factor, any lag \(o(m/\log m)\) is impossible for the last fully promised chunk. Thus a tail of order at least \(C\,m/\log m\) is necessary in this matched model (up to one partial chunk), and (4) attains order \(C\,m/\log m\) when enough total chunks exist. For C massive enough that J<required lag, first-half promise impossible; for balanced C tail still o(T), explains how Phase 15 prefix escapes coexist with full-context impossibility. For truly arbitrary hybrid E or affected-row content keys with huge mark factor this order conclusion need not hold; the explicit formula specifies actual scope.

## 7. Scope register

| Promise and interface | Positive | Negative |
|---|---|---|
| Full context, public copy, position keys (growing axes or fixed M) | Every polylog C with corresponding polylog heads | Last chunk (11)/(13) forces polylog C |
| Full context, raw + lattice probes, own-record/payload keys in stated arithmetic | Same pure copy is allowed positive special case | Last chunk freezes all earlier states; same polylog class |
| Promise first half, public copy | Four-head mixed-radix escape (3) at J=Θ(m/log m) | (14) matches order; J=O(1) fails |
| Promise first half, hybrid with bounded shared archive-state catalogue | Pure copy escape applies | Transcript fiber law gives matched order if E polylog/mark bounded |
| Promise all but final chunk, pure public copy | Polylog C full-context escape | Penultimate chunk has only one subsequent commit; superpolylog C fails |
| General recurrent hybrid with many distinct earlier archived endpoints; unbounded content-adaptive reference envelopes | Not settled | E/mark or public-envelope premise fails; no unrestricted theorem |
| Unrestricted true-exp multidimensional exact or rounded decoding beyond Phase 29 arithmetic | Positive construction with benign positional packets | Only appropriate prior score/ultracliff/selectivity scopes, not a universal wall |

The decisive delay parameter is **remaining commits after the target chunk**, not global J for every query. The new positive result uses mixed-radix service times with an exact >2C gap, and the new negative law uses *average forward incidence derived from bounded backward ancestry*. The new hybrid transcript argument preserves all designated recurrent state summaries simultaneously through adaptive local contribution fibers, rather than conditioning on a changing archive. Together these establish an actual quantitative matching law in the originally matched public copy interface and a significant hybrid extension, with precise arithmetic and key scopes. Neither abstract proof is a claim about the concrete repository's tied projection/head widths, trained network, unbounded dense general causal layer, or empirical accuracy. The small-instance certificates verify dependency graphs, service/cover/circuit logic, transcript rectangles and explicit inequalities not extrapolated simulation. All prior phases and studies remain locked.
