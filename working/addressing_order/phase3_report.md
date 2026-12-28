# Addressing Order, Phase 3 — a causal append-only multi-axis directory

**Regime and verdict: ADAPTIVE/PREFILL ESCAPE FOUND (in fact nonadaptive late reads).** Take even $m\ge16$, $T=2^m$, $C=J=2^{m/2}$, $N=T$, $B_0=1$, $T_{\mathrm{pad}}=0$, $L=M=m^2$, $H=1$, $d_k=2m$, $A=100m$, integer precision $p=10m+32$, ordinary polynomial range $D_0=10$, and public prefill randomness with per-input error $<10^{-6}<1/10$. Put $b=2^{\lfloor\log_2(4m)\rfloor}$, $g=\lceil M/b\rceil$, $K=2b+8m$, $h=\log_2(T/b)$, and $d_v=(2h-1)g\lceil K/8\rceil+4gb+M=\Theta(Mm)$. Both shared and independent axis-specific payloads are solved by exactly the same architecture. Old records are processed only once with ordinary causal attention, no post-query padding, no external index, and no record rewrites: the previous-chunk blend is $1/2$, and the actual late query uses $h+b$ ordinary global reads within the available $L$. This works for pre-last export reusekv and post-last export sharekv at these exact constants. An acyclic shared-history reader (typed YOCO with a **temporary full causal self-decoder prefill**, old self-KV discarded, $L/2$-layer split) also works; the stock bounded-window/retention YOCO self-decoder is not claimed to implement that writer. The construction is correct from $2^{16}$ tokens, but the specified growing-$M$ width itself is not physically smaller than a balanced chunk at 128K. For all even $m\ge32$, i.e. the explicit finite threshold $T_0=2^{32}$, the displayed width is **strictly below** $C=J$ and thereafter $d_v/C,d_v/J\to0$; at $m=40$ the actual ratio is about $0.066$. This threshold reflects the imposed $M=m^2$ scaling and the page budget, not a hidden asymptotic complexity lower-bound constant. $d_vp/(M\log_2 T)\to\infty$ and $H d_vp/\log_2 T\to\infty$, while $d_kp/(M\log_2 T)\to0$. More generally the same construction takes $m^2\le M\le C$ with $Mm=o(C)$, including $T^\beta$ at fixed $0<\beta<1/4$ once in range, and needs only $O(m)$ layers independently of $M$ (see §6). As in the previous phases, the carrier permits arbitrary finite-word pointwise maps, public position/role fields, continuous dot-product softmax followed by integer head-output rounding; no compulsory stock RMSNorm/RoPE/SwiGLU implementation is assumed. The proof does not claim learning this algorithm or the small-width limit of an actual pretrained checkpoint.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample first: the key does not have to name an attribute

In Phase 2 the shared key represented multiple semantic addresses directly. In this phase $M$ exceeds its bit budget for representing an entire record's attributes. That does not establish a lower bound. A record's position can instead address a **directory page** containing data originating from many other records. A late query calculates which pages to read from a public schedule. This is not a cache capacity cut and not a stronger controller with free access to old positions. We realize every page read by one explicitly bounded-logit attention head, and construct every page during the ordinary, once-only prefill.

We tried storing raw records by position and then searching for the attribute, directly hashing every axis into one small key, collecting an entire balanced chunk by a wide head (the Phase 1 width problem), and writing a global index just before the query (causality and too few slots). None of these by itself gives the requested escape. A streaming persistent-tree route also appears to need updating many independent paths per new record. The useful alternative is a delayed dyadic directory, with very **small base blocks** of length $b=O(\log T)$ *inside* the actual chunks $C=\sqrt T$. These are only a logical work partition: the model still commits only once per chunk of length $C$. There is no $C=b$, no $C=1$, no additional input or output tokens.

**Source/scope.** LastKV's [architecture and blending equations](https://zefancai.com/en/blog/lastkv/), [pinned reuse implementation](https://github.com/Zefan-Cai/LastKV/blob/cbc0bf67448540050bbf48fada0d87b25bc0ad9c/llm/src/lastkv/llm/modeling.py) and [pinned share implementation](https://github.com/Zefan-Cai/LastKV/blob/cbc0bf67448540050bbf48fada0d87b25bc0ad9c/llm/train/custom_models/recurrent_transformer_aggregate_kv_v254_sharekv/modeling_recurrent_transformer.py) distinguish previous local KV blended with deep KV, current causal local KV, and frozen older KV. These are exactly the three populations handled in §3. [Sun et al., YOCO, §2](https://arxiv.org/html/2405.05254v1) has a self-decoder producing shared KV and a cross-decoder reading it; its actual efficient self-decoder uses retention or sliding-window attention. We separate the full causal self-prefill abstraction explicitly permitted in the problem from that restricted implementation. Dyadic static dictionaries are classical (the [Bentley–Saxe logarithmic method, 1980](https://doi.org/10.1016/0196-6774(80)90015-2)); our claim is not priority for that data structure, hashing or error-correcting codes. The mathematical question here is whether all of their required writes and reads can be implemented with the stipulated causal attention, layer count, one shared history, fixed score envelope and ordinary finite word budget. We give those implementations below.

## 2. Directory mathematics (before implementing its reads)

Index records by $t=0,\ldots,T-1$, axes by $j=0,\ldots,M-1$, and labels by $a=1,\ldots,T$. Use $z_j(t)=2(a_t^{(j)}-1)+1+y_t^{(j)}\in[1,2T]$ where for a shared payload put $y_t^{(j)}=y_t$. Zero is a padding/absent sentinel. A word $z$ identifies both a label and its bit. No assumption on the dependence between axes or payloads is made.

### 2.1 Hash and bounded pages

Partition the axes into $b$ public consecutive groups of at most $g=\lceil M/b\rceil$ axes (unused padding axes/groups contribute no data). The hash is one public random polynomial on $\mathbb F_{2^m}$ of degree less than $r=4m$, its coefficients independently uniform in that field; encode labels by the $m$-bit word $a-1$. Arithmetic in the fixed field is local binary polynomial arithmetic modulo a public irreducible polynomial. Existence of finite fields and the Vandermonde interpolation identity are classical; for any at most $r$ distinct inputs, evaluation is uniform independent, because the evaluation matrix on the first corresponding number of coefficients is invertible. The seed contains $rm=4m^2$ bits, independent of the records. It is not a data-dependent lookup oracle. The algorithm is deterministic conditional on a sampled seed (one may supply it as public, read-only model parameters).

For a dyadic time interval $I=[u,u+B)$, where $B=b2^\ell$, $u$ a multiple of $B$, use $Q=B/b=2^\ell$ hash buckets, numbered by the low $\ell$ bits of the hash of the label. This is a nested partition: the child bucket corresponding to parent bucket $v$ is $v\bmod(Q/2)$. A logical page $(I,\text{group }a,\text{bucket }v)$ stores, for every axis of the group, the list of words $z_j(t)$ with $t\in I$ and hash bucket $v$. Each list has capacity $K=2b+2r=2b+8m$, padded with zeros, in a fixed order (e.g. increasing word). Thus there are exactly $bQ=B$ logical pages per interval, including empty and padding pages. Child pages corresponding to a particular parent page contain **all axes of its group** in the same physical page. A parent page is formed by two child page reads, filtering each per-axis list by its new extra hash bit and taking the union. Contiguous time children do not repeat any record.

**Lemma 1 (uniform load guarantee for a fixed arbitrary input).** For every axis, interval and bucket, its load $X$ has mean $b$. With $X\ge K$, the factorial moment bound
$$
\binom Kr\Pr[X\ge K]\le\mathbb E\binom Xr
=\binom Br Q^{-r}\le b^r/r!
$$
shows $\Pr[X\ge K]\le(b/(K-r+1))^r\le2^{-r}$. If $B<r$, the event is impossible. The equation uses only $r$-wise independence of distinct labels within an axis, not distributional independence between axes. There are at most $m+1$ levels, and at each level at most $(T/B) M Q=MT/b\le T^{3/2}$ axis-bucket pairs since $M\le C$. Consequently the failure probability for the entire input's directory, simultaneously for *all* late query addresses, is at most
$$
(m+1)T^{3/2}2^{-4m}=(m+1)2^{-5m/2}<10^{-6}\qquad(m\ge16).
$$
All input permutations are fixed before the seed; the bound is per-input, not average over an input distribution. On overflow the local map writes a zero page or truncates to capacity, so the model and its word bounds are defined even on bad seeds. No correctness claim is needed on those seeds. For any prescribed smaller fixed error one can increase the independence order and cap by an additive constant in the order (for sufficiently large $T$), preserving every asymptotic width.

### 2.2 The exact write schedule, no noncausal relocation

For an interval $I=[u,u+B)$ order its pages by $p=aQ+v=0,\ldots,B-1$. At base level $\ell=0$ ($B=b$), page $p$ is written by physical record $u+B+p$, in the next base block. At every higher level $\ell\ge1$, write page $p$ at
$$
t(I,p)=u+B+B/2+\lfloor p/2\rfloor,\qquad
\text{bank within level}=p\bmod2.                       \tag{1}
$$
In words: use the **second half of the following interval of equal length**. At a fixed level the service windows are disjoint, and each physical position writes up to two pages (one at base level); only windows ending by $T$ are needed. We may also compute pages whose service window extends past $T$ for the records that do exist, with the same rule, but none of those unready pages is used by the late query. No slot has been reserved outside the $T$ actual records.

**Lemma 2 (causal build).** A base page reads only its fully completed previous base block. The two children of a higher interval have length $B/2$. The left child's pages are ready by $u+B$, and the right child's by $u+3B/2$. Every parent slot starts at or after the latter boundary. Thus both child pages occur strictly before that slot, including at the boundary. All data for the requested child fields have been computed in the earlier **level stage** of prefill. This last specification matters for child pages in the current chunk: earlier positions alone would not authorize reading a deeper, not-yet-produced representation. We schedule stages in increasing level order so that same-chunk position reads see the completed child fields in their local previous-layer states. Across completed chunks the same fields exist in frozen history. This proves an induction with no re-running of any previous attention.

At a fixed level two pages per record are enough even when many levels overlap in time. Their value-field locations depend only on level and page parity, not on data. The base has one page bank (level zero). The largest useful level is $h-1$, $h=\log_2(T/b)$, so exactly $2h-1$ page banks suffice.

### 2.3 Read schedule at the one late token

For $B=T/2,T/4,\ldots,b$, use the interval $[T-2B,T-B)$. These intervals form a disjoint cover of $[0,T-b)$, and all their dictionaries are ready by $T$. Decode group and bucket for the requested axis $j$, label $a$ and each such $B$ using the public hash, then read the physical slot (1), or the base formula, and extract the correct page bank. Test the returned per-axis list for $z$ with given label. The remaining records $[T-b,T)$ are read individually by their position and tested directly, using a raw-record bank in the shared value. This tail strategy needs **no local buffer at query time**, no extra query tokens and no post-query write. There are $h+b$ reads, all their addresses known from $(j,a)$ and public parameters before the first read; they need not be adaptive. Exactly one tested record has the requested label. The answer is its bit, even if all other bits oppose it. On a good seed the complete directory and all queries work at once.

## 3. Implementing all reads with one small finite head

Here is the key step separating an actual attention algorithm from a data-structure thought experiment. The only persistent key for older records is a code of their physical position; raw block retrieval during prefill uses ordinary local and previous-chunk blended K/V. Every projection is a fixed map of the local state at its layer, not a per-query rewrite of old keys.

### 3.1 Integer binary address codes

Put $n=2m-1$, $d_k=n+1=2m$. There exists a public binary linear encoder from $m$ bits to $n$ bits whose nonzero words have Hamming weight strictly greater than $n/16$. For a random matrix, each nonzero input has a uniform output. By the generating-function bound at $z=1/16$,
$$
\sum_{j\le n/16}\binom nj\le16^{n/16}(17/16)^n<2^{3n/8}
$$
because $(17/16)^8<2$. Thus the union bound is less than $2^{m-5n/8}<1$ for $m\ge16$. Fix one good matrix before inputs (an $O(m^2)$-bit public description). Map bits to signs, writing $c(u)\in\{\pm1\}^n$ for the encoded $m$-bit integer $u$; the label for a physical position $t$ is $t$ itself and for a base block is $\lfloor t/b\rfloor$, both in $[0,T-1]$. Each vector has squared norm $n$ and for distinct labels
$$
n-c(u)\cdot c(v)> n/8.                                  \tag{2}
$$
This is standard coding theory, not a new coding bound. The public code can be evaluated by local parity circuits of polynomial size in $m$. Set the single frozen key $K_t^{\rm old}=(c(t),0)$. The final coordinate is a parity tag used only to handle the previous-chunk blend during raw gathering.

### 3.2 Small base-block scatter, not a whole-chunk collector

In the raw build stage partition the $b$ axis groups into batches of at most four consecutive groups. A raw layer for a batch exposes a value bank of $4gb$ coordinates, indexed by batch-group, axis within group, and offset within a base block. For a record $t$ the appropriate coordinates at offset $t\bmod b$ contain the integer $2b z_j(t)$, all other raw coordinates zero. The raw record is preserved in its pointwise state throughout; these local values are generated for the prescribed layer batch. The shared value has **zero raw-scatter bank**. The first typed record encoder provides the raw fields for the first layer; successive local pointwise computations can generate the next layer's raw fields from the preserved input. There is no requirement that a late-query-dependent encoder write an old key.

Each record assigned the base page for group $a$ reads its *previous base block*, in the raw layer for that batch. The other layers may use dummy queries. The desired previous base block lies either in the **current actual chunk** (all its positions already lie before this worker) or the **immediately preceding chunk** (if this worker is in the first base block of its chunk). Because $b$ and $C$ are powers of two with $b\le C$, no base block is split across chunks. We distinguish these cases with two raw layers per batch, one for each read type. This is an upper bound on the number of layers used, not a new attention head.

Let $\sigma(t)=(-1)^{\lfloor t/C\rfloor}$ be the chunk parity. All keys below have the form (code coordinates, tag); write $u(t)=\lfloor t/b\rfloor$. For a **current-chunk read layer**, set
$$
K_t^{\rm loc}=(c(u(t)),\,2\sigma(t)).
$$
For a **previous-chunk read layer**, set
$$
K_t^{\rm loc}=(2c(u(t))-c(t),\,2\sigma(t)).
$$
In both cases older committed keys are $K_t^{\rm old}=(c(t),0)$. At blend $1/2$ the previous type has effective previous key exactly $(c(u(t)),\sigma(t))$. This cancellation is essential. The current type has effective previous code coordinates $(c(u(t))+c(t))/2$, whose entries lie in $[-1,1]$, and tag $\sigma(t)$. A naive use of the previous type for current target blocks would fail uniformity because the varying position subtraction remains in the current local key. We do not make that mistake.

For target base block $u$, query with
$$
Q=(s c(u),\,p_{\rm tag}\sigma_{\rm target}),\qquad
s=\lfloor11\sqrt{2m}\rfloor,\quad
p_{\rm tag}=\lfloor17m\sqrt{2m}\rfloor .
$$
Here $\sigma_{\rm target}$ is the parity of the target actual chunk. Define $\alpha=s/\sqrt{2m}$ and $\Pi=p_{\rm tag}/\sqrt{2m}$; then $43/4<\alpha\le11$, $17m-1/4<\Pi\le17m$ for $m\ge16$.

- Current type: matching target records have score $\alpha n+2\Pi$, the other current blocks pay gap $>\alpha n/8$ by (2). Older keys have score at most $\alpha n$; previous blended keys at most $\alpha n-\Pi$.
- Previous type: matching previous target records have score $\alpha n+\Pi$, other previous blocks pay gap $>\alpha n/8$. Older keys have at most $\alpha n$ and the current keys at most $3\alpha n-2\Pi$, because their tag has opposite parity. The latter gap is at least $3\Pi-2\alpha n>7m$.

All raw scores, including those of nonmatching current local records, have absolute value at most
$$
3\alpha n+2\Pi\le33(2m-1)+34m<100m.
$$
Every target set consists of exactly $b$ earlier records with a common score. Every other slot pays a gap greater than $\gamma_*=43(2m-1)/32$. (A special query token may have zero key/value.) With $\gamma=\lfloor\gamma_*\rfloor$, total normalized nontarget mass is at most $T e^{-\gamma_*}<T(10/27)^\gamma$; use $e>27/10$, which follows already from the first six terms of its series.

Under uniform attention on the target block alone, the scatter output is exactly $2z_j(t)$ for a current block, and exactly $z_j(t)$ for the previous blended block. Each offset contributes one word, and the previous local raw value $2b z$ is halved in the blend. The average over $b$ cancels the scale. All other raw values lie in $[0,4bT]$. Replacing target-only attention by actual attention perturbs each coordinate by less than
$$
4bT^2(10/27)^\gamma
\le4\,2^{5m/2}(10/27)^\gamma<1/2.                      \tag{3}
$$
The last inequality holds at $m=16$ by integer/rational calculation and decreases as even $m$ increases: the prefactor increases by $2^5$, the exponent by at least 5, and $32(10/27)^5<1$. Nearest-integer output rounding recovers every target word exactly (divide by two in current type). The worker keeps only the axes of its assigned group, puts their $b$ record words into the base page with zeros padding to $K$, and ignores other batch groups. Thus it read **only a small base block, only its own batch axes**, not all $C$ records nor the complete answer table. This implements the required base write using a single actual head output.

### 3.3 Position retrieval with actual softmax

For all higher-level stages and late reads, local key $K_t^{\rm loc}=K_t^{\rm old}=(c(t),0)$. Values expose the completed page banks at the current stage, plus the raw-record bank. To read physical position $t$, use
$$
Q=(s'c(t),0),\qquad s'=\lfloor48\sqrt{2m}\rfloor .
$$
Then $191/4<s'/\sqrt{2m}\le48$. The absolute score is at most $48(2m-1)<100m$, and the unique target exceeds every other position by more than $\gamma'_*=191(2m-1)/32$; a possible zero dummy self key is also separated.

Here is the exact field format. Pack eight $z$ words with zero padding in radix $R_0=2^{m+2}=4T$, and store **twice** the resulting nonnegative integer (so midpoint blends are integral even at raw layers). Each per-axis capped list occupies $\lceil K/8\rceil$ scalars, each group page $W=g\lceil K/8\rceil$. The raw-record bank consists of $M$ even words $2z_j(t)$. The total value width is the formula in paragraph 1. No stored nonzero scalar exceeds $2R_0^8=2^{8m+17}\le T^{10}$. Signed $10m+32$-bit integer words easily hold the keys, queries, every value and rounded output. Nonzero magnitudes are at least 1; midpoint blend values are integral since relevant raw scatters and packed banks are even and the key tags were chosen above. All attention scores are defined via the ordinary real scaling and softmax before output rounding, as in Phases 1–2. No extended-exponent value/output representation is being used.

For a child page read at level $\ell$, its field (level $\ell-1$) is already present in the local state of *every token bearing such a page* at the current position layer. Current local values, older deep values, and previous local/deep values therefore agree **on the requested child field**, including previous midpoint blending. Other fields may differ because a later stage may not yet be built in a local snapshot; they are not used in that read. Schedule all late query reads in the unused position layers **after the last merge stage**. At precisely those layers all the previous-chunk local page fields have been completed, and therefore the blend also agrees with the shared value on every late-read field. The desired score and value reduction is thus the same over the whole history, with no side read of a partially built page and no extra rescaling. Earlier unused query layers may have zero queries and ignored outputs. This choice handles actual previous-buffer timing explicitly.

For the proof of exact rounded reads use $\gamma'=\lfloor\gamma'_*\rfloor$ and maximum field value $R_{\max}=2^{8m+17}$. Every coordinate's actual output differs from the target field by at most
$$
R_{\max}T(10/27)^{\gamma'}=2^{9m+17}(10/27)^{\gamma'}<1/2.        \tag{4}
$$
Check at $m=16$, and for even increments the prefactor multiplies by $2^{18}$, the exponent grows by at least 23, and $2^{18}(10/27)^{23}<1$. Thus rounding is exactly the integer target value. The entire vector returned may contain another page stage or unused banks. Extract only the one requested. This is ordinary softmax/dot-product computation, not a read oracle.

## 4. Layer allocation, architecture compatibility and proof of correctness

**Theorem 3 (append-only directory escape).** Under paragraph 1, the above deterministic algorithm conditional on its public seed solves all addresses with error bounded by Lemma 1. It uses no hidden persistent memory, no extra row, no key dimension dependence on $M$, no exponential dynamic range and no data-dependent optimization of weights.

Proof with explicit implementation:

1. Reserve preserved pointwise input fields (all $M$ labels and bits, public position and role), an accumulated page bank, and scratch for the active read and merge. The stored page bank consists of fixed locations by level and parity. Residual state width $O(d_k+d_v+M)$ suffices, even when a group list is unpacked. For each attention layer the appropriate local code/value fields are prepared by the preceding pointwise map; the first typed encoder prepares the first raw layer. Keys and values can simply project those prepared fields; the operations of packing, filtering a public polynomial hash and sorting/merging a list of $O(K)$ entries require only local finite-word arithmetic and polynomial-size Boolean circuits in the declared input/state sizes. We do not count these as additional global attention layers, nor claim a prescribed single SwiGLU FFN implements them. A local map reads no other token except via its attention output. Invalid lists are replaced by zero pages so all format bounds are unconditional.
2. Execute both raw types per batch, $R_{\rm raw}=2\lceil b/4\rceil=b/2$ layers. Each worker with a base obligation acts once, in its proper type/batch. The output projection places the active read in scratch; the pointwise update writes its base page field and preserves all raw input fields. All other workers may query zero and ignore the read. The current/previous/older populations obey §3.2 in both reusekv and sharekv.
3. Execute four position layers for each higher level $1,\ldots,h-1$: two child reads per assigned parent page, at most two parent pages per physical position. After each pair, the local update creates the group page by applying the new hash bit to the two incoming lists. On a good hash seed their union obeys the cap, and it is exactly the correct list by Lemmas 1–2. All child addresses are determined by public schedule and bucket index. By stage order all local child fields are ready before the attention layer that reads them. Earlier chunk deep pages have been committed; previous blend fields are equal on the requested lower level. This proves induction over chunks and stages (within each chunk, the same-chunk dependency uses strictly lower stages and earlier positions).
4. Fill unused layers with position-read projections and no change of the completed directory. Immediately before the final layer, every record's whole assigned page bank and raw-record bank is complete. For reusekv set its last-layer local K/V to exactly the shared position key and completed value. The layer can ignore arbitrary output for old records. For sharekv the extra post-last projection uses the same preserved fields. This is compatible with actual pre-/post-last timing. **All shared raw-scatter coordinates are zero.**
5. At the single new query token, after the raw and merge stages execute the $h+b$ scheduled position reads described in §2.3. As proved in §3.3, the previous-chunk blend is the identity on the selected fields at these layers; no need to run future old-token layers. The pointwise state preserves the answer bit once found. The final output logits can be exact bits or two fixed separated numbers representing the answer. This works for both payload types because $z$ always contains the bit for that axis. No head accesses an external page store.

Budget: $R_{\rm raw}\le2m$, $4(h-1)\le4m$, $h+b\le5m$; thus $L\ge11m$ suffices for LastKV with the late position reads strictly after all raw and merge stages. In ordinary prefill these late-read layers simply preserve the completed fields, and the final one is also the commit layer. Our choice $M=L=m^2$ has ample room. Staging is within each **actual** chunk, and no step commits a base block early. The construction doesn't rely on a token having more than its per-layer one query.

**Typed YOCO variant.** With temporary full causal self-attention in prefill, no previous-chunk blend is needed: use raw key $(c(u(t)),0)$, query $(s c(u),0)$, scatter $2b z$, and divide the rounded block read by two. All target positions lie in the prefix, so (2)–(3) apply without parity. Only $\lceil b/4\rceil\le m$ raw layers are needed. The self-decoder builds levels in order using position keys and values exposing already-produced child pages at those layers; the causal schedule ensures every child slot precedes its parent. At its end, project the position keys and full page/record values as shared cross-decoder KV. Discard temporary per-layer self KV: the late query's self-decoder can preserve its query role fields and needs **no old self KV** for this computation. Its cross-decoder reads only the frozen shared cache; all pages are complete and no half-rescaling is needed. A self-decoder with at least $5m$ layers and cross-decoder with at least $5m$ layers suffices, hence $L\ge10m$ with a balanced split (and $m^2$ at $m\ge16$). This is an escape for the problem's full-causal-prefill shared reader, not a proof that a stock self-decoder with a prescribed smaller sliding window or retention state can construct the same pages. In the latter architecture some child-position reads lie outside its local access window. We do not silently give it recurrent access to its own deep history, as LastKV has.

**Full-KV/perlayerkv controls.** Full KV at the same $d_k=2m$, $A=100m$, $p=10m+32$ stores in layer $j$ the address code of $a_t^{(j)}-1$ (and tag zero) and bare value $y_t^{(j)}$, so the single appropriate layer returns the bit with the position-read margin (4), even at $d_v=1$. The other layers preserve it. For perlayerkv a latent record can store the concatenated $M$ precomputed codes and bits in $O(Mm)$ residual scalars; layer-specific linear projections select its corresponding block, including matching local/deep projections in the previous blend. This is the intended baseline, and it succeeds in this exact same score and precision budget. Our result says no required strict separation follows on the stated late lookup task even for reuse/share at much smaller shared key bits than attribute bits. It does not show inclusion of those general computational classes.

## 5. Finite budgets, checks and where this result does not apply

For the primary $M=m^2$, $b>2m$ and $b\le4m$ give $g\le M/b+1$, $K=2b+8m<6b$, $W\le(M/b+1)(3b/4+1)\le3M/4+7m/2+1$. Thus
$$
d_v\le \tfrac32 m^3+12m^2+18m .
$$
At $m=32$ the bound is $62016<2^{16}=C$. For even $m\ge32$ its ratio to $2^{m/2}$ decreases (each polynomial term of degree at most three grows by less than two over two units). There is no growing dimension multiplier in the key: $d_kp=(2m)(10m+32)$, vs $M m=m^3$. For general $m^2\le M\le C$ the same estimates give $d_v=\Theta(Mm)$; both $d_v/C$ and $d_v/J$ tend to zero when $Mm=o(C)$. All magnitude statements above use $b\le C$, and all q/field computations are ordinary $O(m)$-bit operations on scalars (multiword local arithmetic permitted). The hash and code descriptions are public, not a free uncharged data index.

Selected exact finite budget examples for the primary family:

| T | M | C | d_v | d_v/C |
|---:|---:|---:|---:|---:|
| $2^{16}$ | 256 | 256 | 3712 | 14.500 |
| $2^{24}$ | 576 | 4096 | 15480 | 3.779 |
| $2^{32}$ | 1024 | 65536 | 30208 | 0.461 |
| $2^{40}$ | 1600 | 1048576 | 69096 | 0.066 |

The small finite examples check correct arithmetic, not the sublinear asymptotic promise yet. Indeed even the imposed scale $M m$ itself exceeds $C$ at $m=16$ and $m=24$ for $M=m^2$. No claim is made that the construction is a practical 128K LLM design; constants and the stage/field machinery matter for engineering. We expose these facts so a finite-scale improvement cannot be inferred merely from the asymptotic separation failure.

**What was not proved.** This does not separate LastKV and YOCO through the effect of chunk recurrence; the previous buffer makes one raw boundary gather possible, and the acyclic full-prefill variant can already build pages by stage. It also does not give a deterministic zero-error index at this exact width for every adversarial input and fixed hash seed, a bounded-window stock YOCO construction, a restriction to fixed standard FP16/BF16, or a full parameter/optimizer-efficient trained model. The failure probability is over a public hash independent of the entire input; the input may not be chosen *after* observing it. This matches the usual randomized per-input guarantee. No external cell-probe lower bound or Wang/CPW reduction is used.

## 6. Consequence for the proposed invariant and the next frontier

The construction uses **only $O(\log T)$ global attention layers** in prefill or decode despite the growing $M$; the group size grows and more scalar value coordinates are used, not larger shared keys. Under the primary $L=M=m^2$ budget the excess layers can remain unused. More generally, for fixed $M$ relative to $T$ one could choose a smaller base tile, but this particular hash cap includes an $O(m)$ term, and the $d_v=\Theta(Mm)$ estimate is proved here in the stated growing regime $M\ge m^2$ (indeed many smaller growing choices would work). No theorem for fixed depth $L$ as $T\to\infty$ is established. The number of late reads is $h+b$ and strictly nonadaptive; thus a one-read barrier in a fixed cache is not an $L$-layer barrier. Conversely one query token with many layers suffices, without any post-seed generated tokens or old-input recomputation.

The semantic axes need not be encoded in **the key of their originating record**. A key can name a location in a data structure whose values encode relationships spanning records and axes; these associations were created causally, not granted free by hypothesis. This is the structural reason the proposed $d_kp/(M\log T)$ wall is false even with ordinary polynomial range and matched $(d_k,A)$. A next problem, if pursuing a genuine separation, should charge the **cost of constructing and addressing such auxiliary indices** under a tight small-depth prefill, small value width, or exact learned architectural constraints. Such a theorem must still quantify over arbitrary legal nonlinear local computation and all permitted late reads. Restricting keys to local raw addresses or values to original payloads would not settle it. No universal architecture verdict or academic impact grade is awarded.

**Reproducibility:** run the adjacent standard-library check_phase3.py. The checks certify the binary code, actual blend identities and integer inequalities, causal page placement and readiness, exact finite dictionary merges and all late queries on small shared/independent payload fixtures, and finite budget thresholds. Only these two new files are part of this phase.
