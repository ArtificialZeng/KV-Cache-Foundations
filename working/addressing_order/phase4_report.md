# Addressing Order, Phase 4 — wildcard page gathers and the unresolved constant-depth boundary

**Regime and verdict: EXACT BARRIER ISOLATED, with a proved sublogarithmic-depth escape.** The $L=2,3$ and general constant-$L$ question remains unresolved; neither these cases nor $L=o(m/\log m)$ are claimed impossible. A new randomized construction works for even $m\ge16$, $T=2^m$, $C=J=2^{m/2}$, $N=T$, $B_0=1$, $T_{\mathrm{pad}}=0$, $M=m^2$, $H=1$, $d_k=2m$, $A=100m$, integer precision $p=10m+32$, ordinary polynomial range $D_0=10$, error $\varepsilon<10^{-6}$, and **$L=4H_{\rm dig}=O(m/\log m)=o(m)$** (here $H_{\rm dig}$ is a radix-digit count, not the head count). The value width is explicitly $d_v=W\sum_{i=1}^{H_{\rm dig}-1}F_i+2Mb\,w_{\rm raw}$, where the digits, packet formats and $W=2M w_{\rm page}$ are specified in §2–§4; $d_v=O(m^5)$, $d_vp\gg M m$, and $d_v=o(C,J)$. Correctness holds from $2^{16}$ tokens, including arbitrary shared and axis-specific payloads and all permutations; the finite threshold at which we certify the width below a balanced chunk for every subsequent even $m$ is $T_0=2^{40}$ (not a practical 128K architecture; the width ratio there is $0.78125$, and at $m=50$ it is about $0.0477$). All scores and represented scalar magnitudes obey the matched constants; $M$ does not multiply the key dimension or score coefficient. The typed reusekv and sharekv construction runs one causal prefill with actual chunk commits and previous-chunk blend $1/2$, and a single late query uses nonadaptive position-group reads over the frozen shared history. A typed acyclic YOCO variant with temporary full causal self-prefill (then all old self-KV discarded) works at matched total depth; a stock restricted-window self-decoder is not claimed. As in Phases 1–3, arbitrary finite-word pointwise maps, ordinary real softmax before integer output rounding, public roles/positions and randomness independent of the input are permitted. No stock mandatory normalization/RoPE/FFN realization is assumed. The construction meets the allowed sublogarithmic alternative in R1 but is **not** a constant-depth escape and is not $o(m/\log m)$. The requested constant-depth separation, including any fixed $L=M>2$ versus Full KV, is not proved.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample first: L=2 and L=3

The important distinction is **read complexity versus causal write complexity**. A noncausal encoder of the frozen cache could simply transpose the answer array: slot $u$ has a position code and stores the $M$ answer bits for label $u$, one per axis. The single position-read construction already in Phase 3 then solves all axes with one read. This uses only $M$ active scalar values per slot, not a wide pooled value and not extended exponent range. It is not a legal causal prefill: at slot $u$ the answer of a future record may not yet be known. It refutes a purported lower bound based only on the capacity or rank of *any* final shared-cache representation. Causal writing must appear in the argument.

### 1.1 Escape attempts and what fails

| Candidate for $L=2,3$ | Finding in the exact regime |
|---|---|
| One uniform global sketch, Count-Min, sparse-recovery or parity-sum pooling | A single query-independent response table of polylogarithmic size cannot recover an arbitrary dense array of answers. A precise restricted read-entropy result is below. This does not cover query-dependent softmax sketches. |
| Noncausal transposition into per-label slots | Solves with one read; not causally writable in this form. Must not be used as a prefill oracle. |
| Phase 3 position-by-position directory, replace binaries by large fanout | Serial child reads make larger fanout cost more, not less. If a single explicit output gathers superpolylogarithmically many independent pages, its output width is too large. |
| Large fan-in through attention, grouping simultaneous child positions | **Works for polynomial-logarithmic fanout**; the central new theorem in this memo compresses both build stages and late reads by a factor $\Theta(\log m)$. Cannot just assume the same explicit scatter mechanism supports $T^{\Omega(1)}$ fanout. |
| Record-local key as a multi-axis membership filter, including Bloom-style fingerprints | If a fixed key-only list decoder is required to include the true label with low error and exclude almost all other labels, it has an actual counting obstruction (§5.1). Values, routing, and nonlinear readout invalidate applying it without that requirement. |
| Chunk recurrence as a free persistent search tree | The graph has many sequential chunks even at $L=2$. A claim that there are only two prefill computation rounds is false. I do not have a one- or two-read-per-record schedule building an index with constant-read late access, nor a proof ruling this out. |
| Allow $L=3$ to obtain two usable pre-last reads | More write operations are possible, but no complete constant-layer directory with the necessary causal final query coverage was found. The two-child grouping below should not be mistaken for a proof that two reads can build every directory level in a single token's two layers. |

An ordinary Shannon cut on all old values is uninformative. Throughout, $d_v p$ exceeds the entropy of an entire input record by a large factor. Nor is the $L=2,M=m^2$ Full-KV control automatically known to solve all those axes at one per-layer value: the Phase 3 control assigned one axis to each layer, which requires $L=M$. We do not present this decoupled regime as a Full-KV separation without another proof. At fixed $L=M=2$ the proposed separation is already false by Phase 2's deterministic $d_k=2m,A=85m,d_v=1$ code (one active scalar; it may be padded to prescribed surplus width). For fixed $L=M=3,4$, the direct randomized spherical construction in §5.4 also defeats a separation at the matched constants. It does not address $L=3,M=m^2$ or a universal ceiling for arbitrarily large fixed $L=M$.

**Source/scope.** The [LastKV architecture](https://zefancai.com/en/blog/lastkv/) and the pinned [reuse](https://github.com/Zefan-Cai/LastKV/blob/cbc0bf67448540050bbf48fada0d87b25bc0ad9c/llm/src/lastkv/llm/modeling.py) / [share](https://github.com/Zefan-Cai/LastKV/blob/cbc0bf67448540050bbf48fada0d87b25bc0ad9c/llm/train/custom_models/recurrent_transformer_aggregate_kv_v254_sharekv/modeling_recurrent_transformer.py) implementations distinguish local, blended previous and frozen older keys/values. [YOCO §2](https://arxiv.org/html/2405.05254v1) distinguishes efficient self-decoder from the shared cross-reader. Here the self-prefill uses the explicitly allowed full causal attention; no recurrent deep-to-shallow edge is silently added to typed YOCO. The directory method extends Phase 3's [Bentley–Saxe](https://doi.org/10.1016/0196-6774(80)90015-2)-style delayed static dictionaries. The new mechanism is wildcard, precisely rounded multi-page aggregation with matched attention geometry, rather than a new claim of priority for static-to-dynamic transforms or coding theory.

## 2. A high-radix directory with an exact causal write schedule

Let $r=\lfloor\log_2 m\rfloor\ge4$. Divide $m/2$ bits into $k_0=\lfloor(m/2)/r\rfloor\ge2$ digits, first of size exactly $r$; divide the remaining bits as equally as possible among the other $k_0-1$ digits (smaller lengths first). Every digit length is in $[r,2r]$. Use this same partition twice, from low to high bits, to obtain $H_{\rm dig}=2k_0$ lengths $r_i$, $0\le i<H_{\rm dig}$, with sum $m$. Let
$$
F_i=2^{r_i},\quad b=F_0=2^r,\quad B_\ell=\prod_{i=0}^\ell F_i,\quad
g=\lceil M/b\rceil.
$$
$B_{k_0-1}=C$, and $B_{H_{\rm dig}-1}=T$. $2b\le C$. Logical base blocks have length $b$, not actual chunks. All of them align with chunk boundaries. For every physical position $t$, its mixed radix digits $t_i\in[0,F_i)$ are uniquely defined; these are ordinary binary bit blocks.

Encode the input record word for axis $j$ as $z_j(t)=2(a_t^{(j)}-1)+1+y_t^{(j)}$ in $[1,2T]$. For shared payload use $y_t^{(j)}=y_t$. Group the axes into $b$ consecutive groups of at most $g$ axes (padding groups may be empty). Each axis has its own public independent random polynomial hash on $\mathbb F_{2^m}$ of degree less than $4m$, label represented by $a-1$. These seeds total $4Mm^2$ bits, independent of all records; evaluation is ordinary polynomial arithmetic over a public binary field. This is a fixed polynomial-size random seed description, not a lookup table or external oracle.

For each aligned time interval $I=[u,u+B_\ell)$ (length $B_\ell=bQ$), use $Q=B_\ell/b$ buckets, indexed by the low $\log_2 Q$ hash bits. The page $(I,a,v)$, $a$ an axis-group index, $v$ a bucket, contains the **combined list** of (axis offset within group, record word) for all record-axis pairs in that interval/group/bucket. An entry is packed as $z+2^{m+2}j_{\rm within}$; zero sentinel is absent. This packing is only a notation for subsequent small digit packets, not one huge stored real value. Each page has cap $K=2M$ entries. Unlike Phase 3 we use one combined list with independent hashes across axes; this avoids padding the worst-case cap separately for each axis. Lists can be ordered lexicographically by packed entry. There are exactly $bQ=B_\ell$ pages per interval, including empty groups/buckets.

**Lemma 1 (load).** For fixed arbitrary input, within any group page the indicators of membership in its bucket are $4m$-wise independent. Distinct records on a given axis have distinct labels; within that axis use Vandermonde independence of the polynomial evaluations. Across axes use independent seeds. If $X$ is the combined load, its mean is at most $gb\le M+b\le M+m\le17M/16$. For $s=4m\le M/4$,
$$
\binom Ks\Pr[X\ge K]\le \mathbb E\binom Xs
\le (17M/16)^s/s!,\quad
\Pr[X\ge K]\le(17/28)^{4m}.
$$
The inequality also holds if fewer than $s$ observations are present, since then overflow is impossible. At each level there are $T$ pages over all aligned intervals; union over at most $m$ levels gives failure at most $m T(17/28)^{4m}<10^{-6}$ for every even $m\ge16$ (verify at 16; the exponential factor decreases faster than the linear prefactor grows). This is a per-fixed-input guarantee, simultaneously for all its late queries. On overflow the writer emits a zero or truncated page, so all budgets apply even on bad seeds. Nothing is assumed about random input permutations.

### 2.1 Page location: the two-interval delay

For an interval length $B=B_\ell$ and ordinal $p=aQ+v$ in $[0,B)$, write its page at position
$$
t(I,p)=u+2B+p.                                             \tag{1}
$$
This is the interval two full blocks after its start. At each level service windows are disjoint, so one field per level per record suffices; only windows ready by $T$ are used in late queries. Base writes read the block two base blocks earlier, which is within the current or previous **actual** chunk. A parent has $F=F_\ell$ children of length $B'=B_{\ell-1}$ (for $\ell\ge1$). The matching child page ordinal $p'=aQ'+(v\bmod Q')$ is the same in all children. Their physical positions are
$$
t_j=u+(j+2)B'+p',\qquad 0\le j<F .                         \tag{2}
$$
The last of them is strictly less than $u+(F+2)B'\le u+2B$. Thus every desired child precedes even the earliest parent worker. A parent page is formed by collecting these child pages, filtering entries by the refined bucket (using each entry's own axis hash), and concatenating/sorting. No target crosses an illegal forward causal edge.

**Wildcard geometry of (2).** All positions have identical digits strictly below digit $\ell$. Their digit $\ell$ ranges over the $F$ possibilities, with a carry into the next higher prefix for the last two. They are contained in two groups of positions, each defined by fixing *all* digits except $\ell$. A query that retrieves the corresponding fields for every available position in such a group can gather (2) in at most two head calls, ignoring any unneeded positions returned. This is strictly fewer calls than querying each child position separately. The lower-level fields are constructed in an earlier prefill level stage, including for child positions inside the same chunk. We do not infer availability merely from earlier positions.

### 2.2 Ready cover and at most two groups per scale at query time

For any level $\ell\le H_{\rm dig}-2$, intervals with $u+3B_\ell\le T$ have all pages ready. At the top usable level $H_{\rm dig}-2$, select intervals covering the prefix $[0,T-2B_\ell)$. For every next smaller level $\ell$, select the consecutive intervals covering
$$
[T-2B_{\ell+1},\,T-2B_\ell).
$$
They form a disjoint cover of $[0,T-2b)$. For queried axis and label, the required group and bucket page ordinal $p$ are identical across the selected intervals of each level. By (1), their service positions are in at most two wildcard groups with the same low digits $p$ and only digit $\ell+1$ free. They all occur before $T$. At the top there is at most one group. For the remaining two base blocks $[T-2b,T)$, gather raw records by fixing the high digits of each block and leaving digit zero free. These two groups give the entire unindexed tail without a scan of all its records or a retained raw previous-chunk buffer at the query. Altogether at most $2H_{\rm dig}-1$ head reads are needed, all determined by the query and public seed/length, not by stored payloads.

## 3. Wildcard retrieval with actual bounded-logit softmax

The key innovation is an exact page-gather head with polynomial range. If we simply reused the large packed integers of Phase 3, nontarget mass suppression of inverse-polylogarithmic order would not be enough. Packet sizes below are chosen explicitly to avoid that error.

### 3.1 Shared key and code margins

For each digit of length $r_i$, fix a binary linear code into $n_i=2r_i$ signs, except shorten the final digit by one coordinate so that $\sum_i n_i=2m-1$. Use a code of minimum Hamming distance strictly greater than $n_i/16$. Existence follows as in Phase 3: for a random binary matrix, use the union bound $2^{r_i-5n_i/8}<1$ (all $r_i\ge4$), with the exact binomial generating-function estimate at $z=1/16$, since $(17/16)^8<2$. The public code matrices use polynomially many bits; they are independent of data. Encode each physical position by concatenating its digit codewords and appending a zero tag. Call this $K_t^{\rm old}$. All first $2m-1$ coordinates are $\pm1$, and the tag is zero.

For a wildcard query with free digit $i$, set that digit block of the query to zero; for every other digit use its desired codeword scaled by $s'=\lfloor48\sqrt{2m}\rfloor$, with tag zero. Write $a'=s'/\sqrt{2m}>191/4$. The common maximum score on matching positions is $a'\sum_{j\ne i} n_j<96m$. A mismatch in a given fixed digit $j$ pays a score gap at least $2a'D_j$, where $D_j=\lfloor n_j/16\rfloor+1$ is the guaranteed integer Hamming distance. Use the integer conservative gap
$$
G_j=\lfloor191D_j/2\rfloor\ge 10r_j .
$$
The latter follows directly from $D_j>n_j/16$ and $r_j\ge4$. All possible queries obey the absolute $100m$ bound.

Define the exact rationals
$$
S=\sum_j F_j(10/27)^{G_j},\qquad
E=2 F_{\max} S+(10/27)^{\min_j G_j},\qquad F_{\max}=\max_j F_j.
$$
For each fixed digit the sum of relative weights of wrong digit values is at most $F_j e^{-G_j}\le F_j(10/27)^{G_j}\le2^{-13r_j}$, because $e>27/10$ and $2(10/27)^{10}<2^{-13}$. The summation over all digit strings factors: relative to a maximum-score slot, nontarget mass over the full position universe is at most $F_i(\prod_{j\ne i}(1+F_j e^{-G_j})-1)\le2F_iS$. Here $S<1/2$, and $\prod(1+x)\le e^{\sum x}\le1+2\sum x$ on that range. Restricting to a causal prefix only reduces that nontarget sum; the number $P$ of available matching actual records is public and the read is used only when $P\ge1$. A zero-key dummy query self contributes at most $(10/27)^{\min_jG_j}$ relative to one maximum-score slot because at least one digit block is fixed. Ordinary prefill workers use their actual position keys, not a dummy. Hence the **fraction of nontarget attention mass is at most $E$**. No assertion that the attention is a finite cell probe is made; this is a quantitative softmax estimate for these particular keys.

### 3.2 Small packets, exact read despite huge logical fan-in

Choose $k$ to be the largest integer $1\le k\le2m$ satisfying
$$
4F_{\max}2^k E<1/4.                                       \tag{3}
$$
This is a fixed computable public number from rational inequalities. It exists and $k\ge4r$. Indeed $F_{\max}\le2^{2r}$, $S\le H_{\rm dig}2^{-13r}$ and the dummy term is bounded by $2^{-14r}$. Hence $E\le3H_{\rm dig}2^{-11r}$. At $k=4r$, the left-hand side is at most $12H_{\rm dig}2^{-5r}<24\,2^{-4r}<1/4$, since $H_{\rm dig}\le m<2^{r+1}$ and $r\ge4$. Thus $k=\Omega(\log m)$ without any need to store an exponentially long mantissa. Split each nonnegative integer record word into
$$
w_{\rm raw}=\lceil (m+2)/k\rceil
$$
base-$2^k$ packets, and each combined page entry (axis offset and record word) into $w_{\rm page}=\lceil(m+2+\lceil\log_2 g\rceil)/k\rceil$ packets. Both use zero for absent entries; vectors are fixed-length and padded. Put $W=2M w_{\rm page}$.

For every level $\ell\le H_{\rm dig}-2$, allocate a separate scatter field of $F_{\ell+1}W$ scalar positions. A physical record $t$ with its level-$\ell$ page puts **only** that page's packets into the subfield indexed by its own digit $t_{\ell+1}$, multiplied by $4F_{\ell+1}$; all other subfields zero. Missing pages have zero fields. Also allocate a $bM w_{\rm raw}$ shared raw-record scatter field: packets of the actual $M$ axis words at subfield indexed by digit $t_0$, scaled by $4b$. A wildcard group on digit $i$ has exactly one possible position per free digit value; its target-only head output at the associated scatter subfield is either zero or $4F_i/P$ times the stored page packet (or raw packet, at $i=0$). This holds for any causal prefix position. The desired matching group consists only of fully identified positions, not an ordering supplied by an oracle. $P$ equals the number of these positions occurring by the read boundary and is computable by checking the public arithmetic progression against that boundary. In particular $P\le F_i$.

Every scalar in any page/scatter field is at most $4F_{\max}2^k$. Replacing target-only attention by actual attention perturbs each scalar by at most this bound times $E$, less than $1/4$ by (3). Round the actual output to the nearest integer, then locally multiply by $P/(4F_i)$ and round again. The resulting integer equals the desired packet because the propagated absolute error is less than $(1/4+1/2)/4=3/16$. This also recovers a genuine zero or absent packet. All desired pages in (2) and the late ready cover are identified by their physical slot, so the decoder may discard unwanted group members. No need to evaluate the exponential with infinite-precision values; this is an inequality on ordinary continuous softmax before the stipulated finite rounding.

For fixed-level prefill, all target child-page fields have been built in the earlier level stages. They agree in current local values, previous local/deep blend on the requested field, and frozen older values. At late reads after all prefill stages, all page/scatter fields are complete in previous local as well as deep caches; the raw-record scatter is preserved from the input. This makes the wildcard proof valid under the actual LastKV chunk buffer. It would be invalid to invoke (3) on a child page that is not yet materialized.

## 4. Full causal implementation and budgets

### 4.1 Base pages: two raw build layers, not a hidden axis loop

Use the full-word binary code of Phase 3 into $2m-1$ signs for base-block ids, distinct from the digit position code. It exists by the same union bound, with gap in dot product $>(2m-1)/8$ between distinct codes. Let $u(t)=\lfloor t/b\rfloor$ (the global base-block id), $c_{\rm raw}$ be this code, $c_{\rm pos}(t)$ the concatenated digit code, and $\sigma(t)=(-1)^{\lfloor t/C\rfloor}$. At the raw stages use the **two types** of local keys
$$
(c_{\rm raw}(u(t)),2\sigma(t)),\qquad
(2c_{\rm raw}(u(t))-c_{\rm pos}(t),2\sigma(t)).
$$
The first type is for workers whose target input base block is inside their current chunk; the second for workers whose target lies within the previous actual chunk. Two-base-block delay in (1) guarantees one of these cases. In the previous type the midpoint cancels $c_{\rm pos}(t)$ exactly, including tag scale. Old shared keys are always $(c_{\rm pos}(t),0)$.

Use query $Q=(s c_{\rm raw}(u),p_{\rm tag}\sigma_{\rm target})$, $s=\lfloor11\sqrt{2m}\rfloor$, $p_{\rm tag}=\lfloor17m\sqrt{2m}\rfloor$. For $n=2m-1$, $\alpha=s/\sqrt{2m}\in(43/4,11]$ and $\Pi=p_{\rm tag}/\sqrt{2m}\in(17m-1/4,17m]$. The current-type matching score is $\alpha n+2\Pi$, previous-type matching score $\alpha n+\Pi$. Other target-population blocks pay >$\alpha n/8$. Older keys pay at least $\Pi$ in either case. In the current type previous blended code coordinates have magnitude at most 1 and opposite parity. In the previous type current local code coordinates have magnitude at most 3 and opposite parity; their gap is at least $3\Pi-2\alpha n>7m$. Thus every nonmatching slot pays more than $43(2m-1)/32$, and all absolute scores are at most $3\alpha n+2\Pi<100m$, even for nonmatching current local keys. This is an explicit reuse of the Phase 3 blend-cancellation argument with a different shared position code.

Allocate a separate raw-scatter bank of $bM w_{\rm raw}$ scalars. At each raw layer local values scatter the packets of **all M axes** of that record at subfield $t\bmod b$, scaled by $2b$. The bank is zero in committed shared values. A worker assigned base page (1) uses the one raw read of its proper type on the fully preceding input base block of size $b$. There are exactly $b$ uniform target positions: output is the raw packets times 2 for the current type and times 1 for the previous type (because of the half blend). Other mass is at most $T(10/27)^{\lfloor43(2m-1)/32\rfloor}$. All raw scatter values are at most $4bT$, so target-only/actual discrepancy is bounded exactly as Phase 3:
$$
4\,2^{5m/2}(10/27)^{\lfloor43(2m-1)/32\rfloor}<1/2
\qquad(m\ge16,\ m\text{ even}).
$$
Check at 16; for increments of two the prefactor grows by 32 and exponent by at least five, $32(10/27)^5<1$. Nearest-integer head rounding followed by division by the known scale gives every raw packet exactly. A worker then keeps only the axes among its group's assigned base entries. This gather is of **one small base block, all its axes**, at width $bM w_{\rm raw}$, not all of $C$ or all of $T$. Only two global raw build layers are used regardless of M; each worker needs one of the two, not both. It is precisely this wider (but still polylogarithmic) small collector that permits depth reduction.

### 4.2 Theorem: depth order and typed YOCO

Build the base pages in the two raw layers. Then execute two position-wildcard layers per higher level $1,\ldots,H_{\rm dig}-2$. Each physical token is assigned at most one page per level (1), so two reads suffice to fetch all (2), after which the pointwise update filters according to the finer bucket and stores a padded combined page; overflow writes an explicitly capped invalid/default page. Every desired child precedes the worker, and its field is present from the lower-level stage. All banks needed at that level therefore satisfy the wildcard proof, including previous-chunk blending. Local updates preserve the raw attributes, the public position and already completed page banks. Queries not needed by a worker may be zero with ignored outputs. Old tokens do not execute any extra attention beyond their $L$ layers. Local pointwise circuits use public field arithmetic and polynomial-in-local-width packing, comparison, filtering and sorting; no global sort or learned table stores data outside the allowed token fields. Intermediate scratch fits $O(d_v+M+d_k)$ scalars by retaining at most the two wildcard read vectors and its own accumulated fields. We allow arbitrary local pointwise computation, as required by the question, not a prescribed-size stock FFN.

This uses $2+2(H_{\rm dig}-2)=2H_{\rm dig}-2$ build layers. Allocate the remaining position layers for the at-most-$2H_{\rm dig}-1$ late wildcard reads after the build stage; in prefill the remaining layers preserve all banks and the final pre-last local projection commits the full key and fields for reusekv. Sharekv copies the same fields after the final output. $L=4H_{\rm dig}$ suffices. The inductive dictionary proof in §2 and error bound in Lemma 1 imply correctness for *both* payload types, all queries on a good seed, with no tail padding, query-dependent old key rewrite or external memory. Read addresses are computed entirely from the public schedule, hash and late query. Additional adaptive queries would be permitted but unnecessary.

In typed YOCO, temporary full causal self-decoder attention uses the raw block keys directly (no recency/buffer tag needed), only one raw layer instead of two. It builds all page levels with the same position stages, commits the position key and complete values from the self-decoder, and discards all temporary old self KV. The late self-decoder can preserve its query role fields without accessing old self KV; the cross-decoder uses the same $2H_{\rm dig}-1$ wildcard reads. A balanced $L=4H_{\rm dig}$ split suffices. A stock restricted-window self-decoder is a different prefill access constraint and might not reach far child pages; no claimed escape there by cheating with a global self-cache.

Since $H_{\rm dig}=2\lfloor(m/2)/r\rfloor$, $L\le4m/r=o(m)$, improving Phase 3's logarithmic-layer upper bound by a logarithmic factor. This is an asymptotic upper, not a lower bound or an exact optimality result. If more layers are allowed they can preserve the fields. Public record and query roles effect the different projections by deterministic pointwise fields prepared before each relevant attention layer, as in Phase 3. All local/deep values have even scaling where midpoint exactness matters. The stored page/record packets are raw-scatter zero when committed, and the raw building layers can ignore complete-page fields. This is a fixed causal attention program over the specified tokens.

### 4.3 Width and finite thresholds

We have one page bank per level (1), not two. The exact declared width is
$$
d_v = (2M w_{\rm page}) \sum_{i=1}^{H_{\rm dig}-1}F_i
       +2Mb\,w_{\rm raw}.                                 \tag{4}
$$
Since $g\le M\le C$, combined entry bits are at most $2m$ for $m\ge16$. $k\ge4r$ implies both packet counts $\le m/r$. Also $b\le m$, $H_{\rm dig}\le m/r$, and for all even $m\ge64$ the balanced half partition has each digit length at most $r+2$, hence $F_i\le4m$. Thus
$$
d_v\le 8 M m^3/r^2+2 M m^2/r=O(m^5/(\log m)^2)
$$
for $M=m^2$ (and also polynomial-logarithmic for other polynomial-logarithmic axis counts satisfying $M\ge m^2$). For even $m\ge64$ the bound is at most $8m^5/36+2m^4/6<2^{m/2}$ by checking at 64 and monotonicity of the polynomial/exponential ratio. The exact formula is checked at each even $40\le m<64$ in the companion script. $d_v<C,J$ throughout this specified threshold range and the ratios tend to zero. At finite $m$ before the threshold the construction is mathematically correct but the width requirement is not met; **we do not count it as a finite-scale win**.

| m | T | L | $d_v$ | $C=J$ | width/chunk |
|---:|---:|---:|---:|---:|---:|
| 16 | $2^{16}$ | 16 | 32768 | 256 | 128 |
| 32 | $2^{32}$ | 24 | 524288 | 65536 | 8 |
| 40 | $2^{40}$ | 32 | 819200 | 1048576 | 0.78125 |
| 50 | $2^{50}$ | 40 | 1600000 | 33554432 | 0.04768 |
| 64 | $2^{64}$ | 40 | 7340032 | 4294967296 | 0.00171 |

The finite threshold is large; it is disclosed rather than used as a hidden asymptotic or realistic deployment claim. In the prescribed $M=m^2$ scaling the active value-width scale $M m$ itself already exceeds $C$ at 128K, so the realistic 32–80-axis constants and the imposed growing-axis experiment should not be confused.

Nonzero represented integers are in $[1,T^{10}]$ in magnitude (signed where appropriate). Page/scatter scalars are below $4F_{\max}2^k\le4m^2 T^2$; raw collector values are bounded by $4bT$; head outputs remain in their value convex hull after nearest-integer rounding. Key/tag/query components are bounded by $O(m\sqrt m)$, all halves of blended fields are exactly integral. $p=10m+32$ holds these words. Matrices, codes, field parameters and seeds are input independent public descriptions of polynomial-logarithmic size, not writable extra history. The directory is represented by the single shared value at each existing position. This is a trade-off in *polynomial-logarithmic* value width versus number of serial reads, not a new low-rank reconstruction theorem or a fixed FP16/BF16 guarantee.

## 5. What can and cannot currently be proved about the constant-depth boundary

### 5.1 A precise key-only list obstruction (not a raw-input cut)

Take a uniformly random record with independent labels $A_1,\ldots,A_M$ in $[T]$; equivalently take any one position in independently uniform permutations. Let $K$ be a $d_kp$-bit key from any encoder and let $R$ be its public randomness independent of these labels. Suppose a **key-only list decoder** produces from $(K,R)$, for each axis $j$, at most $s$ candidate addresses, and includes the actual label with probability at least $1-\eta$ per axis (allow randomized encoders and arbitrary other prefill computations generating that key).

**Lemma 4.** Necessarily
$$
d_kp\ge M\big[(1-\eta)\log_2(T/s)-h_2(\eta)\big]
\qquad(0\le\eta<1/2).
$$
Here $h_2$ is binary entropy. Proof: condition on $(K,R)$ and on the indicator that the label is not in the list. When it is included, at most $s$ choices remain; otherwise at most $T$. Therefore conditional entropy per label is at most $h_2(\eta)+(1-\eta)\log_2s+\eta\log_2T$, by concavity and monotonicity of binary entropy on $[0,1/2]$. Subadditivity over labels and independence before encoding give the bound on $I(A_1,\ldots,A_M;K\mid R)\le d_kp$. This is a list-size price for a key-only detection rule, not a cut bounding all raw input bits in the shared KV cache. In our regime with $M=m^2$, if $s$ is polynomial-logarithmic and $\eta<1/10$, this conditional requirement is impossible asymptotically: $d_kp/M=O(1)$ while $\log(T/s)$ diverges. It is an exact mathematical version of the original intuition for direct compact address lists.

The decoder in the actual problem need not reconstruct any such list from a record's key. It may read another record's page, use values, exploit attention normalization against many keys, or let head outputs steer later queries. In our sublogarithmic construction the originating record's key is simply a position code; Lemma 4's list property is absent. Thus it does not yield a depth lower bound for $L=2,3$.

### 5.2 Query-independent read sketches and materialized gathers

If a proposed architecture makes all late information available through a table of $R_q$ possible **query-independent predetermined responses**, each of at most $d_vp$ bits, any adaptive choice among those responses can be simulated by giving the table to the decoder. Fix public attribute permutations and independent fair axis-specific bits (or a shared fair bit per record). For each queried bit with per-input error $\varepsilon$, conditional entropy given this table and public coins is at most $h_2(\varepsilon)$, by the binary error indicator. Summing over the independent bits gives
$$
R_q d_vp\ge (1-h_2(\varepsilon))MT
$$
for axis-specific values, and the same bound with $T$ for shared values. This rules out simply using $O(1)$ or polylogarithmically many global **address-independent** sketches to encode dense answers. It does not bound the number of possible query-dependent responses of a real head: scores and nonlinearity can produce exponentially many response functions, and the information measure is on a read table, not the total cache.

For an explicit gather-based tree, requiring that one read materialize $F$ independently variable child pages of at least one bit each makes $F\le d_vp$ necessary by elementary injectivity (or $F=O(d_vp)$ at constant individual error). With polylog width that concrete materialization rule forces $F=\operatorname{polylog}T$. A fan-in tree over $T/b$ leaves, with each ascendant page depending on its descendants via one such gather stage, needs height at least $\log(T/b)/\log F_{\max}=\Omega(m/\log m)$. Our construction achieves that order **for this explicit layered directory mechanism**. This is not a lower bound on constant-layer LastKV: its cross-chunk recurrence may extend actual time computation much further; arbitrary attention can combine, summarize, or encode rather than materialize the child pages. It is not a proof of an unrestricted depth tradeoff, and it gives no impossibility for a more sophisticated sub-$m/\log m$ writer.

### 5.3 Why ordinary cell-probe/chronogram arguments are unsafe

A uniform head ($q=k=0$) with scalar value $(T+1)y_t$ per record and zero query self value returns $\sum_t y_t$ exactly after output rounding; a local parity map computes its parity. All keys, logits and values satisfy the present bounds, including polynomial range. On uniform independent bits, an adaptive algorithm given only individual raw-bit probes has success exactly $1/2$ conditional on any transcript with a bit still unprobed: that bit is still uniform. Thus any randomized per-input success $1-\varepsilon$ requires probability at least $1-2\varepsilon$ of probing all $T$ bits, hence at least $(1-2\varepsilon)T$ expected cell probes. One head computes the same function in one read. This is a self-contained obstruction to identifying a bounded-output softmax read with a bounded number of raw-cell probes. Even an attention weight $1/T$ can carry a decisive bit after scaling and integer rounding. It is not a proof that parity solves multi-axis retrieval. It says that a lower-bound proof that charges arbitrary attention as looking at only the maximum-weight keys or a few literal cells is unjustified.

These three restricted lemmas clarify exactly where an unrestricted constant-depth proof would need a new invariant: it must simultaneously handle arbitrary content-dependent causal writes (noncausal transposition is already enough), cross-chunk depth feedback, dense low-bandwidth-but-global softmax operations, and potentially adaptive queries selecting among the large family of all query vectors. None of the restricted assumptions is silently imposed on the task. We do not know a generalized information-transfer lemma through this typed carrier that rules out $L=2,3$ with the prescribed surplus and ordinary polynomial range.

### 5.4 Fixed-axis comparison: M=L=3 and 4 also escape, with public random spherical addresses

This is a different regime from $M=m^2$, not a solution of $L=3$ with growing axes. In addition to Phase 2's deterministic $M=L=2$ escape at $d_k=2m,A=85m$, the following supplies a concrete **negative result for the proposed fixed-depth architectural comparison at three and four axes**. Take $M=L=3$ or 4, even $m\ge16$ for three and $m\ge20$ for four, the same $T,C,J,B_0=1$, $d_k=2m,A=100m$, $d_v=m$ (only $M$ active payload coordinates), ordinary fixed-point $p=10m+32$ with $m+12$ fractional bits, $D_0=10$, and public prefill randomness with per-input error $<0.05$. The query needs one global read. No record routing, temporary per-layer index, public T-sized codebook or exponential dynamic range is used. It also works without a buffer.

For each axis allocate a block of $n=\lfloor2m/M\rfloor$ coordinates. Choose independent public random affine binary maps from the $m$-bit label to $32mn$ bits, and interpret each $32m$-bit part as the midpoint of a uniform dyadic subinterval of $[0,1]$. For any two different labels, their full words are independent uniform (the affine offset makes each uniform and the nonzero difference maps uniformly). Each part specifies a normal quantile, clipped for numerical safety and approximated as described below. Normalize the resulting real vector and round each coordinate to a $2^{-(m+12)}$ grid. Call the resulting vector $c_j(a)$. These maps have $O(m^3)$ public binary parameters at fixed M; each axis uses an independent map. The record's single key concatenates its M blocks, zero pads the remainder and stores the M bits in values. A query on axis $j$ places $90m\sqrt{2m}\,c_j(u)$ in the corresponding block, rounding the query coordinates to the same grid, zeros elsewhere.

Here are explicit small-word justifications for the finite spherical sampler. Couple each dyadic midpoint to an independent true uniform value inside the indicated interval, for the probability calculation only. Applying the true standard-normal inverse CDF coordinatewise gives a standard Gaussian vector; after dividing by its Euclidean length its direction is uniform on the sphere, by rotational invariance of the Gaussian density. For each label, the probability of some coordinate exceeding $\sqrt{8m}$ in magnitude or of length less than $2^{-m}$ is at most
$$
2n e^{-4m}+(2^{1-m})^n.
$$
The first bound follows from completing the square in the normal moment-generating function and Markov; the second from the bounded density of independent coordinates. Union over the queried axis's at most T distinct labels is less than $10^{-4}$ in the given ranges (even the bound $e>2$ suffices). Put $R=\lceil\sqrt{8m}\rceil$. On $[-R-1,R+1]$ the normal density exceeds $e^{-6m}$ for $m\ge16$. Thus on the good event the midpoint quantile is in this range and differs from the true sampled normal coordinate by at most $2^{-32m} e^{6m}<2^{-22m}$. Computing the clipped midpoint quantile to absolute accuracy $2^{-8m}$ is an ordinary finite local computation: bisect the interval, evaluating the CDF by integrating the Taylor series of $e^{-x^2/2}$ with certified rational remainder. For $x^2/2\le6m$, $100m$ terms suffice since the exponential remainder in magnitude is bounded by $(6m)^{100m}/(100m)!$; the normalization constant may be enclosed by the convergent arctangent series for $\pi$ and a square-root interval. Use CDF interval error at most $2^{-20m}$; an ambiguous comparison already bounds the quantile error by $2^{1-20m}e^{6m}<2^{-8m}$. Thus polynomial-size public descriptions and polynomial-bit multiword pointwise arithmetic suffice; no enumeration of T keys is hidden in the address map. Extremely small or zero computed vectors can be normalized or assigned a default unit vector. On the good event the direction perturbation before coordinate rounding is at most $4\sqrt n\,2^{-7m}$ (use the normalization inequality $\|x/\|x\|-y/\|y\|\|\le2\|x-y\|/\|x\|$ for nonzero vectors). Including final rounding, the direction error is less than $2^{-m/2-10}$. Outside the good event the norms of the rounded normalized vectors are still within the grid-rounding allowance of one. All nonzero coordinates and all head outputs are ordinary fixed-point numbers in the declared polynomial range.

For the uniform sphere in $\mathbb R^n$, $n\ge3$, the first coordinate density is $c_n(1-x^2)^{(n-3)/2}$; this follows by spherical slicing (or integrating the normalized Gaussian in radial and angular coordinates). Integrating it over $[-1/\sqrt n,1/\sqrt n]$ gives $c_n\le\sqrt n$: the unnormalized integrand is at least $(1-1/n)^{n/2}\ge1/2$ there. A cap at dot product at least $1-\delta$ has probability at most
$$
\sqrt n\,\delta(2\delta)^{(n-3)/2}
=\frac{\sqrt n}{2}(2\delta)^{(n-1)/2}.
$$
Conditioning on the query label's direction, each other label independently of that direction has this cap probability (pairwise independent public seeds are sufficient; no joint independence among all distractors is needed). Union over its $T-1$ distinct labels bounds the chance of any collision. Use $\delta=1/64$ for M=3 and $\delta=1/96$ for M=4. The union bound is below $0.046$ respectively for even $m\ge16$ and $m\ge20$; its square is the exact rational expression $T^2 n (2\delta)^{n-1}/4$. For M=3 check the even bases 16,18,20 and advance by six ($n$ increases by four); for M=4 advance by two ($n$ increases by one). The monotone ratios certify all subsequent cases. Together with the Gaussian coupling bound, failure is below $0.05$ for any fixed input and query.

On the good event, ideal target score is $90m$, every other score is at most $90m(1-\delta)$, and each actual rounded score differs from its ideal by less than $m/1000$: use the direction error in the preceding paragraph, the unit norms, and the coordinate query-rounding error at scale $1/\sqrt{2m}$. Thus logit gap exceeds $0.9m$. The dummy self key zero is also separated. Even on bad seeds all rounded keys have near-unit block norms, so the absolute score stays below $100m$. Total relative nontarget mass is at most $2^m e^{-0.9m}<1/8$ for $m\ge16$ (raise to power ten and use $e>27/10$). Thresholding the desired value coordinate at $1/2$ gives the exact bit on the good event, independent of all other payloads. Every ordinary local/deep cache has the same record fields, so the previous blend is exactly identity. A typed frozen YOCO read needs just one cross-decoder layer. The Full-KV controls trivially succeed at M=L using separate per-axis keys; these shared escapes show that M=L=3 and 4 cannot witness the sought strict separation in the mathematical model with public randomness.

This proof makes no claim that standard trained checkpoints sample Gaussian address maps or have such public randomness; it concerns worst-case expressivity with randomized per-input error, exactly the allowed error convention. It does not show success for an unbounded number of axes at fixed L or resolve higher fixed M. The finite codebook is generated locally by a public affine seed, not stored as arbitrary T learned output vectors.

## 6. Verdict and precise remaining target

| Regime tested | Decision |
|---|---|
| $M=m^2,L=2$ or 3, all legal causal writers and adaptive heads | Neither escape nor lower bound proved. |
| $M=m^2,L=O(m/\log m)$ | **Explicit escape** at $d_k=2m,A=100m$, both payload models, ordinary integer range and polylog value width. |
| $L=o(m/\log m)$ including fixed L | Unresolved; explicit gathers alone do not attain it. |
| Fixed $L=M=2$ versus matched Full KV | No universal lookup separation; Phase 2 already solves the task. |
| Fixed $L=M=3,4$ at the same constants | Randomized exact-bit recall on good seeds, per-input error $<0.05$ (§5.4); no strict separation. |
| Higher fixed $L=M$ | No general ceiling or strict class comparison proved. |
| Typed full-prefill YOCO | Same sublog upper; bounded-window implementation not covered. |

The most concrete next technical fork is either to find a writer that uses recurrence to **construct** multi-scale pages in fewer per-token layers *and* a decoder that queries many scales without materializing them, or to prove a causality-sensitive lower bound that remains valid under exactly those possibilities. Neither the previous key-capacity conjecture nor the new depth optimality conjecture is established. This report does not assign an academic grade, claim that standard LLM weights implement the directory, or package a paper prematurely.

**Reproducibility:** run the adjacent standard-library check_phase4.py. It checks finite exact code/softmax envelope constants, mixed-radix wildcard placement and causal readiness, packet-format and width budgets, and all queries in small independent/shared-payload instances, and the finite cap and rounding constants of the fixed-axis spherical escape. The analytic proofs, not a large test count, carry the asymptotic conclusions. Only these two Phase 4 files are added.
