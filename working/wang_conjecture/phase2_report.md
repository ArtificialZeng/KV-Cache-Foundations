# Wang Phase 2 — dense-trace separation via independent cycle-length blocks

**Regime and verdict: DENSE GAP CLOSED for singleton query-only B; DENSE SHORTCUT FOUND for charged-side C; exact general product lower bound for B, but general larger-cache optimum still partially open.** Use precisely Model R of Phase 1: $n\ge16,\ 1\le k\le\lfloor n/4\rfloor,\ 1\le s\le n,\ b=Hmp\ge1,\ a=\lceil\log_2 n\rceil,\ B=\lceil a/b\rceil$, persistent state $D=p\lceil(4a+4b+16)/p\rceil$ bits; all non-query tokens may attend to the shared subset in every layer and update/retain their wide states; no additional restriction on local computation, addressing, or model weights. Controller B sees only its query transcript ($c=0$); C gets the same plus $c\ge1$ charged trace-local bits per round as in Phase 1. Randomized per-input error $0\le\varepsilon<1/3$, independent random tapes, worst-case layer bound. The new block theorem applies for $k\ge8192$ (thus $n\ge32768$), all $s,b$, and gives randomized message lower bound $\Omega(k\log k)$; it combines with Phase 1 to prove $L_B^*=\Theta(kB)$ for $s=1$ uniformly for $n\ge16$, and $L_B^*=\Omega(\lceil k/s\rceil B)$ for **every** cache size. In the canonical $n\ge32768,\ k=\lfloor n/4\rfloor,\ s=1,\ H=m=1,p=4$, this is $\Theta(n\log n)$ at $c=0$, whereas **one bit** of trace-local side communication per round gives $\Theta(n)$ at $c=1$. For all $s$ in the dense $k=\lfloor n/4\rfloor$ regime with fixed $b=O(1)$, $c\ge1$ has matching rate $\Theta(n/s+B)$; B's sharp larger-cache optimum is not asserted. All results are in the repaired Model R, not the literally defective state capacity of Wang v1, and all complexity transitions are analytic, not numerical inference from small checks.

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## 0. Phase 1 corrections

The two reviewer requests are implemented in the existing two working files. The full controller now chooses the public discovery budget
$$
L_{\mathrm{disc}}=\min(k,\lceil n/s\rceil)
$$
before the input is given. Chain-following pads by re-reading an already exposed row on early cycles, while scanning consumes exactly its public batch count. Both have already touched $u=z_{k-1}$. At the next $B$ fixed public layers the chosen singleton is always $u$; its raw value $\pi(u)=z_k$ is serialized by the layer-indexed value projections. No off-chain address code or data-dependent transmission boundary remains in that construction. The analogous final stage of the charged serial algorithm uses its already-touched predecessor. The literal escaped newline typo was fixed. No Phase 1 theorem or numerical constant changes.

## 1. Counterexample hunt first

There is a real dense shortcut for C, even if $c=1$.

### 1.1 Charged scan-and-readout (no unseen data, no free addresses)

Let $c\ge1$. For exactly $\lceil n/s\rceil$ public layers choose predetermined batches of at most $s$ original rows, retain the raw records, and let the query ignore these messages. The trace-local helper now sees the entire map as allowed in C. Compute $u=z_{k-1}$ locally. In the next $\lceil a/c\rceil$ public layers send its successive $c$-bit slices to the controller, selecting a previously touched singleton and ignoring its attention during this transmission. After that, select the already-touched row $u$ for the next $B$ layers. As in the D1 fix, ordinary singleton attention returns the narrow slices of $\pi(u)$; only the query's attention channel supplies the actual readout. The query need not see the helper's bits. This is a fixed layer schedule and no auxiliary token is used.

Consequently
$$
L_C^*\le \min\left(kR+B,\ \lceil n/s\rceil+\lceil a/c\rceil+B\right),
\quad R=\lceil a/(b+c)\rceil .
\tag{Scan}
$$
The first term is Phase 1's unchanged charged serial construction. For $s=1,b=4,c=1,k=\lfloor n/4\rfloor$, the scan term is $n+a+B$, a linear-depth bound regardless of the input permutation. With fixed $b$ and $c\ge1$, $\lceil a/c\rceil=O(B)$. Combining the full-controller lower bound in Phase 1 with (Scan) gives, for any $1\le s\le n$ and $k=\lfloor n/4\rfloor$,
$$
\boxed{L_C^*=\Theta(n/s+B)\qquad (b=O(1),\ c\ge1).}
\tag{C-dense}
$$
Indeed $\min(k,n/s)\ge n/(5s)$ for $n\ge16$. The lower holds for randomized constant error, the upper is exact deterministic. More generally, whenever $k\ge\gamma n/s$ for a fixed positive $\gamma$ and $\lceil a/c\rceil=O(n/s+B)$, the same matching rate follows. For variable large $b$ and/or other intermediate $k,s,c$, (Scan) is a new upper bound; it need not coincide with the lower.

This shortcut is NOT valid for B: its controller cannot compute $u$ by looking at the recorded raw rows even after visiting them, unless that information has actually passed through the query channel. We therefore tried to find a way to implement a similar shortcut by distributed token collaboration without an auxiliary channel. The next reduction and proof rule that out for singleton cache, independently of local state or processing tricks.

### 1.2 What shared attention can broadcast

Fix an independent random tape (including input-independent parameter randomness). When the cache is a singleton, each head's ordinary softmax weight is exactly 1. All recipients see the same rounded value of that head, independently of their own query. If the set is empty, the head output is the fixed zero. A public participation mask, if used, only replaces some of those messages by a public zero; it supplies no new private message. Thus the original singleton model with ALL tokens allowed to update, broadcast, and collaborate is simulated as follows:

* Store one central transcript of the selected addresses and the common at-most-$b$-bit value broadcasts.
* For every token $i$, its actual state at the beginning of a layer is a deterministic function of its own original row $(i,\pi(i))$, the public random tape and the previous common transcript. This follows by induction from the local update, even if that token has never been selected.
* The query-only selector's choice is a function of its query state, hence of the transcript and public data. Reveal only the selected token's next $b$-bit value. Given the previous transcript this reveal is an arbitrary function of that token's original row, not of any hidden other original row.
* The final query state and answer are functions of this transcript and the independent tape.

The simulation is an **upper bound on the model's information power**, granting the selected token arbitrary row-local adaptive bit questions. It is not a two-way equivalence assertion: communicating an arbitrary question to the row for free might itself be infeasible with the prescribed token width. A lower bound against the simulation still applies to Model R. There is no assumption that the non-query token is frozen, that it contains only its raw pointer, or that its memory is small. If the state is wide, the simulator runs the full update on that wide state; the common transcript is sufficient to reconstruct it.

For general $s$ and B, use a different transcript revealing **every selected projected key and value**, across all heads, before attention. This costs at most $2sb$ bits per layer. Given this transcript a non-query token's own query is determined by its original row and previous transcript; it can compute the exact recipient-specific softmax and all local state updates. Its next K/V projections, when selected, are functions of only its row and the transcript. The controller's next choice is determined by the reconstructed query state. This yields the same row-local simulation at the larger stated communication cost. Selected projections of the public query token or a public row add no private data. This charges all information from non-query collaboration and does not smuggle in a restriction on local memory.

**Exact consequence (fiber lemma).** For either transcript, fix the independent tape and a complete transcript $\tau$. For each row $i$, let $A_i(\tau)$ be the set of possible successor labels satisfying all its revealed local projections/answers given the appropriate prefixes of $\tau$. The full compatible-permutation set is precisely
$$
\{\pi\in S_n:\ \pi(i)\in A_i(\tau)\ \forall i\}.
\tag{Fiber}
$$
The forward inclusion is immediate. Conversely, for any satisfying input, induct over transcript prefixes: all local state reconstructions, selected addresses, answers and computed query states reproduce the fixed prefix. No hidden other row is needed. This is a **row rectangle intersected with the permutation promise**, not independent rows under a uniform global permutation. Our hard distribution below deliberately creates independent *permutation blocks*, for which the intersection does factor. Both adaptive addresses and arbitrary nonlinear local computations are allowed.

## 2. New randomized dense lower bound: independent cycle-length blocks

We need a construction whose endpoint reveals joint uncertainty **even after the trace has covered every row**. Directly conditioning on a single uniform n-cycle cannot do this (see §4 below). The replacement is a direct-sum distribution with independent internal permutations. The final output of the one pointer task will determine their **sum of cycle lengths**, not a vector of individually requested outputs. A signed determinant argument forces a little ambiguity in each cheap block; the independent ambiguities accumulate and prevent high-probability exact recovery of that single output. This is not a zero-error argument.

### 2.1 Row-local embedding into the same pointer-chase problem

For any $k\ge8192$ choose $h$ the largest power of 2 with $8h^2\le k$, and $w=\lfloor k/h\rfloor$. Then $h\ge32,\ w\ge 8h\ge256,\ wh\le k$, $wh\ge k/2$, and $\log_2 h\ge\frac14\log_2 k$. No asymptotic threshold is hidden. In the canonical $k=\lfloor n/4\rfloor$ case this construction starts at $n=32768$.

Partition the first $wh$ vertices into $w$ consecutive labeled blocks $U_i$ of size $h$ with entry $e_i$, taking $e_1=1$. Leave $n-wh$ public tail vertices, with start $t_0$. Independently choose permutations $\sigma_i:U_i\to U_i$. For each row $x\in U_i$, define its public graph edge by a purely local relabeling:
$$
\pi(x)=
\begin{cases}
\sigma_i(x),&\sigma_i(x)\ne e_i,\\
e_{i+1},&\sigma_i(x)=e_i,\ i<w,\\
t_0,&\sigma_i(x)=e_i,\ i=w.
\end{cases}
$$
The known tail runs in its public order and its last edge goes to $e_1$. Precisely one edge into each block entry has been replaced; thus all vertices still have indegree and outdegree one and $\pi$ is a permutation on exactly $n$ vertices. Every embedded input row depends on a single row of a single $\sigma_i$; there is no nonlocal precomputation, no added workspace token, and no new side channel.

Let $\ell_i$ be the length of the cycle of $e_i$ under $\sigma_i$. The orbit from $e_1$ visits that cycle of block 1 and exits into block 2 after exactly $\ell_1$ edges, and so forth. It reaches the tail start after $\ell=\sum_{i=1}^{w}\ell_i\le wh\le k$ edges. The public tail length is $n-wh\ge3k$, so the output at step $k$ is *exactly* its vertex at offset $k-\ell$, without wraparound. Different integer sums give different output labels. This handles shorter cycles, incomplete final block (the unused $k-wh$ is absorbed into the tail offset), and arbitrary $n\ge4k$. The only task is the original output $\pi^k(1)$.

In each block use the independent prior:
- with probability $1/2$, a uniformly random single $h$-cycle (“positive”);
- with probability $1/2$, a uniformly random permutation with sign opposite to that of an $h$-cycle (“negative”).

Every negative has $\ell_i<h$, and every positive has $\ell_i=h$. There are $(h-1)!$ positives and $h!/2$ negatives. These counts follow by fixing the entry as the start of the cyclic ordering and by pairing each permutation with a fixed transposition, respectively.

Fix any deterministic row-local transcript simulator from §1, allowing completely arbitrary adaptive row functions. On a given transcript, let $A_i$ now denote the block's $h\times h$ binary matrix of allowed successor pairs on its original labels (pull back the row sets of (Fiber) through the public relabeling). Conditional on the transcript, the $w$ block permutations are **independent** with their respective priors restricted to the allowed matchings of $A_i$. This follows by applying (Fiber) to the row-local embedding and the independent block prior. It remains true when the selection of which block to ask next depends on all earlier blocks.

### 2.2 Determinant certificate: cheap positive fibers cannot be too pure

For an $h\times h$ binary matrix $A$, let $C(A)$ count its allowed $h$-cycles, and $D(A)$ count its allowed permutations of opposite sign. These are counts of the positive and negative supports above, not all same-sign permutations. The determinant expansion gives
$$
D(A)\ \ge\ C(A)-|\det A|
\ \ge\ C(A)-h^{h/2}.
\tag{Det}
$$
For completeness, write the determinant as the signed sum of the allowed permutations; every $h$-cycle has the same sign $(-1)^{h-1}$, and there may be further same-sign matchings in addition to the cycles. The determinant equals the difference between the two sign-class counts. Orthogonalizing its row vectors shows its absolute volume is at most the product of their Euclidean lengths; each binary row has length at most $\sqrt h$. This proves (Det) without importing a communication lower bound.

Write $p_i=\Pr[\sigma_i\text{ is positive}\mid\tau]$. Whenever $C(A_i)\ge2h^{h/2}$, we have $D(A_i)\ge C(A_i)/2$, whence the two prior normalizers imply
$$
\frac{1-p_i}{p_i}
 =\frac{D(A_i)/(h!/2)}{C(A_i)/(h-1)!}
 \ge \frac1h .
\tag{Odds}
$$
In particular both the positive mass and the negative mass are at least $p_i/h$. Notice the $1/h$, not a constant: a determinant argument on **one block alone** would not prove a constant-error lower bound. The following amplification uses the *independent cycle-length sum of a single input*, not repeated invocations at smaller error.

### 2.3 Light-block counting, even with adaptive questions

Let $T$ be a worst-case cap on the total number of revealed message bits in the row-local simulator; we prove that small $T$ forces failure for the fixed independent prior. Set $q_0=h\log_2 h/8$ (integer since $h$ is a power of two at least 32). A block is light if at most $q_0$ revealed bits came from rows in that block. Other rows and public rows may consume additional bits. Suppose
$$
T\le wq_0/16.
\tag{Low}
$$
There are then at most $w/16$ heavy blocks on every transcript.

Fix the tape and **all other block inputs**. For block $i$, give its adaptive sequence of local reply bits to a simulator. With the other inputs fixed these bits reconstruct the entire transcript, including the adaptive allocation of future queries to this block. Complete sequences of length at most $q_0$ have fewer than $2^{q_0+1}$ possible strings; this bound does not require the queried addresses to be known in advance. Each string with a light block and $C(A_i)<2h^{h/2}$ contains fewer than $2h^{h/2}$ positive inputs of block $i$. Hence for a uniform positive block input the probability of such a rare fiber is at most
$$
\frac{2^{q_0+2}h^{h/2}}{(h-1)!}\le\frac1{128}\quad(h\ge32,\ h\ \text{a power of 2}).
\tag{Rare}
$$
The assertion at 32 is the exact integer inequality checked in the script. For $h\ge64$ use the integral bound
$\log_2((h-1)!)\ge h\log_2 h-h\log_2 e-\log_2 h$
(from $\sum_{j=1}^h\log j\ge\int_1^h\log x\,dx$ and discarding a positive term). Since $\log_2 e<3/2$, the exponent of the left side in (Rare) is at most $-3h\log_2 h/8+3h/2+\log_2 h+2\le-40$. This proves the claimed finite threshold. Conditioning on the other block inputs was only for this counting argument; it grants no such information to the model. Averaging over them and the independent tape preserves the estimate.

### 2.4 Posterior uncertainty accumulates; constant error is impossible

Let $P$ be the number of genuinely positive blocks in the input; initially $P\sim\mathrm{Binomial}(w,1/2)$. Conditional on a transcript and a fixed tape, $U=\sum_i p_i=\mathbb E[P\mid\tau]$. The law of total variance gives $\mathrm{Var}(U)\le w/4$, so
$$
\Pr[U<w/3]\le9/w.
$$
Let $V=\sum_{i:\text{light},\,C(A_i)<2h^{h/2}}p_i$. The tower property and (Rare) imply $\mathbb EV\le w/256$, hence $\Pr[V>w/16]\le1/16$. These estimates are valid for every fixed tape: the prior is independent of it. Condition (Low) deterministically bounds the total positive posterior mass of heavy blocks by $w/16$.

Call a block good if it is light and its positive fiber count is at least $2h^{h/2}$. On the good-transcript event $U\ge w/3,\ V\le w/16$, we have
$$
\sum_{i:\mathrm{good}}p_i\ge w/3-w/16-w/16=5w/24.
$$
The event has probability at least $1-9/w-1/16\ge231/256>7/8$ since $w\ge256$.

Fix such a transcript. The conditional block lengths are independent by (Fiber). For each good block, let $\eta_i=p_i/h$. By (Odds) its conditional law assigns at least $\eta_i$ mass to $h$ and at least $\eta_i$ mass to lengths less than $h$. Represent that law as a mixture: with probability $2\eta_i$ mark the block active and draw a fair coin between $h$ and an independent draw from its negative-length conditional distribution; with the complementary probability sample the residual probability law. Subtracting these masses is valid by (Odds), and mixture choices may be independent across blocks. The probability no block is active is at most
$$
\prod_{i:\mathrm{good}}(1-2\eta_i)
\le \exp\left(-\frac2h\sum_{i:\mathrm{good}}p_i\right)
\le e^{-5w/(12h)}
\le e^{-10/3}<1/16 .
$$
If at least one is active, condition on which are active, on the sampled negative alternatives, and on every other coin except the first active block's fair coin. The total length sum now has two distinct possible values with probability $1/2$ each. Thus the conditional success probability of **any** guess determined by the original transcript is at most $1/2$ under that further conditioning. No independence of the *algorithm's selection policy* is assumed; the independence used here is the posterior factorization of our block distribution.

On a good transcript the failure probability is therefore at least $15/32$. On all transcripts/tapes the average failure is more than
$$
(7/8)(15/32)=105/256>1/3.
$$
A model with error below $1/3$ on every input cannot have (Low). The output task reveals the length sum as proved in §2.1, so a correct pointer answer would recover that sum. This is a randomized constant-per-input-error lower bound by averaging over a single fixed hard input distribution. No amplification or success assumption on subproblems occurs.

We have proved the following explicit **dense-trace direct-sum theorem** for row-local message protocols:
$$
\boxed{
T> wq_0/16 \ \ge\ k\log_2 k/1024
\quad(n\ge4k,\ k\ge8192,\ \varepsilon<1/3).
}
\tag{Dense}
$$
Indeed $wh\ge k/2$ and $\log_2 h\ge\log_2 k/4$. It does not involve the trace-support size. The proof uses the uncertainty of many independent length blocks and the fact that their single sum is the actual output, not a demanded multi-output vector. It remains valid when **every** row has been touched.

## 3. Consequences for original Model R controller B

### 3.1 Complete singleton theorem, dense and sparse together

By the singleton transcript simulation, $T\le bL$, hence (Dense) gives
$$
L_B^* > \frac{k\log_2 k}{1024b}\qquad(s=1,\ k\ge8192).
$$
The exact upper $kB$ is the same fixed-layer serial singleton bit-read algorithm from Phase 1. The latency bound $L_B^*\ge k/4$ and final-output bound $L_B^*\ge B/4$ also apply. In the canonical dense regime $k=\lfloor n/4\rfloor,\ n\ge32768$, $\log k=\Theta(\log n)$, establishing matching $L_B^*=\Theta(n\log n/b+n)$ (or $\Theta(n\log n)$ at fixed $b$). This holds for randomized per-input error $<1/3$ and exact deterministic algorithms alike.

In fact the whole $s=1$ range is closed. Let $g=\log_2 n$. For $kB\le\sqrt n$, the optimal depth satisfies this inequality by the serial upper. Phase 1's trace-count result (Q') with $c=0,s=1$ gives $bL\ge (k-1)g/2-1\ge kg/8$ for $k\ge2,n\ge16$. If $kB>\sqrt n$, $n\ge65536$, and $k\ge8192$, note that $\log_2 B\le \log_2(2g)\le g/3$ for $g\ge16$. Consequently $\log_2 k>g/6$ and (Dense) gives $L=\Omega(kg/b)$. When $k<8192$ or $n<65536$, $k<16384$ and the uniform output bound absorbs this fixed numerical range (at $k=1$, it suffices directly). If $b\ge a$, $B=1$, the latency lower $\Omega(k)$ suffices. Ceilings only change universal constants. Thus
$$
\boxed{L_B^*(n,k,1,b)=\Theta(kB)\quad\text{for all } n\ge16,\ 1\le k\le n/4,\ b\ge1.}
\tag{B-singleton}
$$
For example, universal lower constant $1/200000$ times $kB$ is conservative across the explicit finite cutoff; in the dense main family the direct bound above is much more informative. This refutes the proposed $O(n)$ dense shortcut at constant $b$ in controller B, with unrestricted collaboration, not just for a single predetermined serial program.

### 3.2 All cache sizes: query-only product conjecture proved, though not the exact optimum

For $s>1$, the row-local K/V transcript simulation costs at most $2sbL$. Thus (Dense) implies
$$
\boxed{L_B^* > \frac{k\log_2 k}{2048\,s b}
\quad(k\ge8192,\ 1\le s\le n).}
\tag{B-general}
$$
Combine (B-general) with the Phase 1 trace bound and the latency/output bounds to obtain the **full-range product lower bound for the repaired query-only class B**:
$$
\boxed{L_B^*=\Omega\left(\left\lceil k/s\right\rceil
                             \left\lceil\log_2 n/b\right\rceil\right).}
\tag{Product-B}
$$
Here is a complete regime split. If $k\le s$, the output bound suffices. If $b\ge a$, $B=1$, and the latency bound $\Omega(\min(k,n/s))$ plus the output bound suffices since $k\le n/4$. Otherwise $k>s,\ b<a$. For $n\ge65536,\ k\ge8192$, if $skB\le\sqrt n$, the serial upper and (Q') imply $bL\ge kg/8$. If $skB>\sqrt n$, then $k^2B>\sqrt n$, and $\log_2 B\le g/3$ gives $\log_2 k>g/12$. Apply (B-general):
$$
L> kg/(24576sb).
$$
Since $b<a$ and $k>s$, $\lceil k/s\rceil B\le4kg/(sb)$. The remaining bounded range $k<8192$ or $n<65536$ is covered by the output bound, with $k<16384$. A universal constant $10^{-5}$ in (Product-B) is therefore valid. The original paper's small-cache assumption $s\le\sqrt n/4$ is not needed for this query-only lower.

In particular this settles the repaired **lower-bound** conjecture for controller B, including its larger-cache extension, whereas the intended full-locality Conjecture 3.1 remains false. It does NOT validate the claimed Wang upper bound. In the dense regime $k=\lfloor n/4\rfloor$, the lower is $\Omega(n\log n/(sb)+n/s+B)$ up to constants, but the currently proved generic B upper remains $kB$. For example when $b=4$ and $s$ grows, the gap is genuine; the singleton proof does not supply an $s$-parallel upper bound. The Phase 1 sparse optimum $\Theta(kB)$ is still sharper than (Product-B) when its condition holds.

### 3.3 Charged helper in the dense regime

For $c=0$, the previous two subsections apply. For $c\ge1$, the helper can introduce arbitrary joint functions of exposed rows in its message. Hence its transcript fiber is no longer a product of row constraints, and (Dense) cannot be asserted with $b+c$ in place of $b$. Indeed the scan-and-readout shortcut explicitly disproves that extrapolation for $k=\lfloor n/4\rfloor,\ s=1,\ b=4,\ c=1$.

The conclusions are sharp in that canonical case:
$$
\boxed{
L_B^*(n,\lfloor n/4\rfloor,1,4)=\Theta(n\log n),\qquad
L_C^*(n,\lfloor n/4\rfloor,1,4,1)=\Theta(n).
}
$$
It is the **source** of the added bit (computed by the trace-local helper on all already exposed rows), and not just the numerical increase from four to five bits, that changes the rate. For fixed $b$ and dense $k$, C is matched for every $s$ by (C-dense). For intermediate $k,s,b,c$ use (Scan), the Phase 1 sparse matching theorem and the general lower bounds (L), (Q') of Phase 1. We do not claim a uniform closed form for C outside these regimes, particularly when $\lceil a/c\rceil$ dominates the cheap large-cache scan and sparse control does not apply.

## 4. Limits of transcript arguments and of larger-cache collaboration

The success of the block argument hinges on factorizing a transcript **at the row-message level**, and on choosing the independent block mixture rather than a sole random n-cycle. It is important to state precisely why certain tempting substitutes are false.

1. **One cycle and mere entropy.** Under the uniform n-cycle prior, fix a set $P$ of size $k$ including seed 1 and a target $v\notin P$. Use only the row predicates $\pi(P)\subseteq(P\setminus\{1\})\cup\{v\}$. By permutation, the sets are equal. Every n-cycle satisfying these predicates exits P at step $k$, with target $v$. Yet there are $(k-1)!(n-k-1)!$ such n-cycles (order P after 1, then v, then the complement). Thus the probability of this large correct-on-cycles fiber is $1/[(n-1)\binom{n-2}{k-1}]$, only exponentially small in $n$, not $n\log n$. The same fiber includes permutations with shorter starting cycles; this is not an algorithm for all permutations. It refutes a naive claimed $2^{-\Omega(n\log n)}$ upper bound on correct n-cycle fibers alone. Our independent blocks impose a balanced positive/negative prior explicitly and amplify the resulting uncertainty within one single pointer answer.
2. **Query attention output is not itself a row rectangle for $s\ge2$.** With two selected rows, each emitting a bit as value 0 or 2, both keys zero, a uniform mean of 1 tests that the bits differ. At rows 1 and 2, take successor labels from disjoint sets $\{1,2\}$ and $\{3,4\}$ and use even-label indicator. All four combinations extend to permutations. Two off-diagonal combinations give mean 1; the cross combinations do not. This already destroys a row-product fiber, even without any previous token collaboration. Our remedy is disclosure of **every selected K/V projection**, not a false factorization of the query output. The cost $2sb$ is why the general lower divides by $s$.
3. **Finite shared-response table, but with joint constraints.** Fix a layer, selected K/V and head. Its rounded response depends only on the current query vector from an alphabet of at most $2^{mp}$ possible queries. Thus the entire response function at one head can be serialized in at most $mp\,2^{mp}$ bits, and all heads in at most $b\,2^{mp}$ bits. Given this table, every token's next state can be computed locally using its original state and query, including all non-query recipients. This is a useful cap on the shared broadcast signal when $b$ is fixed and $s$ large. But the table is a **joint** function of selected rows. It does not yield the row-wise restriction structure needed by the determinant and block posterior proof. Granting it as a new oracle or forbidding those recipients would change the problem. A matching larger-cache B bound would need to control these joint response fibers or construct a genuine multi-recipient compressed parallel lookup algorithm. Neither is furnished by the row-local theorem.
4. **Charged helper destroys row factorization even for $s=1$.** A single bit may summarize an arbitrary trace-local joint predicate. After a dense scan it computes the final predecessor, transmitting only $a$ bits in total. The sparse-trace bound still applies because the helper's additional transcript was counted in Phase 1; the dense shortcut shows that extending the row-local argument to that controller would be false.

These are mathematical distinctions, not restrictions imposed to make a lower bound provable. Every non-query token may hold its full Model R state and participate normally in all of the simulations above.

## 5. Primary-source comparison and honest scope

The primary problem and model remain [Wang, arXiv:2604.17935v1](https://arxiv.org/html/2604.17935v1), Definition 2.1, Definition 4.6, Remark 4.13 and §8; we use the repaired Model R already fixed in Phase 1, not the literal vacuous low-bandwidth model. The context of unrestricted interaction is important: [Fischer, Oshman, Rosen and Roth, *Pointer Chasing with Unlimited Interaction*, arXiv:2508.19158v1](https://arxiv.org/abs/2508.19158) studies a two-party whole-function model and reports a randomized lower bound of order $k\log(n/k)$, which becomes linear in its dense range. [Zhang, *Settling Nondeterministic Communication Complexity of Graph Connectivity*, arXiv:2610.32346v1](https://arxiv.org/abs/2610.32346) treats different graph communication problems and error regimes. These results neither give nor contradict our row-local transcript theorem. We do not solve the unrestricted two-party pointer-chasing problem or claim a lower bound against arbitrary whole-input communication. No theorem from those papers, from CPW or from Wang's refuted step $(\star)$ enters the proofs here. The determinant expansion is classical; the input embedding, block mixture/direct-sum use, and architecture simulation are derived explicitly. Priority claims beyond the audited scope are not made.

## 6. Verdict and next minimal unresolved target

| Controller / regime | Phase 2 result |
|---|---|
| B, singleton, any $n,k,b$ in stated range | Matching $\Theta(kB)$, randomized constant error. Canonical dense logarithmic gap closed. |
| B, arbitrary $s$ | Product lower bound proved for all $s$, including the original large-cache extension in the query-only repaired model. Sparse matching as in Phase 1. Dense $s>1$ exact optimum remains open; lower (B-general), serial upper, potential joint response-table algorithms. |
| C, $c\ge1$, canonical dense and fixed $b$ with any $s$ | Matching $\Theta(n/s+B)$, including one-bit side channel. |
| C, arbitrary $s,k,b,c$ | (Scan), previous sparse theorem and Phase 1 lower bounds. No claim of full matching in the intermediate regimes. |

The counterexample-first test reveals a true sharp difference in the canonical dense case: adding a single trace-local bit per layer changes the asymptotic depth for fixed $b$ from $n\log n$ to $n$. The randomized direct-sum theorem closes the logarithmic gap **without turning off non-query collaboration**. For the next phase the interesting unresolved task is the many-row shared-response-table problem, where K/V disclosure costs $2sb$ bits while a whole response table can be much smaller but no longer factorizes. Do not extrapolate the singleton formula to that case.

Reproduce with  `python3 check_phase2.py` (standard library). Tests check block encoding including non-Hamiltonian cases, determinant signs/counts, exact rarity/failure constants, posterior factorization under adaptive row queries, a two-row nonrectangular response fiber, and fixed charged scan schedules. They are small finite checks, not a substitute for the analytic proof. The two Phase 1 files were patched only for D1–D2. No Study VI, PDF, historical study edits or root README changes.
