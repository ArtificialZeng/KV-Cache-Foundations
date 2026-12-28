# Wang Conjecture 3.1 — state-capacity audit and a trace-local refutation

**Regime and verdict: REFUTED for the non-vacuous full-locality repair; SHARP DICHOTOMY on the stated sparse-trace regime; general query-only optimum unresolved.** Literal [Wang v1, Definition 2.1](https://arxiv.org/html/2604.17935v1) fixes the entire token state to $mp$ bits, making its exact low-bandwidth task impossible. Model R below makes the minimal capacity distinction needed by the paper's intended bit-serialized lookup: retain the explicit raw row and a persistent $\lceil\log_2 n\rceil$-bit pointer/accumulator (explicit padded persistent capacity $D=p\lceil(4a+4b+16)/p\rceil$ bits per token, with $a,b$ defined below), while each head still communicates at most $mp$ bits per layer and the query receives no free cache-index channel. There is **no** repair retaining the paper's locality condition that also validates its claimed Theorem 3.2 upper bound in all regimes; a new round lower bound below proves this incompatibility. We analyze (a) full trace-local, (b) query-only, (c) query-only plus a precisely charged $c$-bit per-round trace-local side message. For all integers $n\ge n_0=16$, $1\le k\le\lfloor n/4\rfloor$, $1\le s\le n$, positive integers $H,m,p$, write $a=\lceil\log_2 n\rceil,\ b=Hmp,\ B=\lceil a/b\rceil$; both deterministic exact and randomized per-input error $0<\varepsilon<1/3$ are covered by the stated lower bounds. The original small-cache domain restricts $s\le\sqrt n/4$; the full-locality refutation lies strictly within it: $n=2^{4r},k=2^r,s=H=m=1,p=4,r\ge2$ (actual starting threshold $n_0=256$, $b=4$, $B=r$, $s2^{mp}=16$, no tiny-controller assumption), with depth at most $k+B$ instead of the conjectured lower order $kB$. For (b)/(c) we obtain matching depth order when $s[k\lceil a/(b+c)\rceil+B]\le\sqrt n$ (use $c=0$ for query-only); outside this range we give explicit finite lower and upper bounds, not a purported complete solution. A concrete synthetic in-range test is $n=4096,k=64,s=H=m=1,p=4,L=67$; the exact full controller succeeds and the uniform-cycle query-only success upper bound is below $1/4000$. All results are self-contained in the repaired finite-message attention model, not claims about trained LLMs, literal impossibility as a vacuous victory, or a new monograph.

**Research note author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## 1. Consistency audit before any lower bound

Primary text: [Xiao Wang, *How Much Cache Does Reasoning Need? Depth–Cache Tradeoffs in KV-Compressed Transformers*, arXiv:2604.17935v1](https://arxiv.org/html/2604.17935v1), 20 April 2026. We distinguish the published preprint's precise statements and their proposed interpretation; no external lower bound is imported.

| Primary item | Exact mathematical content relevant here |
|---|---|
| Def. 2.1 | One shared cache subset of at most $s$ token positions per layer; head outputs and token states drawn from a finite alphabet; fixed per-token state dimension $m$; local MLP computation unrestricted. |
| Def. 2.4 | Input is one permutation $\pi$ on $[n]$, row $i$ holds $(i,\pi(i))$; extra query position 0 starts the chain at 1; output $\pi^k(1)$; $n\ge4k$. |
| Def. 4.6 | Controller may inspect the representations at **all previously touched positions**, not just the current query or the currently selected cache. |
| Lemma 4.2 | At most $2^{BHmp}$ possible query states after $B$ layers from a fixed query state. Its proof expressly acknowledges the simultaneous absolute cap $2^{mp}$. |
| Prop. 4.4 | Claimed unconditional max-bound (cache-reachability and query-output information). |
| Thm. 3.2, §4.5 | Serial and windowed pointer doubling upper bound with bit serialization: $O(\min(k,\lceil k/s\rceil\lceil\log_2(2s)\rceil)\lceil\log_2 n/(mp)\rceil)$. The paper explicitly says its upper algorithm satisfies locality in the paragraph following Def. 4.6. |
| Conj. 3.1 | Product lower bound $\Omega(\lceil k/s\rceil\lceil\log_2 n/(Hmp)\rceil)$ for $s\le\sqrt n/4$. |
| Remark 4.13, §8 | Full-trace endpoint inclusion inequality $(\star)$, query-only partial analysis under a tiny state-coverage condition, and larger-cache extension. |

### 1.1 Literal input/output capacity

The decisive clause of Definition 2.1 is
> “Representations $X^{(\ell)}_{i}\in\mathcal{Q}_{p}^{m}$”

with $|\mathcal Q_p|\le 2^p$. It bounds the **entire** state, not just the message entering its residual. Even with arbitrarily many layers,
$$
|\{X_0^{(L)}(\pi):\pi\in S_n\}|\le 2^{mp}.
$$

Every output $v\in[n]$ is possible for the same fixed starting token: for $v\ne1$, prescribe a path of $k$ edges from 1 to $v$ with distinct vertices and extend to a permutation; for $v=1$, use a cycle of length $k$ containing 1. The hypotheses permit both. If the readout uses only the final query state, deterministic correctness thus requires $mp\ge\log_2 n$. In addition, the local row encoding itself must distinguish the $n$ possible successors of a fixed position, which also fails below that capacity. This is not remedied by deeper computation. Literal low-bandwidth exact Conjecture 3.1 is vacuous whenever $Hmp<\log_2 n$.

The randomized output obstruction is also immediate. Use a uniform mixture of one permutation for each output value and condition on any independent random tape. The final state yields at most $2^{mp}$ output symbols, so average correctness is at most $2^{mp}/n$. Consequently when $n$ is a power of two and $mp<\log_2 n$, even worst-case error below $1/3$ is impossible. For arbitrary $n$ near $2^{mp}$ this numerical inequality alone need not exclude all constant-error algorithms. In any non-vacuous constant-error parameter range, however, $mp\ge \log_2 n+\log_2(1-\varepsilon)$, so the literal state can never have an unbounded nontrivial bandwidth factor.

We do not claim that the literal quantified conjecture is logically refuted by those impossible parameter choices. For exact feasible literals $mp\ge\log_2 n$ forces the bandwidth factor to be 1; the reachability order then suffices. For feasible constant-error cases the same factor is at most 2 when $n\ge16$. The repaired-model counterexample below is the non-vacuous result.\n\nLemma 4.2 is not false as an inequality: its iteration counts all possible message strings and is simply loose for the literal fixed-width state. Its proof itself observes the stronger constant cap. Section 4.5's putative serial construction slices a pointer over multiple sublayers, but later sublayers cannot reassemble it in a final state with fewer than $\log_2 n$ bits. Moreover a row holding $(i,\pi(i))$ needs a local representation of its payload before any copying begins. Thus Definition 2.1 and the claimed non-vacuous low-bandwidth Theorem 3.2 are inconsistent; the theorem cannot be saved by reading Lemma 4.2's weaker bound as a state-size theorem.

### 1.2 Minimal capacity repair R, and why no locality-preserving repair can keep all of Theorem 3.2

There is no unique amended authorial model; the following is an explicit natural word-serialization repair using only the information flow the proof invokes.

* **Wide persistent record, narrow communication.** Token $i$ initially has a local encoding of the index and its entire raw successor, and may retain local registers. The constructive algorithms preserve these raw fields by an identity residual update; this is a permitted choice, not a requirement on competing algorithms. Token 0 starts with a public input-independent state and can assemble an $a$-bit word from narrow messages. Each head's query/key/value and rounded output still has $m$ coordinates in a $2^p$-symbol alphabet, exactly as in the bandwidth count. The aggregate query message has at most $b=Hmp$ bits per layer. Store pointer digits in base $2^p$; wide representations can be realized using separate $p$-bit coordinates, not arbitrary-precision single scalars. All local projections, MLPs and residual computations are deterministic once independent coins are fixed.
* **Hard shared subset and no unseen input.** At most $s$ indices in $[n]$ are chosen before the layer attention. A query may see only those keys/values and its own state; unselected tokens cannot inject new private data into the query. A token's state update is a local function of its previous state and its own attention messages. Position metadata is public. Re-selection is allowed, as in the paper's layer-varying subsets and trace definition. No free observation of the indices chosen by the controller is given to the final readout. For definiteness set each private token state capacity to $D=p\lceil(4a+4b+16)/p\rceil$ bits, with $D/p$ coordinates of $p$ bits. This is a conservative register allocation for a constant number of pointer words, head-message/accumulator slots and role flags. It is not a new bandwidth parameter: only the $Hm$ head coordinates enter across attention per layer. The lower bounds even permit arbitrary retained local state size. No whole permutation is stored in the query. A controller may compute over the exposed trace as explicitly allowed by its class.
* **Controller A:** Def. 4.6 verbatim in scope, sees the current states of all previously touched tokens, including their raw data if those states retain it, and query state. It may make any deterministic computation of that trace-local data. In particular its selection may depend on all full raw records which have already been exposed. It may not read the raw value at a new index before selecting it.
* **Controller B:** the query-only case of Remark 4.13, with wide persistent query state as required to assemble a word. Sees only the query state, public time and independent coins; no other raw records. Allowing it to remember past query states does not weaken our lower bound.
* **Controller C:** explicitly charged interpolation: in addition to the query messages, a helper who sees the already-touched records may send at most $c$ bits after each round for the controller's next choice. Controller may retain that side transcript; the final query readout does not receive it directly. The helper has no access to untapped input rows. The controller's cache address list is not itself a new independent information source. This includes any trace-local attention-score controller whose extra information is communicated within that bit budget, not controllers with access to full unseen score vectors.

This repair retains the logic of Lemma 4.2 (now solely a bound on information entering the persistent query) and admits its intended serial bit-slicing construction. It widens representations only because both the explicit input and output require it. If instead one represents each pointer by multiple **input tokens**, the meanings of $n,s,k$ and controller visibility change. If a repair permits the controller to read only projected digits, not full touched representations, it is no longer Definition 4.6 with wide states; it is closer to our charged-side model.

We cannot simultaneously require the full Theorem 3.2 upper bound **and** retain even the weakest basic trace-local exposure restriction. Section 3 proves a stronger round lower bound using an oracle that grants every selected row in full; it falsifies the stated locality-respecting windowed upper bound even in this *more powerful* model. This is a separate defect from state capacity. Thus no literal reconciliation satisfying the user's two requested constraints exists. We keep locality and the bandwidth interface, not the impossible upper theorem.

## 2. Constructive full-controller refutation (non-vacuous)

Let $B=\lceil a/b\rceil$. Use $H=1,m=1,p=4$ on the main counterfamily (one 4-bit head output), and the following construction is more general.

**Discovery.** The controller initially knows the seed label 1. Select the singleton current frontier. At the end of that round, the controller sees that row in the previous-touch trace at the next selection; its local representation retains the raw successor. Follow the now-known chain to the first not-yet-exposed predecessor. Do not query unseen rows. After at most $k$ rounds the complete target is known to the controller; on short cycles fewer may suffice. Alternatively, with cache size $s$, scan all rows in batches of at most $s$ and then compute the iterate using only the exposed records, costing $\lceil n/s\rceil$ rounds. During discovery, the query may ignore all head outputs. Preserving each row's raw fields is a permitted local residual update.

**Narrow transmission.** The controller now knows $v=\pi^k(1)$ but the query may not. It must still deliver $a$ bits through the charged attention channel. In each of $B$ layers choose a singleton token by the next base-$2^b$ digit $u$ of $v-1$: select row $u+1$. That row is a public **position code**, not a lookup at an unknown private pointer. Its key is fixed zero; its values across $H$ heads are the base-$2^p$ digits of its public index minus one, padded to $b$ bits. These digits can be retained as public fields. Singleton softmax is exactly 1 and the rounded output is the desired $b$ bits. Accumulate in the query, read the final $v$. Every actual digit is less than $n$ (if $2^b>n$, the single digit is at most $n-1$), so no added coding tokens are needed. The chosen addresses depend only on previously exposed information; the query does not observe the address outside attention. Local identity projections or digit-selecting projections are sufficient. Head outputs may be placed in disjoint slots of the wide residual; no large dot products, unquantized messages, or external oracles occur.

We have thus proved the all-input deterministic upper
$$
L_A^*(n,k,s,b)\le \min(k,\lceil n/s\rceil)+B. \tag{A}
$$
It applies also to the randomized-error optimum. This is not a trick based on outputting the controller's answer directly. The output is recovered from $B$ genuine one-item attention reads. The computational asymmetry is that the **controller reads a whole already-exposed record**, whereas the query receives a narrow head message.

**Counterfamily.** Take $r\ge2$, $n=2^{4r}$, $k=2^r$, $s=1$, $H=m=1$, $p=4$. Then $B=r$, $Hmp=4<\log_2 n$, $s\le\sqrt n/4$, $n\ge4k$, and $s2^{mp}=16$ is outside the tiny subregime. The upper is $L_A\le 2^r+r$ whereas the conjectured scale is $2^r r$. Their ratio is $1/r+2^{-r}\to0$. This disproves the existence of a universal positive lower-bound constant in intended non-vacuous Conjecture 3.1. All inputs are solved exactly, so the refutation also applies to every weaker constant-error success requirement. Small concrete examples are $r=3$ ($n=4096,k=8,L\le11$) and $r=4$ ($n=65536,k=16,L\le20$); finite ratios alone are **not** our asymptotic refutation.

The earlier observation about Wang's $(\star)$ in the previous project report diagnoses the broken proof, but is unnecessary to this refutation. Neither Lemma 4.11 nor Proposition 4.4 is assumed.

## 3. A new latency lower bound, including constant-error randomness

The proof here exposes the permutation only at actually selected rows, grants complete raw rows for free, then uses a uniform random **single directed n-cycle** as a hard distribution. This stronger model is allowed to perform unrestricted local and controller computation. It covers both A and B and the charged helper C.

### 3.1 Exposure reduction

Fix independent coins. Maintain a record of all original rows selected so far. The entire previous state of any newly selected row is computable from its raw record and the historical selected rows: at every round that row can depend only on its own previous state, public information and the attention of selected rows. Induction on layers computes these states without reading any other raw data. The query state is also computable. Hence the next cache choice, and all charged side messages, are deterministic functions of the exposed rows. In the stronger oracle model, reveal the original successors of all chosen indices at that round, at no communication charge. The simulation includes any processing of previously unselected token states by local operations; it does not require those tokens to be frozen. It does require the explicitly stated trace-local selector and local attention updates, with no global operation importing unseen data.

Under a uniform random n-cycle, conditional on any feasible exposure history of this deterministic simulation, the unknown cycle is uniformly distributed among all cycles consistent with exposed outgoing edges. This holds because every completion of the same exposed partial map triggers exactly the same selections so far. The random tape is independent and can later be averaged. The proof does not condition on arbitrary unexposed token states.

### 3.2 Contracted-cycle calculation

Suppose $q_0<n$ distinct edges are exposed. The exposed directed graph is a disjoint union of directed paths, including isolated vertices. There is no proper cycle because the input is one n-cycle. It has $u=n-q_0$ components. Every completion is equivalent to a cyclic ordering of these labeled path components, connecting each tail to the next head. There are exactly $(u-1)!$ completions. Conditional on the partial map, the component containing 1 can be taken as the first component and the remaining $u-1$ components occur in uniform order.

Define $F_\ell$ as the number of consecutive chain edges from 1 that are completely exposed after $\ell$ rounds (up to $n$ if the whole cycle is read). While fewer than $n$ rows are exposed, the known forward chain ends at the tail of the component containing 1. Importantly, $F_\ell$ counts a **prefix**, not the total number of exposed rows.

**Progress lemma.** If the next round selects $t$ previously unexposed rows ($t\le s$ and $t<u$), conditionally on the previous partial map,
$$
\mathbb E[F_{\ell+1}-F_\ell\mid\text{history}]\le \frac{n}{u-t}. \tag{P}
$$
Proof: every newly selected source is the tail of one of the $u$ components. If the tail of the component containing 1 is not selected, the prefix cannot advance. Otherwise follow the random component order after the starting component. The prefix now includes all the following selected-tail components, and stops at the tail of the first **unselected** component. For an unselected component $D$, it is reached only if it is first among the $u-t$ unselected components, with probability exactly $1/(u-t)$. For another selected component $D$, it is reached only if it lies before all those unselected components, with probability $1/(u-t+1)$. Reaching $D$ adds exactly its vertex count in forward edges (the incoming edge plus its internal path edges). Summing those counts, weighted by probabilities at most $1/(u-t)$, proves (P). If the starting component contains backward-exposed vertices before 1, they do not get counted in this increment; no wraparound occurs because at least one tail remains unexposed. No independence between adaptive choices and the input cycle is asserted.

If $Ls\le n/2$, at every round $u-t\ge n-Ls\ge n/2$. Thus $\mathbb E F_L\le2L$. This is an upper bound on expected progress despite parallel reads, arbitrary preprocessing at all token positions and unlimited trace-local controller computation.

**Posterior lemma.** Suppose $q_0\le n/2$, $1\le k\le n/4$, and $F_L<k$. For any output guess based on the exposed history,
$$
\Pr[\pi^k(1)=v\mid\text{history}]\le\frac{1}{u-1}\le\frac{1}{n-q_0-1}. \tag{I}
$$
Proof: a vertex of the starting component on the known forward prefix cannot be at step $k$. A vertex on its backward prefix before 1 has cyclic distance at least $n-q_0>k$, so also cannot be the answer. Otherwise $v$ belongs to a different component $D$. Condition on the relative order of every component other than $D$. Inserting $D$ in one of the $u-1$ positions after the starting component is uniform. The forward distance from 1 to the chosen vertex $v$ in $D$ is a strictly increasing function of that insertion position, because every crossed component has positive vertex count. At most one insertion attains distance $k$. This proves (I). The estimate is for a **conditional exposure history**, not a marginal uniformity claim about the final adaptive trace.

Combining Markov with (I), the success probability of any exact or randomized algorithm on this distribution, whenever $Ls\le n/2$, is at most
$$
\Pr[F_L\ge k]+\frac1{n-Ls-1}
\le \frac{2L}{k}+\frac1{n-Ls-1}. \tag{R}
$$
For $n\ge16$ and per-input error $\varepsilon<1/3$, average success exceeds $2/3$, so (R) implies $L\ge k/4$. If the premise fails then $L>n/(2s)$. We obtain the unconditional latency bound
$$
\boxed{L\ge \frac14\min(k,n/s).} \tag{L}
$$
This is stronger than the claimed cache-reachability factor $k/s$ in many regimes, and it does not use any broken full-trace exit claim. It holds for arbitrary adaptive randomized algorithms in the exposure model, not only algorithms that are always correct or query rows along the orbit.

### 3.3 Independent output lower bound and matching full-controller rate

The query starts in a fixed state; after $L$ steps and any fixed random tape it is a deterministic function of $L$ messages of at most $b$ bits. Even unlimited local word assembly does not generate additional input-dependent information. Its output can take at most $2^{bL}$ values. Take one input for each possible final $v$, as in §1.1, with uniform probability. Average success is at most $2^{bL}/n$ for every fixed tape. Therefore
$$
bL\ge\log_2[(1-\varepsilon)n].
$$
For $n\ge16$, positive integer $b$, this implies $L\ge B/4$ (also $L\ge1$; ceilings cause only a constant-factor loss). Combining with (L) and (A), for deterministic exact or randomized per-input error,
$$
\boxed{L_A^*=\Theta\big(\min(k,n/s)+B\big).} \tag{A*}
$$
For explicit constants, the lower is at least $(\min(k,n/s)+B)/8$ and the constructive upper is at most $\min(k,\lceil n/s\rceil)+B$. These are independent of all width/head counts once $b$ is fixed. This is a genuine matching resolution for the full locality-respecting model R, not an assertion about the vacuous literal low-bandwidth specification.

### 3.4 Why the paper's alleged local window upper cannot be part of a faithful repair

Take $n=2^{4r},k=s=2^r,H=m=1,p=4,r\ge2$. Both $n\ge4k$ and $s\le\sqrt n/4$ hold. Theorem 3.2's stated order is $O((r+1)r)$ because there is one window and the bandwidth factor is $r$. But (L) is $\Omega(2^r)$, even for an oracle revealing the full raw contents of every selected row. Hence no algorithm obeying trace-local exploration achieves that claimed order across this family. The pointer-doubling proof sketch has no procedure for discovering the $s$ relevant unknown successor addresses before placing them together in the cache. Its experiment section labels the simulated pointer-doubling experiment oracle-based, which is not the locality guarantee.

If Theorem 3.2 is read merely as a theorem about Definition 2.1's **unrestricted** selector that reads all token states at selection time, that selector could know the target from the beginning in model R and transmit its code within $B$ rounds. But the text following Definition 4.6 explicitly describes the upper algorithm as locality respecting. We refute that strengthened reading. This discrepancy cannot be repaired by inventing wider query storage alone.

## 4. Query-only / charged controller: rigorous separation, and the remaining range

### 4.1 Adaptive trace-count lemma

In B, once random tape and query-message transcript are fixed, every cache choice is fixed, because the selector reads only the resulting query state. Allowing it to remember earlier query states does not change this. In C the added side transcript contributes at most $cL$ bits. Thus under either controller there are at most
$$
2^{(b+c)L}
$$
possible ordered cache traces for a fixed random tape ($c=0$ for B). This counts **complete possible schedules**, not a false assertion that the actual trace is independent of the orbit. Each trace touches at most $Ls$ distinct input rows.

For a fixed set $T$ of at most $Ls$ row indices, under a uniform n-cycle the first $k-1$ orbit successors of 1 form a uniform ordered tuple of distinct non-1 labels. Consequently the probability that all $k$ predecessors of the target lie in $T$ is zero if $1\notin T$ or $|T|<k$, and otherwise
$$
\frac{(|T|-1)_{k-1}}{(n-1)_{k-1}}
\le (Ls/n)^{k-1}
$$
when $Ls<n$; here $(u)_j=u(u-1)\cdots(u-j+1)$. The inequality uses $|T|\le Ls$ and decreasing sampling without replacement ratios. In the exposure simulation, $F_L\ge k$ implies exactly this prefix-coverage event for the actual trace. Apply a union bound over the **entire fixed family** of possible traces (not a conditional probability treating a single adaptive trace as independent). Then use the posterior lemma on incomplete-prefix histories. We obtain the quantitative theorem
$$
\boxed{
\Pr_{\pi\text{ uniform cycle},\,\text{coins}}[\text{success}]
\le \min\{1,\ 2^{(b+c)L}(Ls/n)^{k-1}\}
       +\frac1{n-Ls-1}
}\tag{Q}
$$
for $Ls\le n/2$. One can also cap the entire right side by 1. The union bound holds for every fixed random tape; then average. This is valid for arbitrary local distributed token computations and trace-local helpers, not only singleton sequential chasing. It controls the **information needed to choose cache addresses**, which was uncharged in controller A.

For per-input error $<1/3$ and $n\ge16$, (Q) yields the finite inequality
$$
(b+c)L\ge (k-1)\log_2\frac{n}{Ls}-1
\qquad (Ls\le n/2). \tag{Q'}
$$
Indeed $1-\varepsilon-1/(n-Ls-1)>1/2$. If $Ls>n/2$ we retain the alternative lower $L>n/(2s)$. Equations (L), (Q') and the output bound remain valid even if the helper/controller has unbounded computation and persistent transcript memory.

### 4.2 Matching constructive rates on the sparse regime

For B, a serial singleton read of the current pointer uses $B$ sublayers, each transferring a fresh group of its base-$2^p$ digits. The query retains the partial word and the current full address; when all digits have arrived it swaps the next address into the controller-visible register. The address for a query-only choice is thus decoded from the query itself, not from some uncharged original row. The row records remain unchanged and projections are public digit selectors. All $k$ steps cost exactly $kB$ layers and the query already holds the answer, for every permutation.

For C, write $R=\lceil a/(b+c)\rceil$. Retain the same singleton row for $R$ rounds. During each round its value heads emit the next $b$ specified pointer bits to the query. The helper sends the following $c$ bits from the now-accessed row to the controller after that round. The controller sees the query's message register plus its own charged side transcript, so after $R$ rounds it knows the complete successor and can select it next. The schedule for digit extraction uses public layer numbers and fixed $R$. After all $k$ steps, use the public position-code transmission from §2 for $B$ final layers if needed. No raw unexposed row is read by the helper. Thus
$$
L_B^*\le kB,\qquad L_C^*\le kR+B. \tag{U}
$$
When $c\ge a$ this recovers exact serial chain tracking with only one selection per hop plus the final $B$ layers, while $c=0$ is the ordinary narrow query-only case.

Now suppose the explicit sparse-trace condition
$$
s(kR+B)\le \sqrt n \tag{S}
$$
holds. The optimal depth is no more than the constructive upper (U), so $Ls\le\sqrt n\le n/2$. For $k\ge2,n\ge16$, (Q') implies
$$
(b+c)L\ge \tfrac12(k-1)\log_2 n-1
          \ge \tfrac18 k\log_2 n.
$$
Since $a\le(5/4)\log_2 n$, we have $L\ge ka/[10(b+c)]$. Also (L) implies $L\ge k/4$ here, because $ks\le n/2$. Combining them gives $kR\le14 L$; the output bound gives $B\le4L$. For $k=1$, $R\le B$ and the output bound suffices. Together with (U),
$$
\boxed{
L_B^*=\Theta(kB),\qquad
L_C^*=\Theta(k\lceil a/(b+c)\rceil+B)
\quad\text{under (S).}
} \tag{BC*}
$$
E.g. an explicit lower on C is $(kR+B)/18$. For B apply this at $c=0$, since $kB+B\le2kB$. These bounds simultaneously cover deterministic exact and randomized worst-case constant error. There is no use of Wang's assumption $s2^{mp}<8$.

This is a sharp controller dichotomy **on a large non-degenerate regime** rather than a solution of all possible parameters. For $b=4,s=1,n=2^{4r},k=2^r$, (S) holds for every $r\ge2$ and $c=0$. Controller A costs $\Theta(2^r+r)$ versus B's $\Theta(2^r r)$. For $c$ bits of trace-local side information, the interpolation is exact in order: when $b+c=o(a)$ and $k$ dominates $B$, the multiplicative latency persists; when $b+c=\Omega(a)$, the additive $k+B$ cost suffices. In the latter case the controller can learn a full word in $O(1)$ rounds. This qualifies the mechanism precisely in terms of actual controller input bandwidth, rather than naming a particular heuristic.

A real attention-score selector only falls under this theorem if its extra observation is both trace-local and limited to $c$ bits per round, including any independently data-dependent index/ranking information communicated to the controller. A top-k selector that calculates scores on all even-yet-unseen keys has an entirely different information source and cannot inherit the theorem without charging those reads. Floating-point score arithmetic by itself does not imply a bound on the number of bits the selector receives.

### 4.3 Remaining gap; no fabricated global query-only theorem

Across the full range we have the exact A rate (A*), and for B/C the output and latency bounds, the implicit trace inequality (Q'), and the upper (U). The query-only product conjecture **is proved in the sparse regime (S)**, actually with $k$ rather than $k/s$ in the numerator. The general repaired query-only assertion is not settled by these arguments. When $Ls$ approaches $n$, the trace-count probability for a fixed set ceases to be small, and a trace can include all input rows without the narrow query having learned their complete values. The remaining information problem is then how much row-local content, not merely which positions, must be transmitted to compute a distant iterate after broad speculative access. The full-row exposure oracle is too strong for that. Counting $2^{bL}$ schedules alone cannot yield a dense-trace lower bound of $k\log n/sb$.

For example, the permitted original range includes $s=1,b=4,k=\lfloor n/4\rfloor$ with $n$ growing. Our unconditional lower is order at least $n$ and the upper is $O(n\log n)$; (S) does not hold. We do not resolve that logarithmic gap. Nor do we produce a counterexample to the narrower query-only conjecture across every remaining regime. It would be mathematically misleading to promote the A counterexample to B: the latter cannot choose the next index using a raw pointer that never passed through its own communication channel. A full query-only resolution in that regime needs a new bit-level exploration lower bound or an alternative algorithm. The original Conjecture 3.1, encompassing controller A, requires no such future result to be refuted in its intended non-vacuous form.

## 5. Wang Open Problem 2 and the synthetic prediction

### Large cache

The proof of (A*) never used $s\le\sqrt n/4$ and holds for all $1\le s\le n$. In particular the proposed product structure cannot generally extend to the full trace-local large-cache class either. Let $n=2^{4r},k=n/4,s=2^{2r},b=4,r\ge1$ (use $n\ge16$). Here $s>\sqrt n/4$, $B=r$. The full controller scans all rows then transmits the target in at most $2^{2r}+r$ rounds. The hypothetical product scale is $2^{2r-2}r$ for $r\ge1$. The ratio again tends to zero. This uses exactly the published trace-local right to inspect previously exposed records; it charges the final narrow output. The sharp larger-cache rate for A remains $\Theta(\min(k,n/s)+B)$. For query-only outside (S), Open Problem 2 is not settled except where other trivial regimes collapse the product; we do not claim a complete answer for that different class.

### Falsifiable synthetic controller comparison

Use an untested **mathematical-model** synthetic task with $n=4096,k=64,s=1,H=m=1,p=4$, depth $L=67$, and sample uniformly from single $n$-cycles. The full controller's construction uses at most $64+3=67$ layers for every permutation; expected accuracy is exactly 1 in the specified finite-message simulator. The query-only class, even with arbitrary local computation, is subject to (Q) with $c=0$:
$$
\Pr(\text{correct})\le
2^{268}(67/4096)^{63}+\frac1{4028}
<\frac1{4000}.
$$
The strict arithmetic inequality is checked in the small script, as is the explicit lower bound $L\ge88$ for attaining success at least $2/3$ from (Q). This is a prediction for a precisely implemented trace-local vs query-only controller, with serialized head data and a single readout. It is not a predicted accuracy for LastKV, ordinary top-k over unseen tokens, or a real checkpoint. An experiment violating it must have changed the information interface, the input distribution, or the simulation. The exact controller divergence is therefore empirically falsifiable without any astronomical threshold.

## 6. Rejection checks and conclusion

* **Not vacuity:** exact counterexamples for all maps in the stated input class of permutations are constructed in a repaired non-vacuous model. Literal fixed-state impossibility is diagnosed separately; it is not our lower-bound result.
* **No smuggled controller restrictions:** A is given every originally exposed raw row and all trace-local computation. The lower oracle is even stronger, allowing full row reads. B sees only its query transcript; C has explicitly charged side information. All lower bounds allow independent randomized algorithms with per-input error below $1/3$. In particular the counterfamily has $s2^{mp}=16$, not the tiny excluded regime.
* **No recycled lower bound:** the full-locality latency and query-only trace-choice bounds are proved by contracted-cycle progress, posterior insertion and a trace-family union. They do not use the refuted full-trace $(\star)$, the original sequential-window argument, or an imported communication lower bound. Priority for general combinatorial techniques is not asserted.
* **Model compatibility:** the necessary capacity repair invalidates any purported solution relying on the impossible original exact state size, and the new latency lower refutes the paper's locality-respecting interpretation of Theorem 3.2. The result is a refutation in a clearly stated intended non-vacuous repair, not a claim that the literal vacuous quantified statement is syntactically false.
* **Files:** this focused report and its targeted script only. No Study VI, PDF, README change or alteration of any historical study.

**Verdict:** Conjecture 3.1's intended universal full-locality product bound is false. Matching rate for that class (and its large-cache extension) is (A*). A true multiplicative information cost reappears for a narrow controller in the sparse-trace regime, with sharp charged-side interpolation (BC*). The unrestricted repaired query-only dense-trace case is explicitly unresolved. This identifies the exact failure of transferring the full controller's free access to raw trace addresses into a claimed per-window attention bandwidth charge, while avoiding a false proof of the remaining query-only problem.

Reproduce: run python3 check_wang.py in this directory. The script tests a few finite contracted-cycle histories, the exact message schedules, the parameter family algebra and the numerical finite probability inequality. The proofs above are analytic and do not depend on test counts or external theorem imports.
