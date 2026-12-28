# Addressing Order, Phase 2 — error-correcting addresses and finite-bit exponential compensation

**Regime and verdict: ASYMPTOTIC ESCAPE FOUND.** Let $T=C^2, C=J\ge256, T_0=65{,}536, N=T, m=\lceil\log_2T\rceil, B_0=1, L=M=2, H=1, d_v=m$, and use a single late query at position $T+1$, $T_{\rm pad}=0$. The square family fixes the complete-chunk layout; the same record-local proofs work at arbitrary $T\ge T_0$ and any chunking, including a partial final chunk. For arbitrary independent permutations and arbitrary binary payloads, **Regime I** has a deterministic zero-error escape with $d_k=2m, A=85m, p=2m+16$ signed-integer bits. It extends to any constant $L=M\ge2$ by setting $d_k=Mm, T_0=2^{\max(16,2M)}$ rounded up to a square. **Regime II** has a deterministic zero-error escape at $d_k=2, A=24T^2, p=4m+32$ bits, using a specified finite dyadic floating alphabet with $2m+8$ exponent bits and $2m+16$ significand bits; it is **not** ordinary polynomial-range fixed-point arithmetic or a hardware FP16/BF16 claim. In the latter polynomial-range model there is also a randomized escape at $p=2m+16$, per-input error $1/4$ (public randomness before prefill); deterministic or arbitrarily small-error polynomial-range Regime II remains open. Thus the exact deterministic constructions meet every $0<\varepsilon<1/3$, and $d_v=O(\log T)=o(\min(C,J))$, $d_vp/(M\log_2T)\to\infty$, $H d_vp/\log_2T\to\infty$. All ordinary tokens may attend to the full causal prefix in prefill; the encoder is record-local, the per-layer local maps arbitrary and pointwise, and every layer is executed without re-prefilling old records. The query has $L$ available adaptive reads but needs only one global read. Local and committed KV are identical, so the real one-chunk blend is the identity for both pre-L `reusekv` and post-L `sharekv`; a frozen YOCO read needs no buffer. As in Phase 1, the typed model uses dot-product softmax followed by finite output rounding, public record/query roles, and no mandatory RoPE, normalization or stock FFN restriction. Neither construction is an empirical claim about a fixed trained checkpoint. The Full-KV controls succeed at $d_v=1$ in the same dimension, score and precision budgets, as shown below. A narrower $d_k\in[m,m+3]$ Regime I variant at $A=12{,}000m$, $p=2m+32$ fixed-point bits is also proved (§2.3).

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample-first audit: what is being separated?

Phase 1's six-code response matrix was invertible, but that construction needed a large raw read and a bucket answer vector. No such vector is used here. Every archive slot continues to represent only its own record. Both independent attributes may contribute to the key or value representation; the question does not require the key to be a single axis's label. The absence of that assumption is decisive.

We use ordinary softmax on scores $q^\top k/\sqrt{d_k}$, with the ordinary causal query self slot (key and value zero); omitting this slot in a cross-reader only improves or leaves unchanged the bounds. A pointwise map on the finite record alphabet is allowed, as in Phase 1. All key/value maps depend solely on that record, not on the input permutations, and can be evaluated before any attention. Fixed public code parameters may depend on the declared context budget, just as $d_k,p$ do. There is no data-dependent weights file, external hash server, oracle, auxiliary token, online cache update after the query, or global sort. The proofs apply to all permutations including adversarially chosen ones; distinct keys for different axes are not stored in separate history channels.

### 1.1 Routes tried and what they can establish

| Route | Day-1 outcome |
|---|---|
| Raw pooling / Phase 1 delayed bucket writer | Its output/raw bank widths violate $d_v=o(C,J)$. Not used. |
| Prefill sorting or re-indexing | Cannot simply assume later labels known to earlier writers. A one-chunk buffer is not an unlimited parallel gather. No general causal sorting construction claimed. |
| Bit packing into logarithmic key dimension | Succeeds with a constant-alphabet error-correcting code and one block per axis, §2. Merely concatenating uncoded binary labels would not give the needed worst-case softmax concentration at bounded score coefficient. |
| Two-dimensional polynomial-score keys | One coordinate per axis plus a stored compensation factor succeeds in an extended-exponent finite format, §3. Simple positive reweighting has a sharp dynamic-range obstruction, §4. |
| Two-layer adaptive search, fixed-point polynomial-range keys/values | No universal deterministic construction or lower bound obtained. A public-coin counterexample already defeats impossibility at error $1/4$, §5. |
| Buffer/recurrence vs YOCO | Neither positive construction uses recurrence or the buffer to compute an index. Consequently this task does not separate them under these parameters. It does not settle harder tasks requiring prefill routing. |

In particular a bound on logit rank, a restriction to hard argmax retrieval, or a tally of raw prompt bits is not an impossibility proof for the model. Phase 2 deals with **lookup as a function**, not with reproducing prescribed per-layer attention matrices.

### 1.2 Source and model scope

The [LastKV architecture description](https://zefancai.com/en/blog/lastkv/) (section *How it works*) and its pinned [reuse implementation](https://github.com/Zefan-Cai/LastKV/blob/cbc0bf67448540050bbf48fada0d87b25bc0ad9c/llm/src/lastkv/llm/modeling.py) and [share implementation](https://github.com/Zefan-Cai/LastKV/blob/cbc0bf67448540050bbf48fada0d87b25bc0ad9c/llm/train/custom_models/recurrent_transformer_aggregate_kv_v254_sharekv/modeling_recurrent_transformer.py) distinguish pre-last reuse and projection of the final hidden state. [Sun et al., YOCO, §2.1–2.2, equations (1)–(2) and following cross-attention equations](https://arxiv.org/html/2405.05254v1), distinguish a self-decoder writing one global cache and the cross-decoder reading it. In the typed architecture here reserve persistent local fields for the record-local code and separate scratch fields for read outputs. All local and deep projections read only the persistent fields. Residual and pointwise updates may ignore scratch on ordinary records; the query reads the designated scratch output. A residual width $O(d_k+d_v+mM)$ suffices for binary record fields, keys, values and scratch (and public flags). For `reusekv` the pre-last representation has the code; for `sharekv` the final representation preserves it; all previous-chunk blending coefficients, including $1/2$, give the same keys/values. For YOCO keep the fields unchanged through the self-decoder, and use one cross-attention layer. In particular even a two-block typed YOCO (one self block and one cross block) has enough global reads. No claim is made that arbitrary prescribed normalization, position rotation, or a fixed stock parameterization implements these pointwise codes. The equal-norm construction in §2 is compatible with common QK norm rescaling, because the norms are independent of labels within each role.

## 2. Regime I: error-correcting geometric address multiplexing

### 2.1 A small-description, finite-alphabet spherical code

**Lemma 1.** Put $g=\lfloor m/2\rfloor\ge8$. There is a binary linear encoder $G:\mathbb F_2^m\to\mathbb F_2^{3g}$ such that distinct messages differ in strictly more than $g/16$ of the $g$ successive three-bit symbols.

Proof. Choose all entries of a $3g\times m$ binary matrix independently fair. For each nonzero difference $x$, $Gx$ is uniform and its $g$ symbols independent uniform in an eight-letter alphabet. The probability of at most $t=\lfloor g/16\rfloor$ nonzero symbols is
$$
8^{-g}\sum_{i=0}^t {g\choose i}7^i.
$$
At $z=1/32$ the sum is at most $32^{g/16}(39/32)^g<2^{(5/16+1/3)g}<2^{2g/3}$, because $(39/32)^3<2$. The union bound over $2^m-1$ differences is strictly below $2^{m-7g/3}\le2^{1-g/3}<1$. Hence such a matrix exists. Fix any one, for example the lexicographically first good matrix. This is a public $3gm=O(m^2)$-bit description, not a table of $T$ task outputs. The probabilistic argument constructs the code *before* any input is chosen; correctness thereafter is deterministic. A code can also be chosen by random trial with the displayed success bound. We do not assert an efficient deterministic search for the lexicographically first code.

Map each three-bit symbol bijectively to the eight vectors
$$
\mathcal A=\{(\pm1,\pm3),(\pm3,\pm1)\}.
$$
Concatenate the $g$ vectors, then append a zero if $m$ is odd. Denote the resulting map on the $m$-bit expansion of $a-1$ by $c(a)\in\mathbb Z^m$ for $a\in[T]$. Every codeword has squared norm $10g$, and distinct symbols have squared distance at least $4$. Therefore
$$
c(a)\cdot c(a)=10g,\qquad
10g-c(a)\cdot c(b)=\tfrac12\|c(a)-c(b)\|^2>g/8\quad(a\ne b).       \tag{1}
$$
The representation requires only linear binary parities and a constant-size symbol map per block. These have polynomial-size pointwise Boolean circuits in $m$; a parity of integer sum $h$ can be evaluated by the alternating piecewise-linear interpolation of $h\bmod2$ on the integers, and the three-bit map is finite. Thus the encoder is not hiding a private dictionary or a $T$-sized output lookup in an FFN. We use the typed arbitrary local computation, not a prescribed single SwiGLU intermediate width.

### 2.2 One frozen key and one read

**Theorem 2.** For any fixed $M\ge2$, use $d_k=Mm$, the common signed integer format $p=2m+16$, and set $s=\lceil16\sqrt{d_k}\rceil$. Store
$$
K_t=(c(a_t^{(1)}),\ldots,c(a_t^{(M)})),\qquad V_t=(y_t,0,\ldots,0)\in\mathbb Z^{d_v}.
$$
On query $(j,u)$ place $s c(u)$ in block $j$ and zeros elsewhere. Ordinary prefill queries can be zero. All local and shared layer keys/values are the same fixed maps of a record. In particular the last completed chunk behaves precisely like all the older chunks, despite the blend.

The target score is $s10g/\sqrt{d_k}$. Every other record has the queried attribute different from $u$; by (1) its score is smaller by strictly more than $sg/(8\sqrt{d_k})\ge2g\ge m-1$. The query self score zero is also smaller by at least $2g$. The absolute value of every logit is at most $(16+1/\sqrt{d_k})10g\le85m$. Thus the ratio of all nontarget softmax mass to target mass is at most
$$
T e^{-2g}\le2^m e^{-(m-1)}<1/8\qquad(m\ge16).
$$
For an elementary check, $e>8/3$ and $2^m(3/8)^{m-1}=(8/3)(3/4)^m<1/8$ at $m=16$ and decreases thereafter. Consequently the first value output is greater than $8/9$ if the target bit is one and smaller than $1/9$ if it is zero (all other payloads can oppose it). Rounding to the nearest integer already yields the exact bit. This is a uniform worst-case margin.

All stored key components are in $[-3,3]$; query components have absolute value at most $3(16\sqrt{Mm}+1)$. For $m\ge\max(16,2M)$, $M\le m/2$ gives $s\le 16m+1$, so these are within the specified integer format. Dot products fit in polynomial-size integers; the standard score scaling and exponential are evaluated before output rounding. The representation and read do not need a large positive or negative dynamic range in the value channel. In fact **one scalar value is sufficient**: the $d_v=m$ allocation satisfies the surplus hypothesis but the active value budget is independent of $T$. The same key may be read repeatedly, but no second read is necessary. For $M=L=2$, the stipulated dimension is exactly $2\lceil\log_2T\rceil$, not an additional asymptotic multiplier relative to that explicit Full-KV regime.

**Full-KV control.** With the same head dimension, each layer could store only the code for one axis and zeros in all other blocks, with value $y_t$. A query to the matching layer uses the same score gap; unused layers preserve the read bit. This works at $d_v=1$, with the same $A,p$. More strongly, Theorem 2 itself works at $d_v=1$ for shared history. There is no separation on this task just from the number of receiving-layer key spaces. For general constant $M$, the stated sufficient dimension is $Mm$. We do not identify the minimum score coefficient or the minimum dimension. The narrower two-axis dimension $m+O(1)$ also has a mathematical escape, with a much larger score coefficient, below.

**Why elementary uncoded bits were insufficient.** With all $2^m$ binary words and fixed per-coordinate score-gap $b>0$, the normalized mass at a matching hypercube vertex is $(1+e^{-b})^{-m}\to0$. To maintain hard selection requires $b\gtrsim\log m$, making the maximum score superlogarithmic. A constant-relative-distance code makes each nonmatching word pay a gap linear in $m$, without that cost. This is the actual geometric escape, rather than high value width or bit packing of the entire answer table.

### 2.3 Narrower dimension option: $d_k=m+O(1)$ at a larger score constant

For two axes, there is also a fixed, explicit larger-alphabet variant. Let $R_0=1105$, list all integer points of squared norm $R_0^2$, start from the lexicographically smallest point, then repeatedly choose a remaining point maximizing its squared distance to the *nearest* chosen point (ties resolved lexicographically largest). Take 64 points. The companion script exactly verifies that this finite circle has 108 points and that the selected 64 have minimum squared distance $4160$; this fixed certificate is independent of every context length.

Put $g'=\lceil m/4\rceil\ge4$. Use a binary linear map into $6g'$ bits, grouped into six-bit symbols. There is one with more than $g'/16$ differing symbols for all distinct messages: a random matrix gives, for each nonzero difference, a uniform word, and
$$
\sum_{i\le \lfloor g'/16\rfloor}{g'\choose i}63^i
\le256^{g'/16}(319/256)^{g'}<2^{g'}
$$
because $(319/256)^3<2$. The bad-matrix probability is less than $2^{m-5g'}\le2^{-g'}<1$. Map the symbols to the fixed circle points. Thus each axis has dimension $2g'$, norm squared $R_0^2g'$, and a dot-product deficit strictly greater than $2080g'/16=130g'$ for nonmatching labels. The shared two-axis dimension is precisely $4g'\in[m,m+3]$.

With $s'=\lceil 8\sqrt{4g'}\rceil/256$ and the same block probe construction, the scaled logit gap exceeds $(1/32)130g'>4g'\ge m$. The self score also satisfies this gap. The total relative nontarget mass is therefore at most $Te^{-m}<1/8$ for $m\ge16$. Scores have absolute value at most
$$
(1/32+1/(256\sqrt{4g'}))R_0^2g'
\le (33/1024) R_0^2 (m+3)/4
< 12{,}000m.
$$
This is again $O(\log T)$ but is **not** a small practical logit coefficient. Use a signed fixed-point binary alphabet with eight fractional bits and $p=2m+32$ total bits (at $m=16$ already enough to store the query and all intermediate integer numerators needed in the projection). The values are still just the binary payload; a read threshold of $1/2$ decodes under this output rounding. Same Full-KV controls, same $T_0,C,J,d_v$, no large value range. This strengthens the formal Regime I escape to the narrower dimension example, not to an arbitrary prescribed numerical score constant.

## 3. Regime II: a different exact escape through axis-specific value compensation

A two-dimensional hardmax lookup by itself does not give a construction for two independently ordered addresses. But softmax **values need not be the bare payload**. We use an exact numerator/denominator trick. The two axes use the same two-dimensional key, and neither receiving layer modifies it.

### 3.1 Explicit finite alphabet and projection

Work with zero-centered integer labels $x(a)=a-\lfloor(T+1)/2\rfloor$, so $|x(a)|\le T$. Let $r=2m+16$ significand bits and $e=2m+8$ signed exponent bits. The alphabet contains zero and signed normalized binary numbers with $r$-bit significands (leading bit included) and exponent $E\in[-2^{e-1},2^{e-1}-1]$. The value is sign times $2^E$ times a significand in $[1,2)$; output rounding to nearest is relative-error at most $2^{1-r}$ for normal outputs away from the endpoints. The total including sign, zero flag and padding is at most $p=4m+32$ bits. This is a **finite** alphabet, not an infinite-precision encoding; its representable exponent range is deliberately much larger than that of standard hardware.

Let $c_*=16\sqrt2\log 2$. Choose a public dyadic $c_0$ with denominator $2^{2m+10}$ and $|c_0-c_*|\le2^{-2m-10}$. Define
$$
q_u=2^{-m-8}\operatorname{round}(2^{m+8} c_0 x(u)).
$$
Then $|q_u-c_*x(u)|<2^{-m-8}$, since the coefficient and final rounding errors are at most $2^{-m-10}+2^{-m-9}$. All $q_u$ are exactly representable: $c_*<24$, the numerator has magnitude less than $25\,2^{2m+8}<2^{2m+13}$, and $r=2m+16$ suffices. The input labels are exactly representable too. The coefficient is public, computable via elementary rational enclosures for square root and logarithm, not a learned function of the input. Its numerator fits the significand; the local multiply and final rounding can use two words of intermediate integer arithmetic.

Store the following record-local fields:
$$
K_t=(x(a_t^{(1)}),x(a_t^{(2)})),\qquad
V_t=(w_{t,1},y_t w_{t,1},w_{t,2},y_t w_{t,2},0,\ldots,0),
\quad w_{t,j}=2^{-8x(a_t^{(j)})^2}.
$$
The powers of two are **exact** alphabet elements (their exponents are integers with magnitude at most $8T^2$). Their construction is a square of an $O(m)$-bit signed address and exponent placement; it is not an exponentially long binary mantissa. A bit-level implementation uses polynomial-size local integer arithmetic. The allowed arbitrary pointwise finite-word map can implement this representation. Important: storing the integer exponent alone and applying softmax to that integer instead of the corresponding represented real value would be a different model and would not work.

### 3.2 Deterministic exact decoding

**Theorem 3.** For $j=1,2$, query with $q_u\,e_j\in\mathbb R^2$. For each record $t$, put $a=x(a_t^{(j)})$, $v=x(u)$. Its logit is
$$
\ell_t=q_u a/\sqrt2=16\log2\, v a+\delta_t,\qquad |\delta_t|<1/256.
$$
The bound $|\ell_t|\le24T^2$ includes all prefill and decode scores. Let $Z=1+\sum_{t=1}^T e^{\ell_t}$, the common attention normalizer (replace 1 by 0 without self). The two output coordinates of axis $j$ before rounding are
$$
D=Z^{-1}\sum_t e^{\ell_t}w_{t,j},\qquad
U=Z^{-1}\sum_t e^{\ell_t}y_tw_{t,j}.
$$
The self value is zero. Therefore $U/D$ is the payload average with **compensated** weights
$$
e^{\ell_t}w_{t,j}=2^{8v^2}\,2^{-8(a-v)^2}e^{\delta_t}.             \tag{2}
$$
The factor $Z^{-1}2^{8v^2}$ cancels; no per-layer key projection or extra read is needed. By uniqueness of the target, at each nonzero offset $h$ at most one label occurs. Since $e^{2/256}<2$, the ratio of total compensated nontarget mass to target mass satisfies
$$
R\le 2\sum_{h\ne0}2^{-8h^2}\le4\sum_{h\ge1}2^{-8h}
=4/255<1/60.                                                     \tag{3}
$$
If the target bit is one, $U/D\ge1/(1+R)>60/61$; if zero, $U/D\le R/(1+R)<1/60$. Notice the ordinary softmax mass of the target itself can be arbitrarily tiny. This construction is a **readout** theorem, not an assertion about attention alignment.

There is no underflow in the declared finite alphabet. $0<D\le1$, $0\le U\le1$. Any nonzero output sum contains one summand whose value is at least $2^{-8T^2}$ and whose ordinary attention weight is at least $e^{-48T^2}/(T+1)$, including the possible self in the denominator. Hence any positive $D,U$ is at least
$$
2^{-8T^2}e^{-48T^2}/(T+1)>2^{-(104T^2+m+1)}.
$$
Here $\log 2>1/2$ and $T+1\le2^{m+1}$. Since $104T^2+m+1 <128\,2^{2m}=2^{e-1}$, this is strictly within the normal exponent interval with more than a bit of room to round. Zero is exact. The relative rounding error on either positive coordinate is at most $2^{1-r}<1/8$. In the case $y=1$, the rounded ratio is at least $(7/9)(60/61)>1/2$; if $y=0$, it is at most $(9/7)/60<1/2$. Thus comparing $2\widehat U$ with $\widehat D$ in a pointwise finite-word map outputs an exact bit. No division at enormous scale, tiny absolute-width mantissa, or information hidden in sub-resolution digits is needed. The compare can be performed on the two signed binary scientific-notation words; the mathematical output is a bit, not sampling almost-equal unscaled next-token logits. An absolute-noise requirement independent of this exponent scale would break the construction.

The active value width is four. The allocated $m$ scalars meets the strict surplus constraint, but this escape does not pack a long answer table, or even a complete chunk, inside any token. All record-local fields can be transported identically in all layers as in §1.2. It also works without a previous-chunk buffer and without an adaptive second read.

**Full-KV control** in the same $d_k=2, A=24T^2, p=4m+32$ budget uses $K=(a,a^2)$ with uncentered labels $a\in[T]$, $Q=(12u,-6)$, and a single value $y_t$ in the receiving layer for that axis. Its score is $\beta(2ua-a^2)$, $\beta=6/\sqrt2>4$. Relative to the unique target, each other label contributes $e^{-\beta(a-u)^2}$, and the own zero key contributes $e^{-\beta u^2}$. The total relative mass is at most $2\sum_{h\ge1}e^{-4h}+e^{-4}<1/8$ (using $e>8/3$). Scores have magnitude at most $18T^2$, and the integer Q/K components are representable even in polynomial-range signed-integer precision $2m+16$. Therefore there is no retreat to a regime in which Full KV fails.

**Interpretation.** The log of the value multiplier provides a second coordinate of the scoring geometry without putting it into the key. Because the normalizer is common to all value coordinates, the ratio of two returned values implements a different positive kernel. This is permitted by the finite-alphabet model; it does not follow from the number of scalar key coordinates, and it incurs an exponentially large dynamic range. No priority claim is made for exponential reweighting or coding theory as mathematical tools. The contribution here is their concrete consequences for the proposed separator under its exact quantifiers.

## 4. Sharp obstruction to that compensation mechanism at ordinary polynomial dynamic range

This section is deliberately a restricted-model theorem, not a general LastKV lower bound.

Suppose a single scalar axis is encoded by equally spaced scalar keys $a=1,\ldots,N$, and the intended read distribution after positive value compensation is
$$
\pi_i(a)=\frac{e^{q_i a}w_a}{\sum_b e^{q_i b}w_b},\quad w_a>0.
$$
Here $q_i$ is arbitrary and can be chosen specifically to recognize $i$. To obtain a fixed individual-neighbor dominance margin, require
$$
\pi_i(i\pm1)\le e^{-\tau}\pi_i(i)\quad(\tau>0)
$$
for each existing adjacent label. In particular, mass at least $2/3$ on the target implies this condition for $\tau=\log2$.

**Lemma 4 (exact dynamic-range price).**
$$
\inf_{(w,q)}\log\frac{\max w_a}{\min w_a}
=\tau\left\lfloor\frac{(N-1)^2}{4}\right\rfloor .
$$
Proof: Write $g_a=\log w_a$. Adding the two neighbor inequalities cancels $q_i$, yielding $g_{i+1}-2g_i+g_{i-1}\le-2\tau$ at every interior $i$. The function $g_i-\tau(i-1)(N-i)$ is discretely concave, because the quadratic subtracted has second difference $-2\tau$. It lies at least as high as the chord joining its endpoints (by nonincreasing first differences). Hence $g_i\ge\min(g_1,g_N)+\tau(i-1)(N-i)$. Taking the maximum over integers $i$ gives the displayed lower bound. Conversely set $g_a=-\tau(a-(N+1)/2)^2$ and $q_i=2\tau(i-(N+1)/2)$. Each adjacent ratio is exactly $e^{-\tau}$, including endpoint comparisons, and the log range is the asserted floor (subtract the minimum squared distance from the center). This proves sharpness, including $N=1,2$. For target-mass rather than neighbor-ratio constraints, this is a necessary bound, and choosing a sufficiently large constant $\tau$ supplies a sufficient Gaussian-tail bound of the same quadratic order.

**Corollary 5 (nonuniform coordinates do not rescue scalar compensation).** Even if the scalar keys $x_1<\cdots<x_N$ are chosen arbitrarily, with the same positive compensation and fixed neighbor margin, necessarily
$$
\log(\max w_i/\min w_i)\ge \tau(N-2)/2 \qquad(N\ge2).
$$
Indeed, let $\Delta_i=x_{i+1}-x_i>0$ and eliminate $q_i$ between the left and right neighbor inequalities. The slopes of the graph $(x_i,g_i)$ satisfy
$$
\frac{g_i-g_{i-1}}{\Delta_{i-1}}-\frac{g_{i+1}-g_i}{\Delta_i}
\ge \tau(1/\Delta_{i-1}+1/\Delta_i).
$$
They are strictly decreasing, so the sequence of heights is unimodal (at most one change from increasing to decreasing). Also multiplying the last display by $\Delta_{i-1}\Delta_i/(\Delta_{i-1}+\Delta_i)$ shows that a convex average of $g_i-g_{i-1}$ and $g_i-g_{i+1}$ is at least $\tau$. Each interior index therefore has a neighboring downward edge of height difference at least $\tau$. Such an edge can be charged by at most one interior index, its higher endpoint. There are at least $N-2$ distinct such edges, so total variation is at least $\tau(N-2)$. Unimodality bounds total variation by twice the log range. This proves the claim without any spacing or precision assumption on the scalar keys. Equal keys cannot be used to distinguish both corresponding labels with positive neighbor margins, since their relative compensated weight is independent of the query.

The linear order is attainable up to a constant with unrestricted scalar key spacing, illustrating the real difference from Lemma 4. For odd $N=2h+1$, take heights $g_i=-2\tau|i-(h+1)|$ and gaps $\Delta_i=3^{\min(i-1,N-1-i)}$. On either ascending or descending side, consecutive gaps grow toward the center or shrink away by a factor three, making the displayed slope inequality an equality; across the peak the signs are opposite, making it true as well. The slope inequality is precisely the nonempty intersection condition for the two allowable inequalities on $q_i$; endpoints have only one. Hence all neighbor margins are feasible and the log range is $\tau(N-1)$. This witness uses exponentially disparate gap sizes (not a polynomial-scale fixed-point key guarantee).

Thus a positive, polynomial-range fixed-point weight alphabet with nonzero magnitudes in $[T^{-D_0},T^{D_0}]$ for fixed $D_0$ cannot realize positive scalar-axis compensation with any fixed positive neighbor margin for arbitrarily large $T$: $2D_0\log T=o(T)$, already contradicting Corollary 5 (and the stronger quadratic law for uniform spacing). Theorem 3 pays exactly the relevant order of **log dynamic range** using exponent words, not larger value width. The obstruction covers arbitrary distinct scalar coordinates for this positive compensation scheme, but not general two-dimensional key trajectories, signed cancellation, adaptive probes, global content-dependent writing, or alternate data structures. Treating it as a universal lower bound would repeat the Phase 1 error in a new form.

## 5. Even polynomial-range Regime II has a constant-error loophole

There is a separate elementary counterexample to a lower bound quantified over **all** error tolerances below $1/3$. Allow a public fair coin $J_*\in\{1,2\}$ chosen once before processing any record (shared by encoder and decoder; not a data-dependent index). The record-local key is the parabolic key of §3 for axis $J_*$, the value is its payload. If the query selects that axis, read it with the margin-proved parabolic query. If it selects the other axis, output a fair bit independent of the input. All local and shared histories agree; the decoder needs only the public coin, not the prefill buffer. For every fixed array of records and fixed query, the error is exactly $(1/2)(1/2)=1/4<1/3$. Everything is polynomial-range signed integer with $p=2m+16, d_k=2, A=24T^2$, and one active scalar value. Allocating $d_v=m$ still meets the imposed surplus. The same coin is used for the entire invocation; no retry or independent second archive is allowed.

This is not a deterministic checkpoint construction and does not achieve every $\varepsilon<1/4$. It is a valid randomized per-input guarantee under public prefill randomness and no restriction on the chosen error threshold other than $\varepsilon<1/3$. If the desired constraint is e.g. $\varepsilon=0.1$, it does not settle that restricted polynomial-range question. In particular a lower bound in that model must specify a smaller error, disallow public prefill randomization, or prove a different task. We do not count this elementary random-axis protocol as a high-depth result.

## 6. Final boundary and next mathematical target

| Question | Status |
|---|---|
| Shared history at logarithmic key dimension and logarithmic score scale, $M=L=2$ | Deterministic exact for all inputs with $d_k=2m$, and one active value. Same as Full KV on this task. |
| Two axes at $d_k\in[m,m+3]$, logarithmic scores | Deterministic exact with a larger fixed score coefficient and fixed-point precision. |
| General constant $M=L\ge2$, logarithmic scores | Deterministic exact at sufficient dimension $d_k=Mm$; optimal dimension unresolved. |
| Shared history at $d_k=2$, polynomial score scale, finite $O(\log T)$-bit alphabet | Deterministic exact for two axes using extended-exponent values, four active scalars. |
| Same Regime II with ordinary polynomial-range arithmetic | Public-coin error $1/4$ achievable. Exact deterministic or error $<1/4$ remains unresolved; §4 is only a restricted obstruction. |
| Does recurrence help separately from YOCO for this task? | No necessity shown: the two deterministic constructions are record-local and use one global read. |
| $M>2$ at $d_k=2$, arbitrary adaptive prefill, ordinary range | Not decided here. |

The decisive lesson is that the number of semantic axes is not a key-rank obstruction on this task: robust code multiplexing and positive kernel reweighting are two different legal escape mechanisms. They survive taking $C,J\to\infty$ together and without the Phase 1 wide-value trick. The natural restricted next problem is to fix *both* logit scale and the allowed **value/output dynamic range or absolute precision**, specify a stronger error target and a concrete key-dimension coefficient, and seek a barrier that survives arbitrary causal writing, nonlinear readout and adaptation. An end-to-end lower bound cannot merely assume that the attention maximum identifies the desired record. Nor does an expressive existential construction establish that trained LastKV models learn the construction, or that it is faster on hardware. No empirical accuracy threshold or broad architectural superiority is predicted from this memo.

**Reproducibility.** Run `python3 check_phase2.py`. The script uses standard-library integer/rational certificates for public linear codes, geometric separation, parameter budgets, exponent approximation, exact compensated ratios on small adversarial permutations, and the sharp restricted range obstruction. It checks symbolic worst-case bounds at practical context sizes rather than pretending finite enumeration proves the asymptotic statements. Only these two Phase 2 files are added; Phase 1 and all studies, Wang phases and README tables are untouched.
