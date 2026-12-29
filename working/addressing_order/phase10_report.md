# Addressing Order, Phase 10 — nested reference patterns and the unified deep-MLP law

**Regime and verdict: UNIFIED DEPTH-D AND MULTI-HEAD LAW PROVED in all three requested cases; DEEP-MLP ESCAPE FOUND for dense parity and for sufficiently deep exact-real packed lookup; PARTIAL LAW + EXACT BARRIER ISOLATED at the proposed logarithmic-depth permutation-retrieval boundary.** Let $T=2^m$, integer $m\ge16$ (validity $T_0=2^{16}$), $M=m^2,m^3$ or the explicitly quantified general $M\ge1$, actual independent permutations of $[T]$, $L_{\rm prefill}=0$, $L_{\rm dec}=1$, $d_k=2m$, $A=100m$, $p=10m+32$, shared value width $d_v=O(\mathrm{polylog}\,T)$ with $d_vp/(Mm)\to\infty$, and per-input error $\varepsilon<1/10$. The readout has depth $D\ge2$ (one affine output and $D-1$ ReLU hidden layers of positive integer widths $k_1,\ldots,k_{D-1}$), arbitrary signed weights, biases and the stipulated linear residual maps. Case 1: $H=1$, every fixed stochastic W at M=1 and arbitrary content- and payload-dependent p-bit keys. Case 2: $H\ge2$ simultaneous queries to the **same** total key/value bank (full-key queries or slices), arbitrary payload-independent label-dependent keys, and exact label-dependent denominators. Case 3: $H=1$, payload-independent bounded-logit keys, fixed $M\ge46$. All values and readout coefficients are arbitrary reals, including unbounded values, exact unrounded softmax, no noise, numerical-rank, precision or margin assumption on the readout. Theorems (8)–(11) apply to shared independent payload signs (a legal restriction also of the arbitrary axis-specific per-input task). They prove $d_v+1\ge T2^{-3d_kp/M}/(384Q)$ in Case 1 content-dependent, $d_v\ge T/(192Q)$ for fixed W, $d_v\ge T2^{-3d_kp/(2M)}/(192Q)$ in Case 2, and $d_v+1\ge T^{29/32-165/(4M)}/(384Q)$ in Case 3. Here $Q$ is explicit in (6), polynomial in H, M, m and the layer widths at every fixed D, with depth dependence exponential in $O(D\log D+\sum_\ell\log(k_\ell+1))$. All polylog widths/heads at $D=o(m/\log m)$ are excluded for growing axes in Cases 1–2, and for fixed $M\ge46$ in Case 3. For conservative numerical separation against $d_v\le m^4$, $k_\ell\le4m^4$, $H\le m^2$, $D\le4$, the explicit sufficient thresholds are $m\ge1024$ for growing axes and fixed W, $m\ge131072$ for fixed $46\le M\le m^3$, or $m\ge4096$ at $M\ge64$ in Case 3. These enormous thresholds are disclosed, not practical 128K claims. Width-three $D=m+1$ computes exact pooled parity; polylog width can do it in $O(m/\log m)$ depth. Uniform packed lookup itself still requires superpolylog depth at polylog width, and admits the explicit $O(T/r)$-depth, $Mr$-active-value construction of §1.3 with exact fractional words. No matching logarithmic-depth retrieval threshold, multi-head payload-dependent theorem, or arbitrary adaptive-read theorem is claimed.

- **Author:** Zijian Zeng
- **Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
- **ORCID:** 0000-0002-6038-5155
- **Email:** ShawnZengAI@outlook.com

## 1. Counterexample first: oscillations, parity, and actual lookup

### 1.1 Scalar depth and all-region cancellation

A composition of ReLU/residual layers, restricted to a scalar line, is piecewise affine. Given an interval on which the earlier layers are affine, a layer of width k has at most k new interior knots there, and hence at most k+1 open pieces. Induction gives at most $P_{\rm line}=\prod_{\ell<D}(k_\ell+1)$ open affine pieces, plus their endpoints. A fixed-tie final threshold therefore has at most $3P_{\rm line}$ constant runs in an ordered finite scalar sample. This allows exact deep oscillations and shows why a one-hidden-layer scalar run bound alone cannot be carried to arbitrary depth. In particular a scalar radix encoding of n independent bits has $2^n$ possible ordered words, with an alternating least-significant bit. A decoder having R constant runs is correct on at most $(2^n+R)/2$ words. Even all exact-real precision does not make an arbitrary scalar radix decoder a fixed-depth polylog-width ReLU.

Multi-dimensional cancellation is more dangerous. For instance positive ReLUs of always-positive $B+Z+\delta z_i$ and $B-Z+\delta z_i$, with $B>|Z|+|\delta|$, cancel nuisance Z exactly while neither hidden gate flips. The identity can be prolonged through arbitrary affine residual layers. Changing activation patterns can select different final affine directions as in Phase 9's $|z_1|+\delta z_i-1$ example. More deeply, even the *second* hidden pattern can be a function of earlier changing patterns: with first layer $(z_1,-z_1,z_2,-z_2)$ one may form $z_1-z_2$ from their ReLU outputs at layer 2, or $|z_1|+\delta z_i-1$ after passing a signed encoding of $z_i$. Nonconvex later layers can compose such effects. Therefore neither the individual-hidden-gate target pivots nor an assumption that all hidden tests are originally affine proves a depth-3 bound. The proof below explicitly linearizes each layer only through **independent reference masks**, not realized masks.

### 1.2 Exact sawtooth parity at the logarithmic depth

For $s\in[0,1]$ put
$$
\tau(s)=2[s]_+-4[s-1/2]_++2[s-1]_+ .
$$
It is the triangular map with zeros at 0,1 and peak 1 at 1/2, extended by zero outside [0,1]. Its j-fold iterate is piecewise affine with knots $a/2^j$ and values $a\bmod2$ at them. This follows by splitting every interval of monotonicity of the preceding iterate at the preimage of 1/2. Uniform attention with constant keys and a scalar value $y_t\in\{0,1\}$ gives $s=T^{-1}\sum_t y_t$. A width-three MLP with m hidden layers computes $\tau^m(s)-1/2$ precisely: the first hidden preactivations are $(s,s-1/2,s-1)$; each next layer forms the same three offsets of the preceding ReLU combination with coefficients $(2,-4,2)$. Final threshold gives exact dense parity. This is the elementary tent-map (Telgarsky-style) calibration, not a result about retrieving $y_{\pi^{-1}(u)}$.

Even earlier depths suffice for **parity** at larger polylog width. For an even integer $b\ge2$ the map
$$
\tau_b(s)=b[s]_+ +2b\sum_{a=1}^{b-1}(-1)^a[s-a/b]_+ +b[s-1]_+
$$
has alternating values 0,1 at the knots $a/b$, is affine between them and zero outside [0,1]. It is symmetric about 1/2. On each monotonicity interval of $\tau_c$ (c even), composition with $\tau_b$ subdivides into b affine intervals with alternating endpoint values; both orientations agree because of symmetry. Thus $\tau_b\circ\tau_c=\tau_{bc}$ on [0,1]. Choose powers of two $b_1,\ldots,b_L$ with product $T$, each $\le2^{\lfloor\log_2 m\rfloor}$, splitting m into chunks of $\lfloor\log_2 m\rfloor$ bits (and a last remainder if nonzero). Hidden width is at most m+1, and depth $D=1+\lceil m/\lfloor\log_2 m\rfloor\rceil$. This reaches the $m/\log m$ scale for parity. It does not show permutation lookup at this depth. All cache entries are ordinary bits; padding values to the desired surplus is harmless.

### 1.3 Packed lookup: genuine upper bound, and why logarithmic-depth parity is not sufficient

Fix r groups of labels, $1\le r\le T$, each of size at most $B=\lceil T/r\rceil$ (consecutive groups, padding the last if necessary). Uniform attention over one frozen record-local cache can store a packed answer word for each axis and group: the local value in coordinate $(j,g)$ is $T2^{-a}y_t^{(j)}$ if its label belongs to group g at offset $a\in[1,B]$, zero otherwise. The returned coordinate is exactly $x=\sum_{a=1}^B2^{-a}y_{\pi_j^{-1}(g,a)}^{(j)}$ (take nonexistent offsets to be zero). Active value dimension is Mr; additional zero padding can ensure $d_vp\gg Mm$. This uses the user's exact arbitrary-real values; the positive values may be exponentially tiny and no finite-precision version is asserted.

For query offset u, $1\le u\le B$, evaluate
$$
\tau^u(x-2^{-u-1}+2^{-B-1})-1/2.
$$
This has positive sign iff $\lfloor2^u x\rfloor$ is odd, which is exactly the desired binary digit. Indeed on [0,1] the peaks of $\tau^u$ are at odd multiples of $2^{-u}$, and its positive-above-half intervals are centered there with radius $2^{-u-1}$. The indicated shift places their boundaries just before the corresponding grid intervals of x by $2^{-B-1}$, so no grid point is a threshold tie. If the shifted x is negative, the intended bit is zero and the extended tent map is zero. This uses width three, depth at most B+1 (pad shorter decoders with identity on the nonnegative iterate), and works for all permutations and both payload variants. At $B=O(m)$ the previous uniform packed-bit idea is indeed decoded in $O(\log T)$ depth, but costs $r=\Omega(T/m)$ value coordinates per axis. At polylog r this construction needs $\Theta(T/r)$ depth, not logarithmic.

There is also a rigorous obstruction to **any** polylog-width, polylog-depth ReLU decoder of a uniform shared mixture (not merely this binary encoding). A uniform read returns one common real vector $O\in\mathbb R^{d_v}$ for every query u. Consider all T query-specific MLPs simultaneously at M=1. In any existing affine-pattern region of O, the T networks in their next layer impose at most $T k_\ell$ affine tests; counting arrangements including ties gives at most $(1+2T k_\ell)^{d_v}$ further patterns. The induction begins with the entire input space, and each region is convex because within a fixed mask history all inequalities are affine. The final T output thresholds contribute a further factor $(1+2T)^{d_v}$ (the same bound applies if a region is lower-dimensional). Thus the number of simultaneous answer vectors is at most
$$
(1+2T)^{d_v}\prod_{\ell<D}(1+2T k_\ell)^{d_v}.
$$
Fix the label permutation, take independent fair payloads, and condition on the independent seed. The T desired bits are independent. If the expected fraction of output bit errors is at most $\varepsilon$, the conditional entropy of the desired bit vector given the whole predictions and seed is at most $T h_2(\varepsilon)$: each input bit is determined by its prediction and one error bit, and Jensen/subadditivity bound the entropy of the error vector. Hence
$$
d_v\left[\log_2(1+2T)+\sum_{\ell<D}\log_2(1+2T k_\ell)\right]
\ge T(1-h_2(\varepsilon)).                                      \tag{1}
$$
This is an output-region restriction, not a bit-capacity assumption on O; it holds with arbitrary exact real values, query-dependent networks and any local encoding. In particular for uniform W, $D=O(m)$ and all widths polylogarithmic still fail actual lookup. The parity construction is therefore not a counterexample to the requested retrieval lower law. For general nonuniform W or content-dependent keys, outputs are not a common vector, so (1) is not a general reduction. The exact full retrieval threshold around $m/\log m$ or m remains open. We now prove a depth-dependent law for the full stipulated classes.

## 2. A fixed low-dimensional affine-statistic representation

Fix the public seed and query, a full label array $\mathcal A=(A_t)_t$, and independent fair shared payload signs $z_t$. Denote the selected row by i. We construct a vector of affine statistics $x(z)$, with local sign coefficient vector $v_{q,t}(A_t)$ per row; the coefficients below are functions of one local tuple only. In each case, along a prescribed history of activation masks, *every* hidden preactivation and final threshold is affine in these statistics. The affine directions may depend on the full label array and the masks, but not on the signs once the masks are prescribed.

**Case 1, one head with payload-dependent keys.** Let $s_q^\pm(t,a)$ be the two possible local attention scores, $Z(z)=\sum_t e^{s_q^{z_t}}>0$. For the k1 rows g of the first affine map and their offsets $\theta$, define $N_r(z)=\sum_t e^{s_q^{z_t}}(g_r\cdot V_t^{z_t}-\theta_r)$. Then $Z h^{(1)}=N$. Use the homogeneous statistics $x=(N_1,\ldots,N_{k_1},Z)$, dimension $h=k_1+1$. The row contrast vector is half the difference of the two row contributions. Its first coordinates are
$$
\tfrac12\{e^{s^+}(g_r\cdot V_t^+-\theta_r)
               -e^{s^-}(g_r\cdot V_t^--\theta_r)\},
$$
and last $(e^{s^+}-e^{s^-})/2$. Multiply every subsequent preactivation by the *same* positive Z:
$$
\widetilde h^{(\ell)}=W_\ell[\widetilde h^{(\ell-1)}]_+
       +R_\ell\widetilde h^{(\ell-1)}-\theta_\ell Z .
$$
The final score similarly becomes $ZF=a_D^\top[\widetilde h^{(D-1)}]_++r_D^\top\widetilde h^{(D-1)}-b_qZ$. These identities follow from positive homogeneity and linearity, even when Z depends on all signs. A fixed-slope leaky ReLU is also a linear map on each sign region, and can be written as a linear term plus a ReLU term; its fixed slopes fit the same residual algebra (with the corresponding first/output affine maps). With a fixed mask, replace ReLU by the diagonal matrix of zero/one activations; the resulting preactivations and score are linear in x. Ties are not approximated. **No new statistic is added at any depth**, including the bias terms and residual connections.

**Fixed W, one head.** Use $x=(h^{(1)},1)$, dimension h, and last row contrast zero. The first coordinates of the contrast are $W_{u,t}g_r\cdot(V_t^+-V_t^-)/2$. The same recursive linearization applies with Z replaced by 1. W is arbitrary and independent of the input.

**Case 2, H parallel heads and payload-independent keys.** Each numerator is linear in signs after fixing labels, with score $s_{q,j}(t,a)$ and denominator $Z_j(\mathcal A)>0$. Split the first-layer weight matrix into blocks $g_{r,j}$ for heads $j=1,\ldots,H$. Take the statistics $x=(N_{r,j})_{r,j}$ augmented by a constant 1, where
$$
N_{r,j}=\sum_t e^{s_{q,j}(t,A_t)} g_{r,j}\cdot V_t^{z_t}.
$$
Use dimension $h=Hk_1+1$. Its row contrast is $e^{s_{q,j}}g_{r,j}\cdot(V_t^+-V_t^-)/2$, last zero. The first preactivation is exactly $h_r^{(1)}=\sum_j N_{r,j}/Z_j(\mathcal A)-\theta_r$. Thus for a fixed label array the effective first weight map is fixed independently of the payloads. Given earlier activation masks, subsequent weights and residual terms act linearly on those affines of x; their biases affect only the constant. Effective directions may vary with the entire label array through denominators, and may cancel between heads. We will normalize over **all** directions in dimension h, not freeze or approximate any denominator. The row vectors themselves are local and their dimension does not depend on later layer widths or layer count. With mixed payload-dependent denominators this construction would not be affine in independent signs; Phase 8's exact XOR already rules out naive linearization of that case.

## 3. Nested independent references: the conditioning theorem

We recall two elementary results from Phase 9, with their proof mechanisms for clarity. For an affine threshold of independent signs, resampling one independent uniform bin of a J-bin random partition has noise probability at most $J^{-1/2}$. Indeed choose two independent sign alternatives per coordinate and one independent orientation per bin; conditional on alternatives and bins the threshold is affine in the J orientations. Orient coefficients monotonically, so total flip influence equals the correlation of the threshold output with the sum of orientations, bounded by $\sqrt J$ by Cauchy–Schwarz. Exchangeable bin labels divide by J. Reversing the selected orientation exactly resamples independent alternatives, including ties. Secondly, for any coefficients $c_t$ and scale a>0, the probability of a closed interval of radius a under independent signs is at most $4/\sqrt{\sum_t\min(1,(c_t/a)^2)}$ (cap at one). The Phase 9 §2.1 proof splits large coefficients into an antichain, with interval mass $\le2/\sqrt n$, and small coefficients with variance $\sigma^2$ into a squared-sinc Fourier test giving mass $\le3a/\sigma$; the triangle Fourier density on $[-1/a,1/a]$ and $|\cos u|\le e^{-u^2/2}$ for $|u|\le1$ give this without a continuity assumption. Taking the better bound yields the stated constant. These are exact discrete bounds.

Let $L=D-1$, $K=\sum_{\ell=1}^{L}k_\ell$, and put
$$
J_\ell=(100Lk_\ell)^2,\quad
P=\prod_{\ell=1}^L J_\ell,\quad \rho_0=1/P,
\quad L_0=(100(K+1))^2.                                          \tag{2}
$$
Start with $S_0=[T]\setminus\{i\}$. At stage $\ell$ independently assign every remaining position uniformly to $J_\ell$ bins; $S_\ell$ is bin 1 inside $S_{\ell-1}$. Equivalently assign fresh bins to every position at every stage then delete i. For **each** stage choose a fresh independent reference sign array $u_{\ell,t}$, and form a positive-target reference input by taking actual signs outside $S_\ell$, fresh $u_{\ell,t}$ inside, and target sign +1.

Proceed in order. At layer $\ell$, use the previously chosen reference masks $P_1^*,\ldots,P_{\ell-1}^*$ to linearize the entire computation up to this preactivation, regardless of what the actual network does. Evaluate this surrogate on the specified stage-$\ell$ reference input and choose its positive-activation mask $P_\ell^*$. This is not a recomputation of earlier masks on that reference input. The final surrogate uses all reference masks.

**Conditional independence audit.** At stage $\ell-1$, condition on seed, all labels (so i is fixed), bin assignments through that stage, actual signs outside $S_{\ell-1}$ (except the target, whose actual random sign is not needed), and all fresh reference arrays through that stage. Each earlier reference evaluation used only actual signs outside its own $S_j$, with $S_j\supseteq S_{\ell-1}$; those actual signs are among the conditioned ones. All earlier reference masks are deterministic functions of the conditioned variables (and fixed positive target). Consequently the original signs in $S_{\ell-1}$ are still **strictly independent fair**, even given every earlier reference mask, since none of those variables inspected any actual sign in $S_{\ell-1}$. The next bin assignment and fresh reference array are independent. After the new outside signs are revealed, the same statement holds on $S_\ell$. At the end we may condition simultaneously on every bin assignment, the original outside signs of $S_L$, and every fresh reference array; all surrogate directions are then fixed, while actual signs inside $S_L$ are independent fair. We never condition on agreement of any actual mask with a reference mask, the prediction, or correctness.

**Lemma 1 (pivotal selectivity after nesting).** For fixed seed, q and label array, let $\mathcal D$ be the finite set of all affine directions of the surrogate preactivation tests at every layer and final score, obtained by enumerating preceding masks (and, in the parallel-head case, using that label array's denominator weights). Define
$$
X_S(a)=\sum_{t\in S_L}\min(1,|a^\top v_{q,t}(A_t)|^2).
$$
Call the profile good if some direction $d\in\mathcal D$ has target coefficient $d\cdot v_{q,i}\ne0$ and $X_S(d/|d\cdot v_{q,i}|)\le L_0$. Under uniform query, independent permutations, independent seed and bins, the probability of goodness exceeds $3/4$.

**Proof.** By the per-input guarantee the average probability that the actual output flips when target sign is changed, with all nuisance signs the same, exceeds $4/5$. For each layer compare the positive-target surrogate on the original nuisance signs with its stage reference mask. Given the stage-$\ell-1$ conditioning above, the surrogate tests are affine in independent signs in $S_{\ell-1}$. The next bin and reference realize precisely the random-bin resampling experiment. The probability of any mismatch at this layer (unconditional over the next bin/reference) is at most $k_\ell/\sqrt{J_\ell}$. Sum over layers to obtain at most $1/100$ for any mismatch. This bound is unconditional; we do not condition on the bad-profile event, which depends on all bins.

Next condition on all bins, the outside signs of $S_L$ and all reference arrays, as justified above. On a bad profile every surrogate test, now with a fixed direction, has either zero target coefficient (so no target flip) or normalized sampled nuisance energy exceeding $L_0$. The discrete clipped interval bound gives probability at most $4/\sqrt{L_0}$ of a target-induced change for each such test. There are exactly K hidden surrogate tests in the reference computation, and one final surrogate score. **Only this selected computation is tested**, not all possible masks. Union-bound over them; the conditional probability of any change on a bad profile is at most $4(K+1)/\sqrt{L_0}$.

If there is neither positive-reference mismatch nor hidden surrogate change on the target flip, then induction on layers shows that both actual branches have the reference masks: at layer 1 the surrogate is the actual affine computation (up to positive Z if needed); whenever all earlier masks coincide, the next surrogate is the actual preactivation. Thus actual output flip implies the final surrogate test changes. We use inclusion of events, never condition on actual-mask agreement. Combining the two estimates gives
$$
\Pr(\text{output flips and bad})\le 1/100+4(K+1)/\sqrt{L_0}=1/20.
$$
Subtracting from $>4/5$ proves the claim. This resolves the nested measurability issue for all residual layers and label-dependent parallel denominators in the stated cases. QED.

## 4. Multiplicative permutation tail and deterministic normalization

Define, for each fixed seed and q,
$$
F(a)=\mathbb E_{\mathcal A}\sum_{t:A_t^{(j)}\ne u}\min(1,|a^\top v_{q,t}(A_t)|^2).
$$
The final bin inclusion flag is independent across rows with probability $\rho_0$ (ignore i via the off-target indicator). The size-biased lemma of Phase 9 applies directly, regardless of P: for any sum X of bounded nonnegative single-row terms, including independent Bernoulli flags, with mean $\mu>0$,
$$
\Pr(X\le\mu/2)\le e^{-\mu/(8(M+1))}.                           \tag{3}
$$
To repeat the exact coupling: choose a row with probability proportional to the mean of its term, draw its tuple and flag from the local size-biased law, force each desired label into that row by one transposition per axis and set that flag. For each fixed forced tuple the modified permutations are uniform on the conditional fiber (every resulting permutation has T original preimages per axis). This gives $X^s$ with size-biased distribution $\mu\mathbb E g(X^s)=\mathbb E[Xg(X)]$, and $X^s\le X+M+1$ since only that row and at most M other rows change. For negative $\lambda$ the log moment-generating derivative is at least $\mu e^{\lambda(M+1)}$; integrate to zero, then use exponential Markov at $\lambda=-1/(M+1)$ and $1/2-e^{-1}>1/8$ to get (3). No row-independence or posterior permutation assumption enters.

Round auxiliary clipped squared terms down to multiples of 1/T, not any actual read or output. The possible normalized directions in $\mathbb R^h$ induce at most $(1+2N)^h$ distinct arrays of these terms, where $N=2T^{M+2}$ hyperplanes $a^\top v_{q,t}(A_t)=\pm\sqrt{r/T}$, $1\le r\le T$, run over at most $T^{M+1}$ local position/tuple pairs. The standard arrangement count including ties follows by adding one hyperplane, increasing the face count by at most twice the induced count one dimension lower, giving $\sum_{i=0}^h2^i\binom Ni\le(1+2N)^h$. The log count is at most $h(M+5)m$. Each clipped rounded array multiplied by the local off-target indicator and deepest flag is in (3). Put
$$
D_*=8(M+1)[h(M+5)m+64].
$$
Union-bound (3) for all arrays whose rounded expected sampled sum is at least $D_*$, with failure probability at most $e^{-64}<1/64$. The rounded mean is within one of $\rho_0 F(a)$ and the unrounded sampled sum is at least the rounded one. Therefore with probability at least $1-1/64$ simultaneously for **every** direction (including any label-dependent denominator and activation direction),
$$
\rho_0 F(a)\le D_*+2 X_S(a)+2.                                  \tag{4}
$$
In particular on Lemma 1's good event some normalized useful direction has $F(a)\le U=P(D_*+2L_0+2)$.

For each seed and query take the finite set of all useful normalized directions over all possible label arrays and all possible mask histories, retaining those with $F(a)\le U$. Append h tiny coordinate vectors with coefficient $\eta=[T(1+\max_{t,a,\ell}|v_{q,t,\ell}(a)|)]^{-1}$, whose F is at most 1/T. Choose h vectors $b_{q,1},\ldots,b_{q,h}$ maximizing absolute determinant, with fixed-order tie breaking. This spans the direction space, and replacing any column by any candidate proves each candidate has coefficients of magnitude at most one in this basis. Finite enumeration here is a proof device, not a proposed efficient implementation. The selected basis is fixed by the public seed/query and the model specifications before the actual input is drawn, even in Case 2.

Define auxiliary local coefficients $C_{q,\ell,t}(a)=h b_{q,\ell}^\top v_{q,t}(a)$. On a good profile satisfying (4), some target coordinate has magnitude at least one, since a candidate's target contrast has magnitude one and its expansion uses h coefficients bounded by one. Moreover the expected sum of clipped off-target energy over these h basis coordinates is at most $h^3U$ for each query by $\min(1,h^2 x^2)\le h^2\min(1,x^2)$. Let
$$
Q=h^3U+h
=h^3P[D_*+2(100(K+1))^2+2]+h .                                  \tag{6}
$$
For a uniform row t, its uniform local label tuple a and independent uniform axis $J'$, set $q_0=(J',a^{(J')})$. This is exactly the distribution of a uniformly queried target row. Forget the bins: target block q0 is large with probability $>3/4-1/64$, and summing the energy inequalities over queries gives $\mathbb E\sum_{q,\ell}\min(1,|C_{q,\ell,t}(a)|^2)\le M Q$ (on-target terms contribute at most h per axis).

## 5. Sampled local subspace leverage and the unified law

Conditional only on row/seed and the local counterfactual key pair $\kappa=(K_t^+(a),K_t^-(a))$ in Case 1, the entire auxiliary vector across all q and basis coordinates is a fixed linear map of $(V_t^+,V_t^-,1)$, hence lives in a subspace of rank $r\le2d_v+1$. **Depth does not enlarge this rank.** For payload-independent keys in Cases 2 and 3, the same vector is a fixed linear map of the common local value contrast $(V_t^+-V_t^-)/2$ given the single stored key, so $r\le d_v$. All H exponentials per public query are functions of that one word and all maximum-volume directions were chosen before inputs. Fixed W has $r\le d_v$ with empty mark.

Sample complete query blocks independently with probability $\rho_1=1/(32 M Q)$ conditional on target inclusion. By union bound for other large blocks and Markov on total squared small-block energy, probability loss is at most $1/32$ using the expected clipped energy. For a surviving large target block, the restricted vector has at least half its squared norm in that block. For the orthogonal projection onto the restricted subspace, Cauchy–Schwarz implies block trace at least 1/2. Thus the list of blocks with trace at least 1/2 has size at most $2r$, depends only on row, seed, local mark and sample, and hits target with probability $>45/64>2/3$. This is a derived list, not a key-only decoder assumption.

Let $\beta=H(\kappa\mid R,t)/M$ in bits. Independence of local axis marginals before observing the mark gives $I(q_0;\kappa\mid R,t)\le\beta$. Compare with reference law keeping row, seed and mark, drawing an independent uniform query and using the same forced-inclusion sampling kernel. KL divergence is at most $\beta$. Reference list-hit probability is at most $2r/(\rho_1 MT)=64rQ/T$ (first sample unconditionally, then condition on the uniform query's inclusion). Binary log-sum and true hit $>2/3$ give $\beta\ge(2/3)\log_2(1/P_{\rm ref})-1$, hence
$$
r\ge\frac{T}{192Q}2^{-3\beta/2}.                                 \tag{7}
$$
All steps are the exact local-mark sampled leverage argument of Phase 9, reproduced here; no conditioning on global realized key arrays is used.

**Theorem A (one head, arbitrary payload-dependent keys).** With h=k1+1, (6) and entropy $\beta\le2d_kp/M$,
$$
\boxed{d_v+1\ge\frac{T}{384Q}2^{-3d_kp/M}.}                       \tag{8}
$$
For any fixed W, M=1, empty mark and $r\le d_v$,
$$
\boxed{d_v\ge T/(192Q).}                                        \tag{9}
$$
Both hold for the stipulated signed/residual MLP, every D, any finite real value entries. In particular they rule out a depth-3 polylog-width retrieval escape in the growing-axis regime (or at M=1 for fixed W).

**Theorem B (parallel heads, payload-independent keys).** With h=Hk1+1 and $\beta\le d_kp/M$,
$$
\boxed{d_v\ge\frac{T}{192Q}2^{-3d_kp/(2M)}.}                       \tag{10}
$$
This is genuinely stronger than Phase 8's additive normalizer theorem in T. It handles arbitrary deep signed combination of heads, by conditional label fixation only for the affine-statistic representation and the subsequent *uniform* multiplicative energy bound over all denominator directions. In particular no restriction that a head denominator is independent of labels, or that heads have disjoint caches, is made. It also contains H=1 payload-independent keys. Unlike the earlier approximate normalization scale, Q has no $\sqrt T$ loss.

**Theorem C (single-head geometric law, payload-independent keys).** In this subclass all auxiliary coordinates have a common factor $e^{s_q}$ times a fixed linear functional of the local value contrast (denominator contrast zero). Cover the eligible keys in the query-induced quotient norm by radius-$\delta$ representatives, at most $(1+2A/\delta)^{d_k}$ by disjoint radius-$\delta/2$ balls and volume comparison. Replace only the auxiliary contrasts by $e^\delta e^{\tilde s_q}$ times the same linear functional; magnitudes lie between original magnitude and $e^{2\delta}$ times it, so target largeness persists, clipped energy inflates by at most $e^{4\delta}$, and rank conditional on representative is $\le d_v$. This is the exact relative-contrast argument of Phase 9, not approximation of actual ReLU masks or output. Use $e^{4\delta}Q$ in the sampling proof and mark entropy $\le d_k\log_2(1+2A/\delta)$. The conservative consequence is
$$
d_v+1\ge\frac{T e^{-4\delta}}{384Q}(1+2A/\delta)^{-3d_k/(2M)}.
$$
At $\delta=m/64$, use $12801^4<2^{55}$ and $\ln2>2/3$ to obtain
$$
\boxed{d_v+1\ge\frac{T^{29/32-165/(4M)}}{384Q}.}                  \tag{11}
$$
The exponent is at least $7/736>0$ for M≥46 and $67/256>1/4$ for M≥64. This is the same geometric exponent as Phase 9 for arbitrary depth, with the new Q. General payload-dependent coarse-cover cancellation and multi-head coarse-cover cancellation are not covered. The separate per-axis key bank of Phase 7 §5 can still use one affine sign at matched geometry, value width one; the deep law is for a single frozen shared read, not arbitrary prefill or adaptive readout.

## 6. Exact depth dependence, explicit thresholds and unresolved frontier

Let $L=D-1$ and define $P=(100L)^{2L}\prod_{\ell=1}^L k_\ell^2$. The denominator Q is explicitly given by (6). In particular
$$
Q=O\big(P h^3[h(M+1)(M+5)m+(K+1)^2+M+1]+h\big).
$$
For fixed D, Q is polynomial in H and the widths, M,m. At D=2 the dependence reduces to the Phase 9 scale (for H=1, $O(k^6M^2m+k^7)$). At arbitrary D and all hidden widths, H and M bounded by fixed powers of m, with $D=o(m/\log m)$, we have $\log_2 P=O(D\log m)=o(m)$ and the remaining factors are polylog T. Thus $Q=T^{o(1)}$. In the growing-axis regimes (8),(10) force $d_v\ge T^{1-o(1)}$; (9) does so for fixed W; (11) forces $T^{29/32-165/(4M)-o(1)}$ at the stated fixed axes. More quantitatively, if $k_\ell\le m^a$, H,M polynomial in m, and $L\le c m/\log_2 m$, then $\log_2 P\le[2c(a+1)+o(1)]m$; (8),(10) retain a positive exponent whenever $2c(a+1)<1$, and (11) whenever it is less than $29/32-165/(4M)$. This is a **sufficient** depth range, not a sharp bound on minimal decoder depth. The multi-fold parity example cannot be used to claim an earlier permutation-retrieval escape. Uniform packed lookup is governed by (1), and the broad gap for nonuniform/content-dependent W near logarithmic depth remains open.

**Explicit finite applicability:** equations (8)–(11) hold as written at every $m\ge16$, with no earlier phase's pair-density restriction. A useful numerical bound can be determined directly from their explicit right sides for any specified widths. For illustration suppose $D\le4$, $k_\ell\le4m^4$, $H\le m^2$, $1\le M\le m^3$, $m\ge16$. Then $h\le5m^6$, $K\le12m^4$, $J_\ell<2^{21}m^8$ and $L_0\le1690000m^8$, $P\le2^{63}m^{24}$. Also $D_*\le176m^{13}$ (use $M+1,M+5\le2m^3$), and $2L_0+2\le4m^{13}$. Thus $U<2^{71}m^{37}$ and $Q<2^{79}m^{55}$, so $384Q<2^{88}m^{55}$. With $M=m^2,m^3$ and $m\ge96$, $3d_kp/M\le62$; (8) gives $d_v+1>2^{m-150}/m^{55}$. It exceeds $m^4+1$ at $m=1024$ and thereafter. The fixed-W case and Case 2 follow by their stronger bounds. The minimal geometric exponent is $7/736$, giving $2^{7m/736}>2^{88}m^{55}(m^4+1)$ at $m=131072$ and larger; for M≥64 use $2^{m/4}$, sufficient at m=4096. Exact endpoint and monotonicity certificates are supplied. These thresholds are deliberately conservative and physically enormous; the validity threshold is distinct from a numerical separation at any given width. No experimental 128K prediction is justified.

**Verdict.** All fixed-depth cases and the stated sublogarithmic growing-depth regime are now covered with a proof based on discrete signs, nested independent references, exact residual homogenization, uniform multiplicative permutation concentration and fixed local subspaces. The logarithmic-depth parity calibration and exact uniform packed lookup do not settle retrieval for a general single shared bank at polylogarithmic depth; the missing sharp depth threshold is left explicit. Multi-head payload-dependent denominators and arbitrary adaptive reads are outside scope. No external complexity theorem is imported, and no depth-separation or size-bias priority beyond the stated derivations is claimed. The previous studies and all earlier phases are locked; only this memo and its targeted certificate are added.
