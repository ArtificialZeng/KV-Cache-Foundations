# Study IV — Dynamics, Commit Timing, and IO Limits of KV-Cached Causal Attention

[Manuscript PDF](manuscript.pdf) · [LaTeX](manuscript.tex) · [中文研究结论](研究结论.md) · [Novelty audit](novelty_audit.md) · [Proof audit](proof_audit.md) · [Certificate transcript](verification.txt)

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## Main results and their scope

| Interface | Exact result | Boundary |
|---|---|---|
| Closed loop | Time-varying sharp state/commit amplification, shared-read gain, greedy first-flip threshold, sharp softmax TV/path bounds. A one-head uniform-attention decoder keeps producing wrong tokens after even exact own-prefix cache restoration. | No trained-network universal contraction; revision of generated history is a different operation. |
| Two-layer commit timing | Both pre-L and post-L recurrent finite-arithmetic constructions solve the CPW explicit-table late-query task excluded for matched acyclic two-layer execution. An independent K+V threshold recall family gives the reverse lower bound for a complete 2h-word projected shared archive; exact contracted pre/post path lengths. | The recall cut does not cover an uncontrolled wider hidden latent. CPW is not evidence of post-L strictly beating pre-L; graph path length alone is not a circuit lower bound. |
| Euclidean feedback | Two uses, (A\le\eta<A\sqrt{1+1/1600}): **four adaptive messages; three nonadaptive**. Exact interval criterion, high-noise phases, logarithmic asymptotics and signal-ball distinction. | Deterministic zero error, bounded real signals; not arbitrary fixed-key recovery or general all-radius capacity. |
| Joint fixed-query output compression | Exact row-shift feasibility and constrained value envelope; bounded-teacher alternation; shared-key gap for every atom count; distinct scalar query triples give an exact positive minimax gap even with separately optimized bounded values. | Headwise fixed probes, no free query rescaling; combined output needs an injective observation. |
| HBM/SRAM, absorption and Jevons | Exact compulsory scan traffic with partial residency, buffered read/write ledger; iff score/mean feature factorization; arithmetic and roofline thresholds; exact scalar robust storage–latency–fidelity regime. | Typed schedule and idealized roofline, not unrestricted fastest kernel or measured latency. |

## Reproduce

```sh
python3 verify.py
sha256sum -c SHA256SUMS
sh build.sh
```

The verifier uses Python's standard library and exact finite integer/rational checks. It is not a proof assistant. Figures are analytic and use NumPy/Matplotlib only when regenerating. Compile on a normal TeX Live installation; the included PDF has already been built. Recompiling may change PDF metadata bytes, so verify the distributed manifest **before** regenerating. No empirical checkpoint evaluations are implied.

Study I–III are byte-locked. Study IV is a mathematical research draft for independent review, not certification of priority or historical impact.
