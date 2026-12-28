# Study II — Adaptive, Invariant, and Shared KV Memory

[Manuscript PDF](manuscript.pdf) · [LaTeX](manuscript.tex) · [中文研究结论](研究结论.md) · [Proof audit](proof_audit.md) · [Novelty audit](novelty_audit.md)

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## Four exact pillars

| Pillar | Research results | Conditions |
|---|---|---|
| I. Adaptive read | Exact deterministic full-ball minimax error; Gaussian adaptive design reduces exactly to fixed design; sharp subset-frame certificates; local constant-archive derivative even with content keys; exact adaptive prefix threshold search. | Joint adversarial or independent Gaussian noise as stated; no extra history channel. General content-coupled global minimax remains open. |
| II. Group and order | Haar margin/risk, rank/head-count nonclosure; histogram, necklace, Gram orientation, homometric pair; exact threshold order and margins; k-hop path order; finite state capacities and hop-space transition. | Score order differs from arbitrary nonlinear heads/MLPs. Typed graph and streaming inputs; not an unrestricted language-model classification. |
| III. End-to-end | Actual finite-word attention/residual/MLP exact binary logits; 1,048,576 independent input bits versus 557,888 shared-state bit cap at explicit matched resources; typed local-oracle reverse separation; same-chunk identity; simulation boundaries. | Explicit input, arithmetic, buffering, and batched oracle rules. Not general Transformer incomparability. |
| IV. Reachable compression | Raw and passive dimension ceilings; actual independent-layer causal continuation witness; exact grouped rank, normalizer-preserving width correction, calibrated JS and joint key/value observability; equal spectral data yet 2 vs 4 channels; strong NP-hard arbitrary grouping, greedy contiguous exact feasibility. | Finite fixed query/position evaluation interface; raw rank not task rank; no universal JS optimizer or checkpoint performance theorem. |

## Verification

1,144,251 exact supporting assertions across nine modules, no empirical checkpoints. All author details and vector figures embedded in PDF. No general priority or Perceptrons historical-impact claim; independent mathematical peer review remains needed.

- ch1.tex, ch1b.tex: deterministic, randomized/Gaussian and content-dependent read interfaces.
- ch2.tex: group, order and memory.
- ch3.tex: end-to-end finite-word and oracle constructions.
- ch4a.tex, ch4b.tex, ch4c.tex: reachable state, multi-channel compression and allocation.
- verify.py and exact_certificates.py: standard-library entry point and modular checks.
- adaptive_limits, order_vs_memory, grouping_and_cut: PDF and PNG analytic illustrations.

Run from this directory:

    python verify.py
    sha256sum -c SHA256SUMS
    sh build.sh

Optional figure regeneration: python make_figures.py (NumPy and Matplotlib). Study I remains a separate byte-locked study.
