# Study III — Content-Coupled KV Memory and the Complexity of Causal Attention

[Manuscript PDF](manuscript.pdf) · [LaTeX](manuscript.tex) · [中文研究结论](研究结论.md) · [Novelty audit](novelty_audit.md) · [Proof audit](proof_audit.md) · [Verification](verification.txt)

| Pillar | Main theorems | Precise boundary |
|---|---|---|
| I. Global content-coupled reads | Sharp centered-box and ball peaks; dependent isotropic square-root standard-deviation escape vs independent-token concentration; peak-constrained feedback capacity and finite-message attainment; permutation and Wasserstein stability, sharp moment inverse exponent 1/n; exact box-noise feedback and joint cache/read budget. | Fixed centered domain or uncentered bound appropriate to archive. Gaussian power formula is only a strict upper bound, not peak capacity. Arbitrary sequence laws and key-map complexity are not free. |
| II. Oracle-free composition | Explicit forward two-layer reader; reverse-order segment doubling; same-resource three-layer direct-deep recurrent vs acyclic Full-KV separation via CPW padded block communication and opposite complete-state recall cut; exact intra-chunk collapse. | Finite decomposable arithmetic, GQA, specified deep-copy visibility, fixed input suffix, wide synthetic lookup alphabet, three-layer proof (not an unrestricted two-layer theorem). |
| III. Joint output compression | Exact wide free-query affine atom count and centered singular tail; strict fixed-query M-atom alternation; bounded-query/atom geometry; stochastic NMF zero-infimum hardness; strong NP-complete layer grouping; shared latent lift criterion. | Shared raw values vs separate/adapted values; exact vs infimum; fixed vs freely fitted queries; bounded vs unconstrained values. |
| IV. Positive and negative depth sharing | Actual uniformly bi-Lipschitz pre-RMSNorm reachable carrier; constant-error finite-bit packing; sharp centroid/endpoint path energy and total movement; softmax JS envelope; old-mass-sensitive buffer; projection mismatch and receiver stability. | Growing address width/logit scale/precision; reference-cache approximation and explicitly bounded receiver dynamics, not arbitrary trained rollout accuracy. |

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## Reproduction

    python3 verify.py
    sha256sum -c SHA256SUMS
    sh build.sh

All seven verifier modules use Python standard-library exact arithmetic or rigorous rational enclosures. **828,068 exact supporting assertions passed.** Optional plot regeneration: python3 make_figures.py (NumPy and Matplotlib). The analytic proofs, not the finite tests, establish the general theorems. Two internal referee passes and a primary-source audit are included.

## Figures

- [Peak and feedback](peak_and_feedback.pdf) · [PNG](peak_and_feedback.png)
- [Complexity and outputs](complexity_and_outputs.pdf) · [PNG](complexity_and_outputs.png)
- [Depth sharing](depth_sharing.pdf) · [PNG](depth_sharing.png)

Research draft for independent assessment. This is a rigorous extension of specific mathematical interfaces, not a universal impossibility theorem about all trained LastKV variants or certification of historical impact.
