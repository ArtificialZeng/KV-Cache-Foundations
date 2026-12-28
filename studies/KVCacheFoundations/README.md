# Study I — The Mathematical Limits of KV-Cached Causal Attention

[Manuscript PDF](manuscript.pdf) · [LaTeX](manuscript.tex) · [Chinese conclusions](研究结论.md) · [Proof audit](proof_audit.md) · [Novelty and source audit](novelty_audit.md)

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

## The main boundaries

A causal cache is a sufficient state only relative to a family of future outputs. It is not universally minimal by virtue of being called a cache. Exact grouped-measure identifiability and free-chart continuous dimension show what can be recovered under explicitly admitted query/append operations. Joint multi-layer observable width, finite-bit cut and conditional geometry then distinguish storage capacity from readout compatibility. Finite optimal quantization and a Gaussian archive rate frontier explain when prediction sufficiency does not imply archive sufficiency. At chunk seams, representation energy is conserved in a precise quadratic sense; attention JS may behave differently. Exact logit-dilution and spectral-budget theorems reveal robustness costs even when a cache stores all values.

## Files

| File | Purpose |
|---|---|
| manuscript.tex, ch1.tex–ch6.tex, references.tex | Self-contained structured monograph source |
| manuscript.pdf | Compiled monograph |
| verify.py, exact_certificates.py, ch1_checks.py–ch6_checks.py, integrated_checks.py | Standard-library exact finite verification |
| verification.txt | Fresh 332,078-assertion pass log |
| resource_depth.pdf/png; seam_observability.pdf/png; capacity_conditioning.pdf/png | Vector and PNG analytic figures |
| make_figures.py | Regenerates figures with NumPy and Matplotlib |
| proof_audit.md, novelty_audit.md | Claim-wise proof, comparator and primary-source review |
| SHA256SUMS | Artifact integrity |

```sh
python verify.py
sha256sum -c SHA256SUMS
sh build.sh
```

Mathematical proofs and finite checks are not formal proof-assistant verification. We inspected the pinned LastKV source and official author pages. The supplied paper PDF and OpenReview PDF were inaccessible; primary-source scope and empirical caveats are explicit in the audit. No model weights or training data were used, and no claims of universal checkpoint failure or priority over the existing literature are made.
