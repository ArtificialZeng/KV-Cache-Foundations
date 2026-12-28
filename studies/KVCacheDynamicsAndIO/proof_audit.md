# Internal mathematical referee audit — Study IV

**Author:** Zijian Zeng  
**Affiliation:** PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA  
**ORCID:** 0000-0002-6038-5155  
**Email:** ShawnZengAI@outlook.com

Two independent internal referee passes reviewed the mathematical text and flagged assumptions and missing countermodels; the final integration pass additionally examined the changed constructions and ran all certificates. These are AI-assisted internal review passes, not external peer review or machine formalization.

| Subject | Referee A | Referee B | Resolution |
|---|---|---|---|
| Closed-loop scalar/metric gain, commit map | Checked scalar attainment, open-loop versus sequential chunk formula, path coupling; requested explicit causal attention example and first-flip test | Independent root review of this author-contributed chapter; checked affine and stochastic recursions | Added literal one-head uniform attention model, unique-reference-margin horizon, shared-read gain and explicit scope for actual state reset. |
| CPW two-layer transfer | Verified actual late-query schedule, padded final party, reply budget; independently identified seed anticipation and K+V entropy cut | Read Definition 2.1, Eqs. (4)–(5), Lemma 3.1, Theorem 4.1; graph premises and exact integer address/underflow checked | Distinguish fixed inputs from generated-token edges, final package from final lookup, source architecture and finite-arithmetic abstraction; no strict pre/post lower merely from graph. Final K+V threshold separation independently rechecked, including the 1,077,731,863,616-bit minimum state gap. |
| Joint Euclidean zero-error read | Verified exact radius interval criterion, 4-vs-3 constants, high-noise phase, Borel triangular bijection; requested separate signal-ball treatment | Independently checked pairwise and triple/four active-message inequalities, upper packing, high-noise, dimension-uniform bounds, varying center ranges | Added signal-ball theorem. Strict inequalities for closed noise balls, explicit deterministic/causal quantifier, Borel hypothesis only where needed. |
| Bounded-query output compression | Verified affine and Vandermonde proofs, bounded teacher alternation, arbitrary-rank and two-atom exact minimax | Independently recomputed cubic crossing, rational bounds and feasibility of bounded attaining values | Use independently optimized head values for a stronger shared-K lower; no claim relaxed optimum applies unchanged to shared-V GQA. Downstream observability only if a lower singular bound holds. |
| Mandatory scan and absorption | Checked typed residency, ledger, feature iff and ridge; requested explicit RMS ray no-go | Checked read lower with nonzero query components, scratch/consecutive residency and aliasing, RMS ray and staged-materialization ridge algebra | Partial residence invalidates blanket no-bandwidth-savings claim; nonlinear/positional feature exceptions retained; separate storage, reads, writes, FLOPs and model timing. |
| Combined resource/fidelity theorem | All inequalities checked under declared independent input bounds and cold dense scans | Checked endpoint cases and nonzero normed space assumption | Necessary/sufficient only in the explicitly declared robust scalar/ideal roofline model, and not a hardware latency or general model fidelity theorem. |

## Counterexample-first corrections

- **Teacher-forcing mismatch:** small local defects along an exact trajectory do not control transverse evolution. A literal one-head model flips irreversibly even when every later cache is exactly recomputed on its own generated prefix.
- **Commit timing:** the tempting claim that CPW two-map composition forces post-L export is false. The seed sees its address, finishes the first lookup in layer 1 and commits it pre-L. The later lookup does not need to commit. A post-export-specific schedule fails if unchanged under pre-export, but this is not a class lower bound.
- **Noise:** the exact box-noise no-adaptive-gain law does not extend to joint Euclidean energy. The four-versus-three proof is a strict comparison at one fixed finite energy interval, not the entire capacity function.
- **Output:** shared-value rank is not enough; arbitrary replacement values can compensate raw logit mismatch. We isolate fixed probes and bound joint optimization, allowing independent values even for the shared-K lower bound.
- **IO:** partial pinning yields bandwidth savings without vertical fusion. Full cold query necessity does not imply repeat necessity with arbitrary summaries. RoPE can intertwine or be decoupled. Nonlinearity may already be in a stored common feature.
- **Jevons:** increasing context under fixed storage need not degrade every trained model; the exact strict loss is a worst-case statement in the typed dense, finite-gap, fixed-gain model. Hard masks, smaller effective tail mass and improved gains can evade it.

## What remains unresolved

A general exact Euclidean-feedback capacity function for all dimensions/radii; an unconditional strict post-L versus pre-L class separation at the same unrestricted resources; universal low-dimensional fixed-query output-approximation characterization; unrestricted arbitrary-schedule I/O optimality and measured hardware latency; verified stability constants for trained, rather than constructed, trajectories. These are explicitly not disguised as proved claims. Verification scripts use integer and rational arithmetic to check finite witnesses, not to certify these open questions.
