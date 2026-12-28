# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
"""Exact finite certificates; the analytical proofs reside in the manuscript."""
from importlib import import_module
MODULES=[
 ("I: closed-loop, commit and path coupling","check1","run"),
 ("I: one-head contamination","synthesis_checks","contamination"),
 ("I: shared commit gains","synthesis_checks","shared_amplification"),
 ("II: two-layer composition and commit graph","check2","run"),
 ("III-A: Euclidean feedback","check3a","run"),
 ("III-B: joint fixed-query compression","check3b","run"),
 ("IV: cache IO and absorption","check4","run"),
 ("Synthesis: typed resource-fidelity frontier","synthesis_checks","run"),
]
def run():
 total=0
 for title,module,fn in MODULES:
    n=getattr(import_module(module),fn)()
    assert isinstance(n,int) and n>0
    total+=n
    print(f"{title}: {n:,} exact supporting assertions PASS",flush=True)
 print(f"TOTAL: {total:,} exact supporting assertions PASS",flush=True)
 return total
if __name__=="__main__":run()
