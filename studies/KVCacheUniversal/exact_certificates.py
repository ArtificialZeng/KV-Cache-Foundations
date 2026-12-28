"""Standard library finite supporting certificates; no numerical neural training."""
from importlib import import_module
MODULES=(
    ("I adaptive", "ch1_checks"),
    ("I Bayesian", "bayes_checks"),
    ("I prefix sparse", "sparse_checks"),
    ("II invariance and order", "ch2_checks"),
    ("III finite-word/oracle", "ch3_checks"),
    ("IV reachable maps", "ch4a_checks"),
    ("IV normalizers", "ch4b_checks"),
    ("IV allocation", "allocation_checks"),
    ("Integrated resource checks", "bridge_checks"),
)
def run():
    total=0
    for label,module in MODULES:
        n=import_module(module).run()
        assert isinstance(n,int) and n>0
        total+=n
        print(f"{label}: {n:,} exact supporting assertions PASS")
    print(f"TOTAL: {total:,} exact supporting assertions PASS")
    return total
if __name__=="__main__":run()
