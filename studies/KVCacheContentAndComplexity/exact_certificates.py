"""Run individual exact finite checks. Counts do not certify general theorems."""
from importlib import import_module
MODULES=[
    ("I: content peaks, variance and symmetry","ch1_checks"),
    ("I: moment recovery and collision order","moment_checks"),
    ("I: joint bit/read and adversarial feedback","bridge_checks"),
    ("II: finite-precision table composition and matched cuts","ch2_checks"),
    ("III: output-space factorization, geometry and grouping","ch3_checks"),
    ("IV-A: normalized operational carrier","ch4a_checks"),
    ("IV-B: depth energy, buffer and stability","ch4b_checks")]
def run():
    total=0
    for name,module in MODULES:
        n=import_module(module).run()
        assert isinstance(n,int) and n>0
        print(f"{name}: {n:,} exact supporting assertions PASS",flush=True)
        total+=n
    print(f"TOTAL: {total:,} exact supporting assertions PASS",flush=True)
    return total
if __name__=='__main__': run()
