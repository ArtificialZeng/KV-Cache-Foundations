"""Run finite supporting checks independently of manuscript proofs.

Certifiers use integer/Fraction arithmetic (including rational intervals
for logarithms). These are not formal proofs of continuous or
asymptotic statements.
"""
from importlib import import_module
def run():
    total=0
    for i in range(1,7):
        count=import_module(f"ch{i}_checks").run()
        assert isinstance(count,int) and count>0
        print(f"Chapter {i}: {count:,} exact supporting assertions")
        total+=count
    count=import_module("integrated_checks").run()
    print(f"Cross-chapter calibrations: {count:,} exact supporting assertions")
    total+=count
    print(f"TOTAL: {total:,} exact supporting assertions PASS")
    return total
if __name__=="__main__": run()
