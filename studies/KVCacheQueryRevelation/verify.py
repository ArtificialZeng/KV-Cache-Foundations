#!/usr/bin/env python3
# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
from exact_certificates import Checks, check_carrier, check_fusion, check_trees, check_dim, check_precision
checks=Checks()
for name,fn in [
    ('Attention subset-sum and finite precision',check_carrier),
    ('Nonlinear encoding fibers and fusion',check_fusion),
    ('Optimal adaptive bit-probe decision trees',check_trees),
    ('Orthogonal dimension and redundant block tables',check_dim),
    ('Precision and moment compression',check_precision)]:
    start=checks.n
    fn(checks)
    print(f'{name}: {checks.n-start:,} assertions PASS',flush=True)
print(f'TOTAL: {checks.n:,} exact supporting assertions PASS',flush=True)
