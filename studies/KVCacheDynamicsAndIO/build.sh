#!/usr/bin/env sh
# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
set -eu
cd "$(dirname "$0")"
for i in 1 2 3; do
  pdflatex -halt-on-error -interaction=nonstopmode manuscript.tex
done
