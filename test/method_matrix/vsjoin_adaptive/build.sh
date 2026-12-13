#!/bin/bash
set -eu
: "${OUT:?set OUT to a unique scratch directory}"
mkdir -p "$OUT"
for src in window reference adaptive slab elastic; do
  g++ -ffp-contract=off -O3 -std=c++20 -Wall -Wextra -march=armv8.2-a+dotprod -fopenmp "$src.cpp" -o "$OUT/$src"
done
g++ -ffp-contract=off -O3 -std=c++20 -Wall -Wextra -march=armv8.2-a+dotprod -fopenmp -DCOMPARE_GUIDED slab.cpp -o "$OUT/guided"
