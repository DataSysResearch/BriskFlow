#!/bin/bash
set -eu
: "${OUT:?set OUT to a temporary binary directory}"
flags='-O3 -ffp-contract=off -std=c++20 -Wall -Wextra -march=armv8.2-a+dotprod -fopenmp -I.'
sed '/^struct alignas(128) Cursor/,$d' slab.cpp > "$OUT/slab_types.h"
g++ $flags -I"$OUT" index/index.cpp -o "$OUT/index"
g++ $flags slab.cpp -o "$OUT/slab"
g++ $flags -DVS_PACKED slab.cpp -o "$OUT/pack"
g++ $flags -I"$OUT" index/striped.cpp -o "$OUT/striped"
