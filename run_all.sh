#!/usr/bin/env bash
set -e
mkdir -p results
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc)}
make
for k in vector_add matmul reduction; do
    echo "Running $k ..."
    ./$k > results/$k.csv
done
python3 plot.py
echo "Done. See results/"
