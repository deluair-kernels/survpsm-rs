#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if compgen -G '.github/workflows/*.yml' >/dev/null || compgen -G '.github/workflows/*.yaml' >/dev/null; then
  echo "Hosted workflows forbidden" >&2
  exit 1
fi
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
clang -std=c11 -O3 -ffp-contract=off -D_POSIX_C_SOURCE=200809L benchmarks/reference.c -lm -o target/reference
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 benchmarks/check.py
