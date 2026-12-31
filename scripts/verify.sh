#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if compgen -G '.github/workflows/*.yml' >/dev/null || compgen -G '.github/workflows/*.yaml' >/dev/null; then
  echo "Hosted workflows forbidden" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.events\.jsonl|\.last\.md|.*\.(DONE|log|dta)|target/.*|__pycache__/.*)$'; then
  echo 'Remove tracked runner or build artifacts' >&2
  exit 1
fi
python=/tmp/sota-venv/bin/python
if [[ ! -x "$python" ]]; then python=python3; fi
export RUSTFLAGS="-C target-cpu=native"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
cpu=-mcpu=native
case "$(uname -m)" in x86_64|amd64) cpu=-march=native ;; esac
clang -std=c11 -O3 "$cpu" -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -pthread benchmarks/reference.c -lm -o target/reference
"$python" benchmarks/check.py
"$python" benchmarks/tables.py
