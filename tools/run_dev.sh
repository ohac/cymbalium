#!/usr/bin/env bash
# Load-limited NixOS devShell launcher for Cymbalium builds, tests, and CLI runs.
set -euo pipefail

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
export RAYON_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

exec nice -n 15 nix develop path:. --override-input nixpkgs nixpkgs --no-write-lock-file --command "$@"
