#!/usr/bin/env bash
set -euo pipefail
RUSTFLAGS="-C target-feature=+simd128,-relaxed-simd" cargo build --target wasm32-unknown-unknown --release
WASM="target/wasm32-unknown-unknown/release/schrodinger_quantum_simd128.wasm"
echo "Built $WASM"
