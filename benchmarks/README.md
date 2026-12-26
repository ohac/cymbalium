# Cymbalium Benchmarks

CY6a baseline single-threaded `f64` scalar performance is measured via
`tools/compare_python_rust.py` against the release binary (`target/release/cymbalium`)
under `nice -n 15`.

Dedicated micro-benchmarks (`f64` scalar vs `f32` SIMD vs `wasm32`) will be added in **CY6d**.
