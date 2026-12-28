#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
functone_root=${FUNCTONE:-/home/ohashi/work/functone}
target_dir=${CY7C5C_HOST_TARGET_DIR:-/tmp/cy7c5c-functone-host-target}
native_target_dir=${CY7C5C_NATIVE_TARGET_DIR:-/tmp/cy7c5c-native-reference-target}
output_dir=${CY7C5C_OUTPUT_DIR:-"$repo_root/outputs/cy7c5c"}
bundle="$output_dir/bundle"

if [[ ! -f "$bundle/plugin.json" ]]; then
  echo "Build the CY7c.5c Guest first: tools/build_functone_v2.py --external-input" >&2
  exit 1
fi

cargo build --manifest-path "$functone_root/Cargo.toml" --locked --offline --release \
  --target-dir "$target_dir" -p functone-plugin-host --features wasmtime
host=$(find "$target_dir/release" -name 'libfunctone_plugin_host-*.rlib' -print -quit)
api=$(find "$target_dir/release" -name 'libfunctone_plugin_api-*.rlib' -print -quit)
if [[ -z "$host" || -z "$api" ]]; then
  echo "Could not locate Production Host release libraries in $target_dir/release" >&2
  exit 1
fi
dep_args=(-L "dependency=$target_dir/release" -L "dependency=$target_dir/release/deps")
while IFS= read -r dep_dir; do dep_args+=(-L "dependency=$dep_dir"); done \
  < <(find "$target_dir/release/build" -type d -name out -print)
rustc --edition=2021 -C opt-level=2 \
  "${dep_args[@]}" \
  --extern "functone_plugin_host=$host" \
  --extern "functone_plugin_api=$api" \
  "$repo_root/tools/cy7c5c_host_smoke.rs" -o "$output_dir/host-smoke"

"$output_dir/host-smoke" "$bundle" \
  "$output_dir/plate-external-input.wav" \
  "$output_dir/plate-external-input.q28"
cargo run --manifest-path "$repo_root/Cargo.toml" --locked --offline --release \
  --target-dir "$native_target_dir" -p cymbalium-functone-v2 \
  --features external-input --example cy7c5c-native-reference -- \
  "$output_dir/native-reference.q28"
cmp "$output_dir/plate-external-input.q28" "$output_dir/native-reference.q28"
sha256sum "$output_dir/plate-external-input.wav" "$output_dir/plate-external-input.q28"
