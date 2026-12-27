"""Build the offline CY7c.3 Guest and bind both projects to its actual digest."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/cy7c3"
PLUGIN = "org.cymbalium.stateful"


def build():
    target = "wasm32-unknown-unknown"
    flags = "-C target-feature=+simd128 -C link-arg=--max-memory=67108864"
    subprocess.run(["cargo", "build", "--frozen", "--release", "--target", target,
                    "--target-dir", ROOT / "target", "-p", "cymbalium-functone-v2"],
                   cwd=ROOT, env=dict(os.environ, RUSTFLAGS=flags), check=True)
    wasm = (ROOT / "target" / target / "release/cymbalium_functone_v2.wasm").read_bytes()
    if len(wasm) > 32 * 1024**2:
        raise ValueError("Module exceeds 32 MiB")
    digest = hashlib.sha256(wasm).hexdigest()
    manifest = {
        "manifest_version": 2, "abi_version": 2, "kind": "instrument",
        "plugin_id": PLUGIN, "plugin_version": "0.1.0",
        "module": "module.wasm", "sha256": digest,
        "events": ["note_on", "note_off", "strike", "choke", "all_notes_off", "reset"],
        "audio": {"inputs": [], "outputs": [
            {"id": "audio", "channel_count": 1, "channel_layout": "mono",
             "sample_format": "q4_28_planar_i32_le"}]},
        "parameters": [
            {"id": "preset", "value_type": "string", "required": False,
             "max_length": 16, "default": "cy1_plate_128"},
            {"id": "stochastic_amount", "value_type": "f64", "required": False,
             "minimum": 0.0, "maximum": 1.0, "default": 0.0}],
        "queries": [],
        "resources": {"guest_memory_bytes": 67108864, "max_block_frames": 4096,
                      "max_events_per_block": 1024, "max_assets_bytes": 0},
    }
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    if len(data) > 65536:
        raise ValueError("Manifest exceeds 64 KiB")
    bundle = OUT / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "module.wasm").write_bytes(wasm)
    (bundle / "plugin.json").write_bytes(data)
    for template in (ROOT / "examples/functone-v2").glob("*.json"):
        (OUT / template.name).write_text(template.read_text().replace("@MODULE_SHA256@", digest))
    print(bundle, len(wasm), digest, flush=True)


if __name__ == "__main__":
    build()
