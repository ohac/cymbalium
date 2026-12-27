"""Build the offline ABI v2 Guest and bind its projects to its actual digest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/cy7c3"
PLUGIN = "org.cymbalium.stateful"


HIHAT_PLUGIN = "org.cymbalium.hihat-stateful"
HIHAT_OUT = ROOT / "outputs/cy7c4b"
EXTERNAL_OUT = ROOT / "outputs/cy7c5c"


def build(*, hihat=False, external_input=False):
    if hihat and external_input:
        raise ValueError("Hi-Hat and external-input Guest builds are separate")
    output = HIHAT_OUT if hihat else EXTERNAL_OUT if external_input else OUT
    target_dir = ROOT / ("target/hh" if hihat else "target/cy7c5c" if external_input else "target")
    templates = ROOT / "examples/functone-v2"
    if hihat:
        templates /= "hihat"
    target = "wasm32-unknown-unknown"
    flags = "-C target-feature=+simd128 -C link-arg=--max-memory=67108864"
    features = ["--features", "hihat"] if hihat else (
        ["--features", "external-input"] if external_input else [])
    subprocess.run(["cargo", "build", "--frozen", "--release", "--target", target,
                    "--target-dir", target_dir, "-p", "cymbalium-functone-v2", *features],
                   cwd=ROOT, env=dict(os.environ, RUSTFLAGS=flags), check=True)
    wasm = (target_dir / target / "release/cymbalium_functone_v2.wasm").read_bytes()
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
    if hihat:
        manifest["plugin_id"] = HIHAT_PLUGIN
        manifest["events"].append("pedal")
        manifest["parameters"] = [{"id": "preset", "value_type": "string", "required": False,
                                   "max_length": 17, "default": "cy5_hihat_14_pair"}]
    if external_input:
        manifest_template = ROOT / "examples/functone-v2/external-input/manifest-v2.json.in"
        manifest = json.loads(manifest_template.read_text().replace("@MODULE_SHA256@", digest))
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    if len(data) > 65536:
        raise ValueError("Manifest exceeds 64 KiB")
    bundle = output / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "module.wasm").write_bytes(wasm)
    (bundle / "plugin.json").write_bytes(data)
    for template in templates.glob("*.json"):
        (output / template.name).write_text(template.read_text().replace("@MODULE_SHA256@", digest))
    print(bundle, len(wasm), digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hihat", action="store_true", help="build the dedicated Pedal Guest")
    parser.add_argument("--external-input", action="store_true",
                        help="build the CY7c.5c external excitation Resonator Guest")
    args = parser.parse_args()
    build(hihat=args.hihat, external_input=args.external_input)
