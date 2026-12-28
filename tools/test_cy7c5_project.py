#!/usr/bin/env python3
"""Exercise CY7c.5c Bundles through the CY7c.5b Project v2 Production CLI."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import wave

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/functone-v2/external-input"
OUT = ROOT / "outputs/cy7c5-project"
INSTRUMENT_ID = "org.cymbalium.stateful"
RESONATOR_ID = "org.cymbalium.plate-external-resonator"
INSTRUMENT_BUNDLE = ROOT / "outputs/cy7c3/bundle"
RESONATOR_BUNDLE = ROOT / "outputs/cy7c5c/bundle"
FUNCTONE_ROOT = Path(os.environ.get("FUNCTONE_ROOT", "/home/ohashi/work/functone"))
FUEL = ["--plugin-fuel-per-call", "1000000000"]
FUEL_TOTALS = ["--plugin-fuel-per-note", "1000000000000",
               "--plugin-fuel-total", "10000000000000"]


def run(command, *, ok=True):
    result = subprocess.run(command, capture_output=True, text=True)
    if ok and result.returncode:
        raise RuntimeError(f"command failed: {command}\n{result.stdout}\n{result.stderr}")
    if not ok and result.returncode == 0:
        raise RuntimeError(f"expected rejection: {command}\n{result.stdout}\n{result.stderr}")
    if result.stdout.lstrip().startswith("{"):
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError:
            pass
    return result


def render(cli, project, output, *options, bundle=RESONATOR_BUNDLE):
    base = [cli, "project", "render", str(project), "-o", str(output), "--json", *FUEL, *FUEL_TOTALS,
            "--plugin-bundle", f"{INSTRUMENT_ID}={INSTRUMENT_BUNDLE}",
            "--plugin-bundle", f"{RESONATOR_ID}={bundle}", *options]
    return run(base)


def pcm24(path):
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 48_000, 3)
        return wav.readframes(wav.getnframes())


def decode_pcm24(raw):
    samples = []
    for offset in range(0, len(raw), 3):
        extension = b"\xff" if raw[offset + 2] & 0x80 else b"\x00"
        value = int.from_bytes(raw[offset:offset + 3] + extension, "little", signed=True)
        samples.append(value / 8_388_608.0)
    return samples


def q28_to_pcm24(path):
    raw = Path(path).read_bytes()
    if len(raw) % 4:
        raise ValueError("Q4.28 file has a partial frame")
    out = bytearray()
    for offset in range(0, len(raw), 4):
        q = int.from_bytes(raw[offset:offset + 4], "little", signed=True)
        magnitude = abs(q)
        quotient, remainder = divmod(magnitude, 32)
        if remainder > 16 or (remainder == 16 and quotient & 1):
            quotient += 1
        encoded = max(-8_388_608, min(8_388_607, -quotient if q < 0 else quotient))
        out.extend((encoded & 0xFFFFFF).to_bytes(3, "little"))
    return bytes(out)


def write_q28_as_wav(raw_path, wav_path):
    Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(3)
        wav.setframerate(48_000)
        wav.writeframes(q28_to_pcm24(raw_path))


def build_direct_reference(instrument_bundle, resonator_bundle, source_raw, resonator_raw):
    target = Path("/tmp/cy7c5-project-host-target2")
    run(["cargo", "build", "--manifest-path", str(FUNCTONE_ROOT / "Cargo.toml"), "--locked", "--offline",
         "--release", "--target-dir", str(target), "-p", "functone-plugin-host",
         "--features", "wasmtime"])
    host = next((target / "release").glob("libfunctone_plugin_host*.rlib"))
    api = next((target / "release/deps").glob("libfunctone_plugin_api*.rlib"))
    dep = ["-L", f"dependency={target / 'release'}",
           "-L", f"dependency={target / 'release/deps'}"]
    for path in (target / "release/build").glob("*/out"):
        dep.extend(["-L", f"dependency={path}"])
    binary = OUT / "direct-reference"
    run(["rustc", "--edition=2021", "-C", "opt-level=2", *dep,
         "--extern", f"functone_plugin_host={host}", "--extern", f"functone_plugin_api={api}",
         str(ROOT / "tools/cy7c5_project_reference.rs"), "-o", str(binary)])
    run([str(binary), str(instrument_bundle), str(resonator_bundle), str(source_raw), str(resonator_raw)])


def main():
    cli = os.environ.get("FUNCTONE")
    if not cli:
        raise SystemExit("Set FUNCTONE to the plugin-wasmtime build of the CY7c.5b CLI")
    if not INSTRUMENT_BUNDLE.is_dir() or not RESONATOR_BUNDLE.is_dir():
        raise SystemExit("Build the CY7c.3 Instrument and CY7c.5c Resonator Bundles first")
    OUT.mkdir(parents=True, exist_ok=True)
    instrument_manifest = json.loads((INSTRUMENT_BUNDLE / "plugin.json").read_text())
    resonator_manifest = json.loads((RESONATOR_BUNDLE / "plugin.json").read_text())
    instrument_hash = instrument_manifest["sha256"]
    resonator_hash = resonator_manifest["sha256"]
    projects = {}
    for name in ("resonator-only", "dry-plus-resonator", "fanout"):
        text = (EXAMPLES / f"{name}.json").read_text()
        text = text.replace("@INSTRUMENT_SHA256@", instrument_hash)
        text = text.replace("@RESONATOR_SHA256@", resonator_hash)
        path = OUT / f"{name}.json"
        path.write_text(text)
        projects[name] = path

    primary = projects["resonator-only"]
    validation = run([cli, "project", "validate", str(primary), "--json",
                      "--plugin-bundle", f"{INSTRUMENT_ID}={INSTRUMENT_BUNDLE}",
                      "--plugin-bundle", f"{RESONATOR_ID}={RESONATOR_BUNDLE}"])
    assert validation["status"] == "success" and validation["guest_dsp_executed"] is False
    full_path = OUT / "resonator-only.wav"
    first = render(cli, primary, full_path)
    repeat_path = OUT / "resonator-only-repeat.wav"
    second = render(cli, primary, repeat_path)
    assert full_path.read_bytes() == repeat_path.read_bytes()
    node_path = OUT / "resonator-node.wav"
    render(cli, primary, node_path, "--graph", "main", "--node", "resonator", "--port", "output")
    assert full_path.read_bytes() == node_path.read_bytes()
    source_node_path = OUT / "source-node.wav"
    render(cli, primary, source_node_path, "--graph", "main", "--node", "plate", "--port", "audio")
    range_path = OUT / "resonator-range.wav"
    render(cli, primary, range_path, "--range", "12000f:36000f")
    all_pcm = pcm24(full_path)
    assert pcm24(range_path) == all_pcm[12_000 * 3:36_000 * 3]
    stems_dir = OUT / "stems"
    if stems_dir.exists():
        shutil.rmtree(stems_dir)
    run([cli, "stems", "render", str(primary), "--output-dir", str(stems_dir), "--json",
         *FUEL, *FUEL_TOTALS, "--plugin-bundle", f"{INSTRUMENT_ID}={INSTRUMENT_BUNDLE}",
         "--plugin-bundle", f"{RESONATOR_ID}={RESONATOR_BUNDLE}"])
    assert (stems_dir / "resonator.wav").read_bytes() == full_path.read_bytes()

    source_raw = OUT / "direct-source.q28"
    resonator_raw = OUT / "direct-resonator.q28"
    build_direct_reference(INSTRUMENT_BUNDLE, RESONATOR_BUNDLE, source_raw, resonator_raw)
    source_raw_bytes = source_raw.read_bytes()
    source_samples = [int.from_bytes(source_raw_bytes[i:i + 4], "little", signed=True)
                      for i in range(0, len(source_raw_bytes), 4)]
    assert all(sample == 0 for sample in source_samples[32_768:])
    assert q28_to_pcm24(source_raw) == pcm24(source_node_path)
    assert q28_to_pcm24(resonator_raw) == all_pcm

    # Lowering only the declared block cap exercises identical timeline input at 512.
    small_bundle = OUT / "resonator-512-bundle"
    if small_bundle.exists():
        shutil.rmtree(small_bundle)
    shutil.copytree(RESONATOR_BUNDLE, small_bundle)
    small_manifest = json.loads((small_bundle / "plugin.json").read_text())
    small_manifest["resources"]["max_block_frames"] = 512
    (small_bundle / "plugin.json").write_text(json.dumps(small_manifest, indent=2) + "\n")
    block512 = OUT / "resonator-block-512.wav"
    block_report = render(cli, primary, block512, bundle=small_bundle)
    assert block512.read_bytes() == full_path.read_bytes()

    dry_project = projects["dry-plus-resonator"]
    dry_path = OUT / "dry-plus-resonator.wav"
    dry_report = render(cli, dry_project, dry_path)
    fanout_project = projects["fanout"]
    fanout_path = OUT / "fanout.wav"
    fanout_report = render(cli, fanout_project, fanout_path)
    blocks = 12  # 48,000 frames at the production graph's 4096-frame cap
    assert fanout_report["instance_count"] == 3
    assert fanout_report["process_calls"] == blocks * 3, fanout_report
    fanout_stems = OUT / "fanout-stems"
    if fanout_stems.exists():
        shutil.rmtree(fanout_stems)
    run([cli, "stems", "render", str(fanout_project), "--output-dir", str(fanout_stems), "--json",
         *FUEL, *FUEL_TOTALS, "--plugin-bundle", f"{INSTRUMENT_ID}={INSTRUMENT_BUNDLE}",
         "--plugin-bundle", f"{RESONATOR_ID}={RESONATOR_BUNDLE}"])
    for node in ("resonator_a", "resonator_b"):
        node_wav = OUT / f"{node}-node.wav"
        render(cli, fanout_project, node_wav, "--graph", "main", "--node", node, "--port", "output")
        assert node_wav.read_bytes() == (fanout_stems / f"{node}.wav").read_bytes()

    protected = OUT / "protected.wav"
    sentinel = b"CY7c5 protected output sentinel"
    protected.write_bytes(sentinel)
    run([cli, "project", "render", str(primary), "-o", str(protected), "--json",
         "--plugin-fuel-per-call", "1", "--plugin-bundle", f"{INSTRUMENT_ID}={INSTRUMENT_BUNDLE}",
         "--plugin-bundle", f"{RESONATOR_ID}={RESONATOR_BUNDLE}"], ok=False)
    assert protected.read_bytes() == sentinel
    run([cli, "project", "render", str(primary), "-o", str(protected), "--json", *FUEL,
         "--limit", "intermediate_channel_frames=1",
         "--plugin-bundle", f"{INSTRUMENT_ID}={INSTRUMENT_BUNDLE}",
         "--plugin-bundle", f"{RESONATOR_ID}={RESONATOR_BUNDLE}"], ok=False)
    assert protected.read_bytes() == sentinel
    mismatch = json.loads(primary.read_text())
    next(node for node in mismatch["nodes"] if node["id"] == "resonator")["module_sha256"] = "0" * 64
    mismatch_path = OUT / "bad-project-hash.json"
    mismatch_path.write_text(json.dumps(mismatch))
    run([cli, "project", "validate", str(mismatch_path), "--json",
         "--plugin-bundle", f"{INSTRUMENT_ID}={INSTRUMENT_BUNDLE}",
         "--plugin-bundle", f"{RESONATOR_ID}={RESONATOR_BUNDLE}"], ok=False)
    assert protected.read_bytes() == sentinel
    bad_bundle = OUT / "bad-resonator-bundle"
    if bad_bundle.exists():
        shutil.rmtree(bad_bundle)
    shutil.copytree(RESONATOR_BUNDLE, bad_bundle)
    bad_manifest = json.loads((bad_bundle / "plugin.json").read_text())
    bad_manifest["sha256"] = "0" * 64
    (bad_bundle / "plugin.json").write_text(json.dumps(bad_manifest))
    run([cli, "project", "render", str(primary), "-o", str(protected), "--json", *FUEL,
         "--plugin-bundle", f"{INSTRUMENT_ID}={INSTRUMENT_BUNDLE}",
         "--plugin-bundle", f"{RESONATOR_ID}={bad_bundle}"], ok=False)
    assert protected.read_bytes() == sentinel

    decoded = decode_pcm24(all_pcm)
    tail = decoded[32_768:]
    tail_peak = max((abs(value) for value in tail), default=0.0)
    threshold = max(tail_peak * 0.01, 1.0 / 8_388_608.0)
    tail_last = max((index for index, value in enumerate(tail) if abs(value) >= threshold), default=-1)
    summary = {
        "validation": validation,
        "full": first,
        "repeat_sha256": hashlib.sha256(repeat_path.read_bytes()).hexdigest(),
        "block_512": block_report,
        "dry_plus_resonator": dry_report,
        "fanout": fanout_report,
        "wave_sha256": hashlib.sha256(full_path.read_bytes()).hexdigest(),
        "raw_source_q28_sha256": hashlib.sha256(source_raw.read_bytes()).hexdigest(),
        "raw_resonator_q28_sha256": hashlib.sha256(resonator_raw.read_bytes()).hexdigest(),
        "output_frames": 48_000,
        "sample_rate": 48_000,
        "tail_start_frame": 32_768,
        "peak": max(map(abs, decoded), default=0.0),
        "rms": math.sqrt(sum(value * value for value in decoded) / len(decoded)),
        "tail_peak": tail_peak,
        "tail_duration_above_minus_40_db_ms": max(0, tail_last + 1) / 48.0,
        "pcm24_saturated_frames": sum(1 for offset in range(0, len(all_pcm), 3)
                                       if all_pcm[offset:offset + 3] in
                                       (b"\x00\x00\x80", b"\xff\xff\x7f")),
        "protected_output_failures": 3,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
