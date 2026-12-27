"""CY7c.3 production Wasmtime integration. Set FUNCTONE to the plugin-enabled CLI."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

from build_functone_v2 import OUT, PLUGIN, build

BUNDLE = OUT / "bundle"
FUEL = ("--plugin-fuel-per-call", "100000000")


def pcm(path):
    with wave.open(str(path)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 3, 48000)
        return wav.readframes(wav.getnframes())


def smoke(work):
    def cli(*args, bundle=BUNDLE, error=None):
        command = [os.environ.get("FUNCTONE", "functone"), *args,
                   "--plugin-bundle", f"{PLUGIN}={bundle}", "--json"]
        run = subprocess.run(command, env=dict(os.environ, FUNCTONE_PLUGIN_DIR=str(work / "store")),
                             capture_output=True, text=True)
        if (run.returncode == 0) != (error is None):
            raise RuntimeError((command, run.stdout, run.stderr))
        report = json.loads(run.stdout)
        if error:
            assert error in report["message"].lower(), report
        else:
            assert report["status"] == "success", report
        return report

    small = work / "small"
    shutil.copytree(BUNDLE, small)
    manifest = json.loads((small / "plugin.json").read_text())
    manifest["resources"]["max_block_frames"] = 512
    (small / "plugin.json").write_text(json.dumps(manifest))

    for name in ("plate", "ride"):
        project = OUT / f"{name}.json"
        assert cli("project", "validate", project)["guest_dsp_executed"] is False
        render = ("project", "render", project, *FUEL)
        full = OUT / f"{name}.wav"
        report = cli(*render, "-o", full)
        print(name, report["wav_sha256"], report["fuel"], flush=True)
        assert report["process_calls"] == 24 and len(pcm(full)) == 96000 * 3 and any(pcm(full))
        test = work / "compare.wav"
        for extra in ((), ("--node", name, "--port", "audio")):
            cli(*render, *extra, "-o", test)
            assert full.read_bytes() == test.read_bytes()
        assert cli(*render, "-o", test, bundle=small)["process_calls"] == 188
        assert full.read_bytes() == test.read_bytes()
        cli(*render, "--range", "60001f:85000f", "-o", test)
        assert pcm(full)[60001*3:85000*3] == pcm(test)
        stems = work / name
        cli("stems", "render", project, *FUEL, "--output-dir", stems)
        assert full.read_bytes() == (stems / f"{name}.wav").read_bytes()

        # Select both stores in one render. A second, unstruck instance adds silence.
        graph = json.loads(project.read_text())
        graph["nodes"].extend([dict(type="event_producer", id="empty", events=[]),
                               dict(graph["nodes"][1], id="quiet")])
        graph["connections"].append(dict(graph["connections"][0], event_node="empty",
                                         instrument_node="quiet"))
        graph["outputs"][0]["nodes"].append("quiet")
        pair = work / "pair.json"
        pair.write_text(json.dumps(graph))
        assert cli("project", "render", pair, *FUEL, "-o", test)["instance_count"] == 2
        assert full.read_bytes() == test.read_bytes()
        cli("project", "render", pair, *FUEL, "--node", "quiet", "--port", "audio", "-o", test)
        assert not any(pcm(test))

    protected = work / "protected.wav"
    protected.write_bytes(b"unchanged")
    ride = OUT / "ride.json"
    for cap, stage in [(10000000, "create"), (60000000, "process")]:
        failure = cli("project", "render", ride, "--plugin-fuel-per-call", str(cap),
                      "-o", protected, error=f"fuel exhausted during {stage}")
        assert failure["code"] == "fuel_exhaustion"
        assert protected.read_bytes() == b"unchanged"
    for option in ("--plugin-fuel-per-note", "--plugin-fuel-total"):
        failure = cli("project", "render", ride, *FUEL, option, "150000000",
                      "-o", protected, error="fuel exhausted during process")
        assert failure["code"] == "fuel_exhaustion"
        assert protected.read_bytes() == b"unchanged"
    bad = json.loads(ride.read_text())
    bad["nodes"][1]["module_sha256"] = "0" * 64
    mismatch = work / "bad.json"
    mismatch.write_text(json.dumps(bad))
    cli("project", "render", mismatch, *FUEL, "-o", protected, error="sha-256")
    manifest["sha256"] = "0" * 64
    (small / "plugin.json").write_text(json.dumps(manifest))
    cli("project", "render", ride, *FUEL, "-o", protected, bundle=small, error="sha")
    assert protected.read_bytes() == b"unchanged"


if __name__ == "__main__":
    build()
    subprocess.run(["node", "-e", """
        const m = new WebAssembly.Module(require('fs').readFileSync(process.argv[1]));
        require('assert').deepStrictEqual(WebAssembly.Module.imports(m), []);
    """, BUNDLE / "module.wasm"], check=True)
    with tempfile.TemporaryDirectory() as directory:
        smoke(Path(directory))
    print("CY7c.3 smoke passed")
