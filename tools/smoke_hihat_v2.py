"""CY7c.4b production tests. All authorization is explicit and Store-local."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from build_functone_v2 import HIHAT_OUT as OUT, HIHAT_PLUGIN as PLUGIN, build
from smoke_functone_v2 import pcm

BUNDLE = OUT / "bundle"
FUEL = 1_000_000_000


def smoke(work):
    def cli(*args, bundle=BUNDLE, error=None):
        command = [os.environ.get("FUNCTONE", "functone"), *args,
                   "--plugin-bundle", f"{PLUGIN}={bundle}", "--json"]
        start = time.perf_counter()
        run = subprocess.run(command, env=dict(os.environ, FUNCTONE_PLUGIN_DIR=str(work / "store")),
                             capture_output=True, text=True)
        elapsed = time.perf_counter() - start
        if (run.returncode == 0) != (error is None):
            raise RuntimeError((command, run.stdout, run.stderr))
        report = json.loads(run.stdout)
        if error:
            assert error in report["message"].lower(), report
        else:
            assert report["status"] == "success", report
        report["wall_seconds"] = round(elapsed, 4)
        return report

    def render(project, dest, *extra, fuel=FUEL, **kw):
        return cli("project", "render", project, "-o", dest, "--plugin-fuel-per-call",
                   str(fuel), *extra, **kw)

    reports = {}
    for name in ("hihat", "partition", "chick"):
        project = OUT / f"{name}.json"
        assert cli("project", "validate", project)["guest_dsp_executed"] is False
        full = OUT / f"{name}.wav"
        report = render(project, full)
        assert report["guest_memory_reservation_bytes"] == 64 << 20
        assert report["wav_sha256"] == hashlib.sha256(full.read_bytes()).hexdigest()
        assert any(pcm(full))
        reports[name] = report
        print(name, report["wav_sha256"], report["fuel"], flush=True)
    assert not any(pcm(OUT / "chick.wav")[:4800*3])

    fixture = OUT / "partition.json"
    reference = OUT / "partition.wav"
    other = work / "compare.wav"
    small = work / "small"
    shutil.copytree(BUNDLE, small)
    manifest = json.loads((small / "plugin.json").read_text())
    for size in (1, 64, 512, 2048, 4096):
        manifest["resources"]["max_block_frames"] = size
        (small / "plugin.json").write_text(json.dumps(manifest))
        report = render(fixture, other, bundle=small)
        assert report["process_calls"] == (10241 + size - 1) // size
        assert other.read_bytes() == reference.read_bytes()
        reports[f"partition-{size}"] = report

    project = OUT / "hihat.json"
    full = OUT / "hihat.wav"
    for extra in ((), ("--node", "hat", "--port", "audio")):
        render(project, other, *extra)
        assert other.read_bytes() == full.read_bytes()
    cli("stems", "render", project, "--plugin-fuel-per-call", str(FUEL),
        "--output-dir", work / "stems")
    assert (work / "stems/hat.wav").read_bytes() == full.read_bytes()
    # Begin inside the closing ramp, end after hand damping.
    render(project, other, "--range", "97123f:153333f")
    assert pcm(other) == pcm(full)[97123*3:153333*3]
    render(fixture, other, "--range", "3501f:10000f")
    assert pcm(other) == pcm(reference)[3501*3:10000*3]

    graph = json.loads(fixture.read_text())
    graph["nodes"].extend([dict(type="event_producer", id="empty", events=[]),
                           dict(graph["nodes"][1], id="quiet")])
    graph["connections"].append(dict(graph["connections"][0], event_node="empty",
                                     instrument_node="quiet"))
    graph["outputs"][0]["nodes"].append("quiet")
    pair = work / "pair.json"
    pair.write_text(json.dumps(graph))
    report = render(pair, other)
    assert report["instance_count"] == 2 and report["guest_memory_reservation_bytes"] == 128 << 20
    assert other.read_bytes() == reference.read_bytes()
    render(pair, other, "--node", "quiet", "--port", "audio")
    assert not any(pcm(other))

    # Isolate strike intensity from previous vibrations.
    graph = json.loads(project.read_text())
    graph["settings"]["output_frames"] = 12000
    for intensity in (0.25, 0.5, 0.75, 1.0):
        graph["nodes"][0]["events"] = [dict(absolute_frame=0, sequence=0,
                                            event_type="strike", intensity=intensity)]
        trial = work / "trial.json"
        trial.write_text(json.dumps(graph))
        render(trial, OUT / f"closed-{int(intensity*100)}.wav")
    other.write_bytes(b"protected")
    render(fixture, other, fuel=10_000_000, error="fuel exhausted during create")
    assert other.read_bytes() == b"protected"
    (OUT / "reports.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    build(hihat=True)
    with tempfile.TemporaryDirectory() as directory:
        smoke(Path(directory))
    print("CY7c.4b smoke passed")
