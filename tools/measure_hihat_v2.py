"""NumPy analysis of the CY7c.4b smoke WAVs, with optional raw meter output."""
import hashlib
import json

import numpy as np

from build_functone_v2 import HIHAT_OUT as OUT
from smoke_functone_v2 import pcm


def read(name):
    data = np.frombuffer(pcm(OUT / f"{name}.wav"), dtype=np.uint8)
    words = data.reshape(-1, 3).astype(np.int32) @ [1, 256, 65536]
    return ((words ^ 0x800000) - 0x800000) / 2**23


def db(value):
    return round(float(20 * np.log10(value)), 3) if value else None


def rms(x):
    return db(np.sqrt(np.mean(x*x)))


def metrics(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, 2048)[::512]
    bins = np.abs(np.fft.rfft(frames * np.hanning(2048))).sum(axis=0)
    hz = np.average(np.fft.rfftfreq(2048, 1/48000), weights=bins)
    return dict(peak_dbfs=db(np.abs(x).max()), rms_dbfs=rms(x), centroid_hz=round(float(hz), 1))


def measure():
    summary = {}
    for name in ("hihat", "chick", "partition"):
        x = read(name)
        summary[name] = metrics(x)
        raw = OUT / f"{name}.q28"
        if raw.exists():
            samples = np.fromfile(raw, dtype="<i4")
            # Functone rounds ties to even, then saturates to signed PCM24.
            words = np.rint(samples / 32)
            encoded = np.clip(words, -(2**23), 2**23 - 1)
            assert np.array_equal(encoded, x * 2**23)
            summary[name]["saturated_frames"] = int(np.count_nonzero(words != encoded))
            summary[name]["q28_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    x = read("hihat")
    summary["rms_50ms_dbfs"] = {
        label: [rms(x[start+offset:start+offset+2400]) for offset in (0, 4800, 14400)]
        for label, start in (("closed", 0), ("half", 24000), ("open", 48000))}
    summary["choke_rms_50ms_dbfs"] = {
        f"{ms}ms": rms(x[144000+48*ms:146400+48*ms]) for ms in (-50, 0, 100, 200)}
    chick = read("chick")
    summary["chick_transient"] = dict(first_nonzero=int(np.flatnonzero(chick)[0]),
                                      peak_frame=int(np.argmax(np.abs(chick))),
                                      rms_10ms_dbfs={str(i): rms(chick[i:i+480])
                                                     for i in range(4800, 9600, 480)})
    summary["closed_velocity"] = {
        str(v/100): metrics(read(f"closed-{v}")) for v in (25, 50, 75, 100)}
    return summary


if __name__ == "__main__":
    result = json.dumps(measure(), indent=2, allow_nan=False)
    (OUT / "measurements.json").write_text(result + "\n")
    print(result)
