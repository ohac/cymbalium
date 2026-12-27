"""Optional offline analysis of the two CY7c.3 smoke outputs (NumPy)."""
import wave

import numpy as np

from build_functone_v2 import OUT


def rms_db(x):
    power = np.mean(x * x)
    return 10 * np.log10(power) if power else -np.inf


def measure(name):
    with wave.open(str(OUT / f"{name}.wav")) as wav:
        assert (wav.getsampwidth(), wav.getnchannels(), wav.getframerate()) == (3, 1, 48000)
        raw = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.uint8)
    words = raw.reshape(-1, 3).astype(np.int32) @ [1, 256, 65536]
    x = ((words ^ 0x800000) - 0x800000) / 2**23
    frames = np.lib.stride_tricks.sliding_window_view(x, 2048)[::512]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(2048))).sum(axis=0)
    centroid = np.average(np.fft.rfftfreq(2048, 1/48000), weights=spectrum)
    print(name, f"peak {20*np.log10(np.max(np.abs(x))):.2f} dBFS, "
          f"RMS {rms_db(x):.2f} dBFS, centroid {centroid:.1f} Hz")
    for start in [0, 32768, 51200, 57344, 91200]:
        print(start, f"{rms_db(x[start:start+4800]):.2f} dBFS")


if __name__ == "__main__":
    for preset in ("plate", "ride"):
        measure(preset)
