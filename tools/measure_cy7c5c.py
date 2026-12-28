#!/usr/bin/env python3
"""Measure CY7c.5c's deterministic mono preview with installed FFmpeg/SoX."""
import math
import re
import subprocess
import sys
import wave


def read_pcm24(path):
    with wave.open(path, "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 48_000, 3):
            raise ValueError("expected 48 kHz mono PCM24")
        raw = wav.readframes(wav.getnframes())
    values = []
    for offset in range(0, len(raw), 3):
        n = raw[offset] | (raw[offset + 1] << 8) | (raw[offset + 2] << 16)
        if n & 0x800000:
            n -= 0x1000000
        values.append(n / 8388608.0)
    return values


def rms(values):
    return math.sqrt(sum(x * x for x in values) / max(1, len(values)))


def db(value):
    return 20.0 * math.log10(max(value, 1e-30))


def centroid(path):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
         "-af", "aspectralstats=measure=centroid:win_size=2048:overlap=0.75,ametadata=print:file=-",
         "-f", "null", "-"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    bins = []
    for line in result.stdout.splitlines():
        match = re.search(r"lavfi\.aspectralstats\.1\.centroid=([0-9.eE+-]+)", line)
        if match:
            value = float(match.group(1))
            if value > 100.0:  # Ignore FFmpeg's 1 Hz sentinel for silent windows.
                bins.append(value)
    return sum(bins) / len(bins) if bins else 0.0


def resonance_peaks(path):
    result = subprocess.run(["sox", path, "-n", "stat", "-freq"],
                            check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    spectrum = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) == 2:
            try:
                spectrum.append((float(fields[0]), float(fields[1])))
            except ValueError:
                pass
    peak_by_frequency = {}
    for i in range(1, len(spectrum) - 1):
        if spectrum[i][1] >= spectrum[i - 1][1] and spectrum[i][1] >= spectrum[i + 1][1]:
            frequency, magnitude = spectrum[i]
            peak_by_frequency[frequency] = max(magnitude, peak_by_frequency.get(frequency, 0.0))
    peaks = list(peak_by_frequency.items())
    return sorted(peaks, key=lambda item: item[1], reverse=True)[:8]


def main(path, tail_start):
    samples = read_pcm24(path)
    peak = max(map(abs, samples))
    print(f"frames={len(samples)} peak={peak:.9f} ({db(peak):.2f} dBFS) "
          f"rms={rms(samples):.9f} ({db(rms(samples)):.2f} dBFS)")
    print(f"spectral_centroid_non-silent_window_mean_hz={centroid(path):.2f}")
    print("50ms RMS windows around excitation / stop:")
    for frame in [2048, 4096, 8192, 12000, 24000, 28000, 34000, 40000, 41000, 42000, 44000, 46000]:
        window = samples[frame:frame + 2400]
        print(f"  frame={frame} rms={rms(window):.9f} ({db(rms(window)):.2f} dBFS)")
    tail = samples[tail_start:]
    tail_peak = max(map(abs, tail), default=0.0)
    tail_threshold = max(tail_peak * 0.01, 1.0 / 8388608.0)
    last = max((i for i, x in enumerate(tail) if abs(x) >= tail_threshold), default=-1)
    print(f"post-input tail from frame {tail_start} peak={tail_peak:.9g}; duration above -40 dB tail peak="
          f"{max(0, last + 1) / 48:.2f} ms (threshold={tail_threshold:.3g})")
    print("largest SoX FFT local peaks (Hz, relative magnitude):")
    for frequency, magnitude in resonance_peaks(path):
        print(f"  {frequency:.2f} Hz {magnitude:.6g}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: measure_cy7c5c.py PREVIEW.wav [INPUT_STOP_FRAME]")
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else 41000)
