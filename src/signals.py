"""One feature vector per original recording. Never split windows across folds."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis

ROOT = Path(__file__).resolve().parents[1]
FS = 64000
N = FS * 3
LABELS = ["Healthy", "Inner race", "Outer race"]


def read_mat(path):
    obj = loadmat(path, simplify_cells=True)
    rec = next(v for v in obj.values() if isinstance(v, dict) and "Y" in v)
    channels = {s["Name"]: s["Data"] for s in rec["Y"]}
    return (
        channels["phase_current_1"][:N],
        channels["vibration_1"][:N],
        float(np.median(channels["speed"])),
    )


def spectrum(y):
    w = np.hanning(len(y))
    return np.fft.rfftfreq(len(y), 1 / FS), 2 * np.abs(
        np.fft.rfft((y - y.mean()) * w)
    ) / w.sum()


def features(current, vibration, rpm):
    if not 600 < rpm < 2100 or len(current) != N or len(vibration) != N:
        raise ValueError("Expected three seconds at 64 kHz and a supported speed")
    out = {}
    shaft = rpm / 60
    for key, y in [("current", current), ("vibration", vibration)]:
        y = np.asarray(y, dtype=float)
        y = y - y.mean()
        rms = np.sqrt(np.mean(y * y))
        if not np.isfinite(rms) or rms < 1e-10:
            raise ValueError("Invalid or flat signal")
        freq, amp = spectrum(y)
        out[key + "_rms"] = rms
        out[key + "_crest"] = np.max(np.abs(y)) / rms
        out[key + "_kurtosis"] = kurtosis(y, fisher=False)
        for low, high in [
            (10, 200),
            (200, 1000),
            (1000, 4000),
            (4000, 10000),
            (10000, 20000),
        ]:
            out[f"{key}_{low}_{high}_Hz"] = (
                np.linalg.norm(amp[int(low * 3) : int(high * 3)]) / rms
            )
        if key == "current":
            # Motor current signature analysis about the dominant electrical line.
            ix = np.argmax(amp[60:301]) + 60
            for order in (1, 2, 3, 4, 5):
                target = freq[ix] + order * shaft
                out[f"current_upper_{order}x"] = (
                    amp[abs(freq - target) < 2].max() / amp[ix]
                )
        else:
            # Demodulate a high-frequency resonance band and search broad order bands.
            filtered = sosfiltfilt(
                butter(4, [2000, 12000], fs=FS, btype="bandpass", output="sos"), y
            )
            env = np.abs(hilbert(filtered))
            f, a = spectrum(env)
            for label, order in [("outer", 3.05), ("inner", 4.95)]:
                for h in (1, 2, 3):
                    centre = shaft * order * h
                    band = a[np.abs(f - centre) < 0.055 * centre]
                    out[f"envelope_{label}_{h}x"] = band.max() / (env.mean() + 1e-12)
    if not np.isfinite(list(out.values())).all():
        raise ValueError("Non-finite features")
    return out
