"""Day 2: LMS and NLMS system identification of a simulated feedback path.

An adaptive filter w listens to the loudspeaker signal x and the mic signal d,
and learns the room impulse response h that links them. Halfway through, the
mic moves, so the filter must re-learn (tracking). This is the core of every
adaptive feedback canceller.

Metric: normalised misalignment, 20*log10(||h - w|| / ||h||) in dB.
0 dB = knows nothing, -20 dB = error is 10% of the path, lower is better.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyroomacoustics as pra

FS = 16000
L = 512            # filter length = first 32 ms of the RIR (keeps it fast)
DURATION = 6.0     # seconds
SNR_DB = 30        # mic noise level
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


def make_rir(mic_pos):
    """Feedback path (loudspeaker -> room -> mic), truncated to L taps."""
    dims, rt60 = [5, 4, 3], 0.4
    e_abs, max_order = pra.inverse_sabine(rt60, dims)
    room = pra.ShoeBox(dims, fs=FS, materials=pra.Material(e_abs), max_order=max_order)
    room.add_source([2.0, 2.0, 1.5])
    room.add_microphone(mic_pos)
    room.compute_rir()
    return np.asarray(room.rir[0][0])[:L]


def lms(x, d, h_true, mu):
    """Plain LMS: w <- w + mu * e * x_vec. Step size depends on input power."""
    w = np.zeros(L)
    mis = np.empty(len(x))
    for n in range(len(x)):
        x_vec = x[n - L + 1:n + 1][::-1] if n >= L - 1 else np.r_[x[n::-1], np.zeros(L - n - 1)]
        e = d[n] - w @ x_vec                       # a priori error
        w += mu * e * x_vec                        # LMS update
        h = h_true[n]
        mis[n] = 20 * np.log10(np.linalg.norm(h - w) / np.linalg.norm(h))
    return mis


def nlms(x, d, h_true, mu, eps=1e-6):
    """NLMS: same as LMS but the step is divided by the input energy x_vec . x_vec.
    Stable for 0 < mu < 2, fastest at mu = 1, independent of signal level."""
    w = np.zeros(L)
    mis = np.empty(len(x))
    for n in range(len(x)):
        x_vec = x[n - L + 1:n + 1][::-1] if n >= L - 1 else np.r_[x[n::-1], np.zeros(L - n - 1)]
        e = d[n] - w @ x_vec
        w += mu *e*x_vec/(x_vec @ x_vec +eps)   # NLMS update
        h = h_true[n]
        mis[n] = 20 * np.log10(np.linalg.norm(h - w) / np.linalg.norm(h))
    return mis


# Two feedback paths: mic moves 0.5 m at the halfway point.
h1 = make_rir([3.5, 2.0, 1.5])
h2 = make_rir([3.5, 2.5, 1.5])
N = int(DURATION * FS)
half = N // 2

# Loudspeaker signal: white noise (easy case for LMS; speech is harder, try it later).
x = rng.standard_normal(N)

# Mic signal = loudspeaker through the room + noise.
d = np.empty(N)
d[:half] = np.convolve(x, h1)[:half]
d[half:] = np.convolve(x, h2)[half:N]
noise_power = np.var(d) / 10 ** (SNR_DB / 10)
d += np.sqrt(noise_power) * rng.standard_normal(N)
h_true = [h1] * half + [h2] * (N - half)

runs = {
    "LMS, mu = 0.001": lms(x, d, h_true, 0.001),
    "NLMS, mu = 0.1": nlms(x, d, h_true, 0.1),
    "NLMS, mu = 0.5": nlms(x, d, h_true, 0.5),
    "NLMS, mu = 1.0": nlms(x, d, h_true, 1.0),
    "NLMS, mu = 2.1": nlms(x, d, h_true, 2.1),
}

t = np.arange(N) / FS
plt.figure(figsize=(9, 4))
for label, mis in runs.items():
    plt.plot(t, mis, lw=1, label=label)
plt.axvline(half / FS, color="grey", ls="--", lw=1)
plt.text(half / FS + 0.05, 2, "mic moves", color="grey")
plt.xlabel("Time (s)")
plt.ylabel("Misalignment (dB)")
plt.title(f"Learning a {L}-tap feedback path, SNR = {SNR_DB} dB")
plt.ylim(-50, 5)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "nlms_misalignment.png", dpi=150)

print("Misalignment just before the mic moves / at the end (dB):")
for label, mis in runs.items():
    print(f"  {label:16s}  {mis[half - 1]:6.1f}  /  {mis[-1]:6.1f}")
print(f"Saved {OUT / 'nlms_misalignment.png'}")
