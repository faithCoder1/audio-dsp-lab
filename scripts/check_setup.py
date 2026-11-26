"""Day 0 smoke test: confirms the toolchain works and saves a room impulse response."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyroomacoustics as pra
import soundfile as sf
from pystoi import stoi

FS = 16000
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)

# Room: 5 x 4 x 3 m, RT60 about 0.4 s. Loudspeaker and mic 1.5 m apart (a PA feedback path).
rt60, dims = 0.4, [5, 4, 3]
e_abs, max_order = pra.inverse_sabine(rt60, dims)
room = pra.ShoeBox(dims, fs=FS, materials=pra.Material(e_abs), max_order=max_order)
room.add_source([2.0, 2.0, 1.5])
room.add_microphone([3.5, 2.0, 1.5])
room.compute_rir()
h = np.asarray(room.rir[0][0])

sf.write(OUT / "rir_16k.wav", h / np.max(np.abs(h)), FS)
t = np.arange(len(h)) / FS * 1000
plt.figure(figsize=(8, 3))
plt.plot(t, h, lw=0.6)
plt.xlabel("Time (ms)"); plt.ylabel("Amplitude"); plt.title(f"Feedback path RIR, RT60 = {rt60} s")
plt.tight_layout(); plt.savefig(OUT / "rir.png", dpi=150)

# Metric check on a synthetic voiced signal (PESQ needs speech-like input).
n = np.arange(3 * FS)
clean = np.sin(2 * np.pi * 150 * n / FS) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * n / FS))
clean += 0.3 * np.sin(2 * np.pi * 450 * n / FS)
noisy = clean + 0.05 * np.random.default_rng(0).standard_normal(len(clean))
try:
    from pesq import pesq  # optional: needs MSVC build tools on Windows
    p = pesq(FS, clean, noisy, "wb")
except ImportError:
    p = "not installed (optional until Saturday)"
except Exception as e:  # synthetic tones can fail PESQ voice detection; real speech will not
    p = f"skipped ({type(e).__name__})"
print(f"RIR length: {len(h)} taps ({len(h) / FS * 1000:.0f} ms)")
print(f"STOI: {stoi(clean, noisy, FS):.3f}")
print(f"PESQ-WB: {p}")
print(f"Saved {OUT / 'rir.png'} and {OUT / 'rir_16k.wav'}")
