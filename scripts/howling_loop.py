"""Day 3: closed-loop howling simulator (mic -> amplifier -> loudspeaker -> room -> mic).

Computes the maximum stable gain (MSG) of the loop from the room impulse response,
then runs the loop at gains below, near and above the MSG to show howling start.

Loop, one sample at a time:
    mic[n] = source[n] + (F * loudspeaker)[n]      F = feedback path (RIR)
    loudspeaker[n] = clip(K * mic[n - D])          K = amplifier gain, D = processing delay
The clip models amplifier saturation, so a howl levels off instead of growing to infinity.

Usage:
    python scripts/howling_loop.py                  (synthetic voice-like source)
    python scripts/howling_loop.py my_speech.wav    (your own recording, any sample rate)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyroomacoustics as pra
import soundfile as sf
from scipy.signal import lfilter, resample_poly, spectrogram

FS = 16000
D = 160            # forward path delay: 160 samples = 10 ms (amplifier/DSP latency)
LF = 4000          # feedback path length used in the loop: 250 ms of the RIR
DURATION = 5.0
SOURCE_PEAK = 0.003   # talker level at the mic; x 25 dB gain keeps the amplifier below clipping
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(1)


def make_rir():
    dims, rt60 = [5, 4, 3], 0.4
    e_abs, max_order = pra.inverse_sabine(rt60, dims)
    room = pra.ShoeBox(dims, fs=FS, materials=pra.Material(e_abs), max_order=max_order)
    room.add_source([2.0, 2.0, 1.5])            # loudspeaker
    room.add_microphone([3.5, 2.0, 1.5])        # mic, 1.5 m away
    room.compute_rir()
    # x0.01 (-40 dB) models loudspeaker and mic sensitivities, giving a realistic MSG
    return 0.01 * np.asarray(room.rir[0][0])[:LF]


def compute_msg(f, delay, nfft=2 ** 18):
    """MSG (eq. 16 in van Waterschoot and Moonen 2011) with J = pure delay.

    Loop response L(w) = J(w) F(w). The critical set P is where the loop phase is a
    multiple of 2*pi, i.e. L(w) is real and positive. We find those frequencies as
    zero crossings of Im{L} with Re{L} > 0, then MSG = -20 log10 max |L| over them.
    """
    F = np.fft.rfft(f, nfft)
    w = 2 * np.pi * np.arange(len(F)) / nfft
    L = np.exp(-1j * w * delay) * F
    crossing = np.where((np.sign(L.imag[:-1]) != np.sign(L.imag[1:])) & (L.real[:-1] > 0))[0]
    peak = crossing[np.argmax(np.abs(L[crossing]))]
    msg_db = -20 * np.log10(np.abs(L[peak]))
    return msg_db, peak * FS / nfft, F


def voice_like_source(n):
    """Synthetic vowel-ish signal: 120 Hz glottal pulses through 3 formant resonators,
    switched on and off like syllables. Swap for real speech with a .wav argument."""
    src = np.zeros(n)
    src[:: FS // 120] = 1.0
    for fc, bw in [(700, 110), (1220, 120), (2600, 160)]:
        r = np.exp(-np.pi * bw / FS)
        src = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / FS), r * r], src)
    envelope = (np.sin(2 * np.pi * 2.5 * np.arange(n) / FS) > -0.2).astype(float)
    src = src * envelope / np.max(np.abs(src))
    src += 0.01 * rng.standard_normal(n)          # room noise, 40 dB below the voice peak
    return SOURCE_PEAK * src


def load_source(path, n):
    s, fs_in = sf.read(path, always_2d=True)
    s = s[:, 0]
    if fs_in != FS:
        s = resample_poly(s, FS, fs_in)
    s = np.resize(s, n)                       # loop or cut to the run length
    return SOURCE_PEAK * s / np.max(np.abs(s))


def run_loop(source, f, gain_db):
    K = 10 ** (gain_db / 20)
    n_total = len(source)
    mic = np.zeros(n_total)
    spk = np.zeros(n_total)
    f_rev = f[::-1]
    for n in range(n_total):
        lo = max(0, n - LF + 1)
        fb = spk[lo:n + 1] @ f_rev[LF - (n + 1 - lo):]   # (F * loudspeaker)[n], with spk[n] = 0 so far
        mic[n] = source[n] + fb
        if n >= D:
            spk[n] = np.clip(K * mic[n - D], -1.0, 1.0)  # amplifier with saturation
    return mic, spk


f = make_rir()
msg_db, howl_hz, F = compute_msg(f, D)
print(f"Maximum stable gain (MSG): {msg_db:.1f} dB, critical frequency {howl_hz:.0f} Hz")

n = int(DURATION * FS)
source = load_source(sys.argv[1], n) if len(sys.argv) > 1 else voice_like_source(n)

cases = {"stable (MSG - 3 dB)": msg_db - 3,
         "edge (MSG - 0.5 dB)": msg_db - 0.5,
         "howling (MSG + 1 dB)": msg_db + 1}

fig, axes = plt.subplots(len(cases), 1, figsize=(9, 8), sharex=True)
for ax, (label, g) in zip(axes, cases.items()):
    mic, spk = run_loop(source, f, g)
    tail = spk[-FS:]                                   # last second of loudspeaker output
    spec = np.abs(np.fft.rfft(tail * np.hanning(len(tail))))
    peak_hz = np.argmax(spec) * FS / len(tail)
    saturated = np.mean(np.abs(spk) >= 0.999) * 100
    print(f"  {label:22s} gain {g:5.1f} dB | output RMS {np.sqrt(np.mean(tail ** 2)):.3f} "
          f"| peak {peak_hz:5.0f} Hz | clipped {saturated:4.1f}% of samples")

    name = label.split()[0]
    sf.write(OUT / f"howl_{name}.wav", spk / max(np.max(np.abs(spk)), 1e-9) * 0.9, FS)

    fr, tt, S = spectrogram(spk, FS, nperseg=1024, noverlap=768)
    S_db = 10 * np.log10(S + 1e-15)
    ax.pcolormesh(tt, fr, S_db, shading="auto", vmin=S_db.max() - 70, vmax=S_db.max())
    ax.set_ylim(0, FS / 2)
    ax.set_ylabel("Hz")
    ax.set_title(f"{label}: amplifier gain {g:.1f} dB")
axes[-1].set_xlabel("Time (s)")
fig.suptitle(f"Loudspeaker output, MSG = {msg_db:.1f} dB, critical frequency {howl_hz:.0f} Hz")
fig.tight_layout()
fig.savefig(OUT / "howling_spectrograms.png", dpi=150)

# Loop gain plot: where |J F| peaks and which frequencies are critical
freqs = np.arange(len(F)) * FS / (2 * (len(F) - 1))
plt.figure(figsize=(9, 3.5))
plt.plot(freqs, 20 * np.log10(np.abs(F) + 1e-12), lw=0.4, label="|F| (feedback path)")
plt.axhline(-msg_db, color="r", ls="--", lw=1, label=f"-MSG = {-msg_db:.1f} dB")
plt.axvline(howl_hz, color="grey", ls=":", lw=1, label=f"critical frequency {howl_hz:.0f} Hz")
plt.xlim(0, 8000)
plt.xlabel("Frequency (Hz)"); plt.ylabel("dB")
plt.title("Feedback path magnitude: howling starts where the in-phase peak meets 0 dB loop gain")
plt.legend(loc="lower left"); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(OUT / "feedback_path_response.png", dpi=150)
print(f"Saved spectrograms, response plot and howl_*.wav to {OUT}")
