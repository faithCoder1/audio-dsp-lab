# audio-dsp-lab

From-scratch implementations of adaptive filters and acoustic feedback (howling) control, built toward benchmarking a new howling controller against standard methods.

## Roadmap

- [x] Toolchain check, simulated feedback path (room impulse response)
- [x] LMS / NLMS system identification
- [x] Howling loop simulator (mic, amplifier, loudspeaker, room)
- [ ] Baseline: frequency shifting / adaptive notch filter
- [ ] New controller vs baselines (added stable gain, PESQ, STOI)

## Setup

```bash
python -m venv .venv               # use Python 3.12
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/check_setup.py
```

## Results

![Feedback path RIR](results/rir.png)

### LMS / NLMS learning the feedback path

Run `python scripts/nlms_sysid.py`. The mic moves at 3 s, so the filter must re-learn.

![NLMS misalignment](results/nlms_misalignment.png)

NLMS step size trades speed for accuracy: mu = 1.0 converges in about 0.25 s but settles at -30 dB; mu = 0.1 takes about 2 s but reaches -43 dB. LMS with mu = 0.001 matches NLMS mu = 0.5 here because white noise of unit power gives mu x L x power = 0.512.

### Howling loop: theory vs simulation

Run `python scripts/howling_loop.py` (or add a path to your own speech .wav). It computes the maximum stable gain (MSG) from the feedback path, then runs the closed loop below, near and above it.

![Howling spectrograms](results/howling_spectrograms.png)

MSG = 25.5 dB with a critical frequency of 5880 Hz. Below the MSG the loop stays stable; 1 dB above it, a tone grows at exactly 5880 Hz, matching the theory. Listen to `results/howl_stable.wav`, `howl_edge.wav` and `howl_howling.wav`.

![Feedback path response](results/feedback_path_response.png)

## Author

Oluyemisi Yesufu, Obafemi Awolowo University
