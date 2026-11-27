# audio-dsp-lab

From-scratch implementations of adaptive filters and acoustic feedback (howling) control, built toward benchmarking the Market Paradigm howling controller against standard methods.

## Roadmap

- [x] Toolchain check, simulated feedback path (room impulse response)
- [x] LMS / NLMS system identification
- [ ] Howling loop simulator (mic, amplifier, loudspeaker, room)
- [ ] Baseline: frequency shifting / adaptive notch filter
- [ ] Market Paradigm controller vs baselines (added stable gain, PESQ, STOI)

## Setup

```bash
python -m venv .venv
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

## Author

Emmanuel Yesufu, Obafemi Awolowo University
