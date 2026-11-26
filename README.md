# audio-dsp-lab

From-scratch implementations of adaptive filters and acoustic feedback (howling) control, built toward benchmarking the Market Paradigm howling controller against standard methods.

## Roadmap

- [x] Toolchain check, simulated feedback path (room impulse response)
- [ ] LMS / NLMS system identification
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

## Author

Emmanuel Yesufu, Obafemi Awolowo University
