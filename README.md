# Vibe Vocal Processing — AI Agent Skill

**Vibe Vocal Processing** is a studio-grade, **non-generative** DSP vocal engineering skill for AI coding and audio agents (Google Antigravity, Claude Code, OpenAI Codex, and other `SKILL.md`-compatible agents).

Drop in a raw vocal take, describe the vibe you want, and get a polished, human-sounding studio vocal while preserving **100% of the original performance, pitch, phrasing, timing, sample rate, bit depth, and DAW grid alignment**—zero AI voice regeneration.

## What It Does

1. **Stage 0 — Inspect & Audition (`scripts/vocal_inspect.py`)**
   - Profiles audio format, dual-mono vs. true-stereo layout, open-area room noise floor, dynamic spread, singer pitch floor (`F0`), and sibilance centroid.
   - Scans for take-cut splice clicks (globally and on optional DAW BPM beat grids) and exports short listening previews.
2. **Stage 1 — Click/Splice Repair & Open-Area Noise Removal**
   - Repairs sample-level take cuts and clicks *before* STFT processing using **pitch-synchronous phase-aligned micro-crossfades** (zero timing drift) or cubic Hermite de-clicking.
   - Removes DC offset, applies a voice-adaptive 4th-order Butterworth HPF, extracts a stationary noise profile from open pauses, and runs **Ephraim-Malah MMSE-LSA** spectral noise suppression.
3. **Stage 2 — Configurable Breath Reduction (`--breath-mode`)**
   - Detects inhale breaths while protecting voiced singing and unvoiced consonants (`s`, `f`, `t`, `k`, `p`, `h`, `sh`), with smooth raised-cosine ramps and optional `--breath-montage` ear verification:
     - `light` (`-6 to -9 dB`, ~50–65% reduction) — organic acoustic, folk, jazz, intimate ballads
     - `medium` (`-12 to -15 dB`, ~75–82% reduction) — balanced indie, soul, R&B
     - `hard` *(default)* (`-18.5 to -21 dB`, ~88–91% reduction) — polished lead vocal, still subtly human
     - `full` (`-48 to -55 dB`, ~99.7% removal) — hyper-clean pop/EDM leads, stacked harmonies, doubles, ad-libs
     - `off` — bypasses breath attenuation
4. **Stage 3 — Adaptive Multi-Style Studio Polish (`--style`)**
   - Automatically calibrates HPF and split-band de-esser center to the singer's voice, then applies static + dynamic de-mudding & de-boxing EQ, an active-gated vocal rider, dual-stage FET + Optical compression, **4x-oversampled zero-aliasing analog saturation** (warm tube + parallel front-presence harmonic sheen), presence/air EQ, split-band de-essing, and a `-1.0 dBFS` lookahead true-peak safety limiter.
   - Works across all vocal styles: `balanced`, `pop-rnb`, `rap-hiphop`, `ballad-acoustic`, `rock-belt`, `falsetto-airy`, and `spoken-podcast`.

## Installation

### Via `skills` CLI (recommended)
```bash
npx skills add Mayonaka88/vibe-vocal-processing
```

### Manual Install

**Google Antigravity** (global):
```bash
git clone https://github.com/Mayonaka88/vibe-vocal-processing.git ~/.gemini/config/skills/vibe-vocal-processing
```

**Claude Code** (global):
```bash
git clone https://github.com/Mayonaka88/vibe-vocal-processing.git ~/.claude/skills/vibe-vocal-processing
```

**Project-local (any agent supporting `.agents/skills/`)**:
```bash
git clone https://github.com/Mayonaka88/vibe-vocal-processing.git .agents/skills/vibe-vocal-processing
```

## Prerequisites

- `ffmpeg` and `ffprobe` on `PATH`
- Python 3.9+ with dependencies installed:
  ```bash
  pip install -r requirements.txt
  ```

## Direct CLI Usage

```bash
# 1. Inspect a vocal take (with optional BPM for beat-grid splice detection)
python scripts/vocal_inspect.py "my_vocal.wav" --bpm 120 --key "Ab major" --out-dir ./scratch --previews

# 2. Full studio polish with default ~90% ("hard") breath reduction
python scripts/vocal_polish.py "my_vocal.wav" -o "my_vocal - studio polished.wav" \
  --work-dir ./scratch --bpm 120 --style balanced \
  --denoise on --repair-clicks auto --breath-mode hard --breath-montage --trim-edges

# 3. Complete breath removal for pop/EDM or vocal doubles
python scripts/vocal_polish.py "my_vocal.wav" -o "my_vocal - clean.wav" \
  --style pop-rnb --breath-mode full

# 4. Light breath taming for acoustic/ballad vocals
python scripts/vocal_polish.py "my_vocal.wav" -o "my_vocal - warm.wav" \
  --style ballad-acoustic --breath-mode light

# 5. Repair a specific take-cut click at 1:28 (88.0s)
python scripts/vocal_polish.py "my_vocal.wav" -o "my_vocal - fixed.wav" \
  --repair-clicks 88.0 --breath-mode hard
```

## Repository Structure

```text
vibe-vocal-processing/
├── SKILL.md                      # Agent workflow instructions & verification checklist
├── README.md                     # Overview & installation guide
├── requirements.txt              # Python dependencies
├── LICENSE                       # MIT License
├── scripts/
│   ├── vocal_inspect.py          # Step 0 audio inspection & splice/click scanner
│   └── vocal_polish.py           # Full modular studio DSP engine
└── references/
    └── dsp-and-styles.md         # Style preset tables, voice calibration & troubleshooting
```

## License

MIT License — see [LICENSE](./LICENSE).
