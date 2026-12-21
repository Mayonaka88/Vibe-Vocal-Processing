---
name: vibe-vocal-processing
description: >-
  Vibe Vocal Processing — studio-grade, human-preserving DSP workflow for turning
  raw vocal recordings into polished studio vocals without AI regeneration. Use
  when the user asks to clean up, denoise, de-click, repair take splices,
  attenuate or remove breaths (light, medium, hard, or full), de-mud, compress,
  saturate, or master a lead vocal, backing vocal, rap take, acoustic vocal, or
  spoken voiceover to studio quality.
---

# Vibe Vocal Processing

A non-generative, pure-DSP vocal engineering workflow ("vibe coding for vocals")
that turns raw recordings into polished, human-sounding studio vocals while
preserving exact performance, timing, pitch, sample rate, bit depth, and DAW
grid alignment.

**Core Principles**
- **Never regenerate or synthesize the voice** — preserve 100% of the human performance.
- **Never overwrite the original file** — write output to a new file (e.g., `<name> - studio polished.wav`) and keep temporary plots/previews in a scratch directory.
- **Always listen and verify** — audition short MP3 clips before and after processing (and the breath montage) whenever your environment supports audio inspection.

## Prerequisites

Requires `ffmpeg`, `ffprobe`, and Python with `numpy`, `torch`, and `torchaudio`.
Check availability before starting:

```bash
ffmpeg -version && python -c "import numpy, torch, torchaudio; print('OK')"
```

## Structured Workflow

### Stage 0 — Inspect & Audition

Run [vocal_inspect.py](./scripts/vocal_inspect.py) on the raw vocal first. Pass `--bpm`
and `--key` whenever the user supplies them (BPM enables DAW beat-grid splice scanning):

```bash
python scripts/vocal_inspect.py "<input.wav>" --bpm 120 --key "Ab major" --out-dir "<scratch_dir>" --previews
```

Review the report and audition the exported preview clips to note:
1. Format (`sample_rate`, `channels`, `codec_name`, exact sample count) and `dual_mono` vs `true_stereo`.
2. Open-area noise floor (`dBFS`) and whether room hum/AC/rumble is present.
3. Any candidate splice/click discontinuities (especially on DAW beat/bar boundaries).
4. Voice profile (`F0` floor -> adaptive HPF, sibilance centroid -> adaptive de-esser) and dynamic spread across quiet vs. belted sections.

### Stage 1 — Noise Removal & Click/Splice Repair

In [vocal_polish.py](./scripts/vocal_polish.py), Stage 1 performs both cleanup steps in the cleanest DSP order:
1. **Click & Take-Splice Repair (`--repair-clicks`)** runs on the raw waveform **first** (before STFT denoising so a sharp sample step never smears/rings across an FFT frame). Sustained voiced cuts use a **pitch-synchronous phase-aligned micro-crossfade** (zero timing shift); unvoiced impulse clicks use a smooth cubic Hermite bridge.
   - `--repair-clicks auto` (default): detects severe step discontinuities and (when `--bpm` is set) beat-grid take cuts automatically.
   - `--repair-clicks 88.0,112.5`: targets specific user-reported timestamps (snaps to the exact sample jump within ±150 ms).
   - `--repair-clicks off`: skips click repair.
2. **Open-Area Noise Removal (`--denoise`)** removes DC offset, applies a voice-adaptive 4th-order Butterworth HPF, extracts a stationary noise profile strictly from verified open room-noise pauses, and runs Ephraim-Malah MMSE-LSA suppression (`on`, `light`, or `off`).
   - If auto-detected open pauses include bleed or rustles, pass `--noise-regions "14.2-15.3,16.3-17.9"`.
   - Pass `--trim-edges` to cleanly fade dead recording-start/stop air clicks outside the vocal span.

### Stage 2 — Configurable Breath Reduction

Stage 2 detects inhale breaths using pitch periodicity, spectral flatness, and sibilance/consonant protection (preserving `s`, `f`, `t`, `k`, `p`, `h`, `sh` attacks) and applies smooth raised-cosine gain dips.

Choose `--breath-mode` based on the user's request or vocal style:

| Mode | Reduction | Best For |
| --- | --- | --- |
| `light` | `-6 to -9 dB` (~50–65%) | Acoustic, folk, jazz, intimate ballads, expressive spoken word |
| `medium` | `-12 to -15 dB` (~75–82%) | Indie, soul, R&B, balanced natural leads |
| `hard` *(default)* | `-18.5 to -21 dB` (~88–91%) | Studio main vocals — still subtly audible and human, never distracting |
| `full` | `-48 to -55 dB` (~99.7%) | Hyper-clean pop/EDM leads, stacked harmonies, doubles, ad-libs, tight rap |
| `off` | `0 dB` | Bypass breath reduction |

- **Exact override**: Use `--breath-db <dB>` (e.g., `--breath-db -15`) for custom attenuation.
- **Verification**: Pass `--breath-montage` with `--work-dir <scratch_dir>` to export `breath_montage.mp3` and `detected_breaths.json`. Listen to the montage to confirm 0% false positives on consonants/words. If edits are needed, edit `detected_breaths.json` and re-run with `--breath-json <file>`.
- **Cleanup-only pass**: Pass `--skip-polish` to output a clean, click-repaired, denoised, de-breathed stem before deciding on style/polish settings.

### Stage 3 — Adaptive Studio Polish (All Vocal Styles)

Stage 3 automatically adapts to the singer's vocal register (F0 floor) and sibilance frequency, normalizes working gain into the dynamics chain so thresholds behave consistently across quiet or hot recordings, and applies:
1. **De-Mud & De-Box EQ**: Static + dynamic low-mid mud control (`~210–260 Hz`) and boxy resonance trim (`~450–500 Hz`).
2. **Active-Gated Vocal Rider**: Smooth hand-fader leveling across quiet verses/intros and loud belts without lifting silence or breaths.
3. **Dual-Stage Studio Compression**: Fast FET peak catcher into a smooth dual-release LA-2A-style optical leveler (stereo-linked on true-stereo tracks).
4. **4x-Oversampled Analog Saturation**: Zero-aliasing warm triode tube blend plus high-passed (`>1.1 kHz`) parallel front-presence harmonic sheen (`--sat-scale` scales intensity; `0.0` disables).
5. **Finishing Presence/Air EQ + Split-Band De-Esser**: Tailored to the singer's measured sibilance centroid.
6. **Open-Silence Polish & Lookahead True-Peak Limiter**: `-1.0 dBFS` default ceiling (`--ceiling-db`).

Select `--style` to fit the vocal genre (see [DSP & Style Reference](./references/dsp-and-styles.md) for full tuning details):
- `balanced` *(default)* — Raw, human, modern studio main vocal
- `pop-rnb` — Glossy, bright, tightly leveled upfront lead
- `rap-hiphop` — Fast transient punch, crisp articulation, tight low-mids
- `ballad-acoustic` — Warm, intimate, preserves wider organic dynamics
- `rock-belt` — Stronger dynamic de-mud, firmer peak control, warmer tube drive
- `falsetto-airy` — Protects light head-voice warmth, higher HPF, silky air
- `spoken-podcast` — Clean broadcast voiceover/narration clarity

## Standard Command Examples

**Full studio polish (default `hard` breath reduction ~90%):**
```bash
python scripts/vocal_polish.py "<input.wav>" -o "<output.wav>" \
  --work-dir "<scratch_dir>" --bpm 120 --style balanced \
  --denoise on --repair-clicks auto --breath-mode hard \
  --breath-montage --trim-edges
```

**Re-run with different breath reduction (`light`, `medium`, `full`, or `off`):**
```bash
python scripts/vocal_polish.py "<input.wav>" -o "<output_full_debreath.wav>" \
  --work-dir "<scratch_dir>" --style pop-rnb --breath-mode full
```

**Repair a specific user-reported click/splice (e.g., at 1:27 / 88.0s):**
```bash
python scripts/vocal_polish.py "<input.wav>" -o "<output.wav>" \
  --work-dir "<scratch_dir>" --repair-clicks 88.0 --breath-mode hard
```

## Verification Checklist (Required Before Finishing)

1. **Format & Grid Lock**: Run `ffprobe` on input vs. output to confirm identical `sample_rate`, `channels`, and `duration_ts` (exact sample count).
2. **Loudness & Headroom**: Run `ffmpeg -i "<output.wav>" -af ebur128=peak=true -f null -` and confirm:
   - True peak is `<= -0.8 dBFS` (zero clipping).
   - Loudness range (`LRA`) fits the style (typically `5–8 LU` for pop/rap/balanced, `8–11 LU` for ballads).
3. **Ear Check**: Export and listen to short MP3 clips covering quiet sections, loudest belts, repaired splice timestamps, and `breath_montage.mp3`. Verify:
   - No underwater/metallic denoise artifacts.
   - Zero chopped consonants or missed loud gasps.
   - Repaired clicks/splices sound completely natural.
   - Vocal still sounds unmistakably human.

For preset tables, custom override recipes, and troubleshooting specific vocal artifacts, read [references/dsp-and-styles.md](./references/dsp-and-styles.md).
