# Vibe Vocal Processing — DSP & Vocal Style Reference

Detailed tuning guide for adapting [vocal_polish.py](../scripts/vocal_polish.py) across
all vocal styles, voice registers, and recording conditions.

## 1. Style Preset Comparison

| Style (`--style`) | HPF Offset | De-Mud (Static + Dyn) | Rider (Boost / Cut) | FET Ratio / Att | Opto Ratio | Saturation (Tube / Presence) | Presence / Air EQ | Target Active RMS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `balanced` | `+0 Hz` | `-3.5 dB` + up to `-2.8 dB` | `+4.8 / -3.5 dB` | `4.0:1` / `4.0 ms` | `2.8:1` | `1.65 / 0.30` + `0.22` | `+2.2 @ 3.2k` / `+2.4 @ 9.5k` | `-15.3 dBFS` |
| `pop-rnb` | `+10 Hz` | `-3.8 dB` + up to `-3.0 dB` | `+5.5 / -4.0 dB` | `4.5:1` / `3.5 ms` | `3.2:1` | `1.75 / 0.32` + `0.26` | `+2.6 @ 3.3k` / `+3.0 @ 10k` | `-14.5 dBFS` |
| `rap-hiphop` | `+15 Hz` | `-3.6 dB` + up to `-2.8 dB` | `+4.5 / -4.0 dB` | `5.0:1` / `2.2 ms` | `3.0:1` | `1.85 / 0.34` + `0.25` | `+2.5 @ 2.9k` / `+2.2 @ 9k` | `-14.2 dBFS` |
| `ballad-acoustic` | `-5 Hz` | `-2.6 dB` + up to `-2.2 dB` | `+3.8 / -2.8 dB` | `3.0:1` / `6.0 ms` | `2.3:1` | `1.50 / 0.28` + `0.14` | `+1.5 @ 3.1k` / `+1.6 @ 10k` | `-16.5 dBFS` |
| `rock-belt` | `+5 Hz` | `-3.8 dB` + up to `-3.4 dB` | `+5.0 / -4.2 dB` | `5.0:1` / `3.0 ms` | `3.2:1` | `2.10 / 0.38` + `0.22` | `+2.0 @ 2.8k` / `+1.8 @ 9.5k` | `-14.5 dBFS` |
| `falsetto-airy` | `+20 Hz` | `-2.2 dB` + up to `-2.0 dB` | `+4.5 / -3.0 dB` | `3.2:1` / `5.5 ms` | `2.5:1` | `1.45 / 0.25` + `0.16` | `+1.8 @ 3.4k` / `+2.0 @ 10.5k` | `-15.8 dBFS` |
| `spoken-podcast` | `+0 Hz` | `-3.2 dB` + up to `-2.5 dB` | `+4.5 / -3.5 dB` | `3.5:1` / `4.0 ms` | `2.6:1` | `1.35 / 0.22` + `0.14` | `+2.0 @ 3.0k` / `+1.5 @ 9k` | `-16.0 dBFS` |

## 2. Voice-Adaptive Calibration Rules

The engine automatically estimates two singer-specific anchors before Stage 1B and Stage 3:
- **Adaptive HPF**: Estimates the 5th percentile of voiced fundamental frequency (`F0_p05`) and sets `hpf = 0.56 * F0_p05` (clamped `65–110 Hz`, then shifted by the style preset offset).
  - Deep bass/baritone (`F0_p05 ~ 90 Hz`) -> `~65–75 Hz` HPF (preserves chest weight).
  - Tenor/alto (`F0_p05 ~ 125–160 Hz`) -> `~85–110 Hz` HPF.
  - Soprano/falsetto (`F0_p05 ~ 200+ Hz`) -> `~120–140 Hz` HPF.
  - Override manually with `--hpf-hz <Hz>` if the singer has extreme proximity plosives or very deep sub-harmonics.
- **Adaptive De-Esser**: Measures the spectral centroid of detected sibilant frames (`4.5–12 kHz`) and tunes the split-band de-esser to that exact frequency (clamped `5.5–9.2 kHz`).
  - Override manually with `--deess-hz <Hz>` if sharp whistles sit outside that center.

## 3. Breath Mode Recipes

- **`--breath-mode light`**: Use when the artist wants an unpolished, intimate acoustic/jazz feel where breaths convey emotion, just slightly tamed (`-6 to -9 dB`).
- **`--breath-mode medium`**: Good starting point for R&B/indie/soul when the artist says "turn breaths down a bit" (`-12 to -15 dB`).
- **`--breath-mode hard`** *(default)*: Matches classic polished pop/R&B/studio lead vocals (`-18.5 to -21 dB`, ~88–91% amplitude reduction). Breaths stay softly audible so phrases still breathe naturally, without stealing attention.
- **`--breath-mode full`**: Complete/near-complete removal (`-48 to -55 dB` with smooth 15 ms cosine fades). Use for stacked backing harmonies, chorus doubles, ad-lib stems, EDM vocals, or when the user asks to remove breaths completely.
- **Manual breath editing**: After running with `--work-dir "<dir>" --breath-montage`:
  1. Listen to `<dir>/breath_montage.mp3` to confirm every detected segment is a true breath.
  2. Delete any false positive entry (or add a missed `{"start": 78.53, "end": 78.81, "peak_rms_db": -31.8}` entry) in `<dir>/detected_breaths.json`.
  3. Re-run `vocal_polish.py` with `--breath-json "<dir>/detected_breaths.json"`.

## 4. Troubleshooting Common Vocal Artifacts

| Issue Heard During Verification | Cause | Fix |
| --- | --- | --- |
| Subtle metallic/watery shimmer on quiet tails | Over-aggressive denoising or noisy open-region capture | Switch to `--denoise light` or supply clean `--noise-regions "start-end,..."` verified to contain only room noise |
| Audible click or hiccup at a take cut | Non-grid take splice missed by auto threshold | Inspect with `vocal_inspect.py`, locate timestamp, and pass `--repair-clicks <t1,t2>` |
| Missed loud breath gasp during heavy chorus | Loud throat gasp had high periodicity (>0.74) | Add its exact `{start, end, peak_rms_db}` window to `detected_breaths.json` and re-run with `--breath-json` |
| Initial `k`/`t`/`p`/`f`/`s` sounds slightly soft | Detected breath window extended slightly into consonant | Shorten that breath's `end` by `0.02–0.04s` in `detected_breaths.json` and re-run with `--breath-json` |
| Vocal feels slightly bright or edgy on loud belts | Bright condenser mic + high presence/air preset | Lower saturation sheen (`--sat-scale 0.6`) or switch to `ballad-acoustic` / `balanced` |
| Vocal feels slightly thin on low notes | HPF too high or heavy de-mud for a thin mic | Lower `--hpf-hz 75` or switch to `ballad-acoustic` / `falsetto-airy` |
| Heavy breathing/pumping in silence gaps | Very noisy take lifted by compression | Ensure `--denoise on` ran with accurate `--noise-regions` and `--breath-mode hard` or `full` |
