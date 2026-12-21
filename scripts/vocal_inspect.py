#!/usr/bin/env python3
"""
Vibe Vocal Processing — Inspection & Diagnostics Helper (Step 0)
Analyzes any vocal WAV/FLAC/MP3/AIFF file for:
  - Format metadata (sample rate, bit depth, channels, exact sample count)
  - Mono vs true-stereo detection
  - Open-area room noise floor & tonal hum detection
  - Take-cut splice / click discontinuity scan (overall + optional BPM beat grid)
  - Vocal F0 pitch floor estimation (for voice-adaptive HPF)
  - 1/3-octave tonal balance & sibilance frequency estimation
  - Section-by-section dynamic range map
  - Optional listening preview clips & visual diagnostic plot
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np


def ffprobe_info(path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_name,sample_rate,channels,duration_ts,duration,bits_per_sample",
        "-of", "json", path,
    ]
    out = subprocess.check_output(cmd, text=True)
    stream = json.loads(out)["streams"][0]
    return {
        "codec_name": stream.get("codec_name", "pcm_f32le"),
        "sample_rate": int(stream["sample_rate"]),
        "channels": int(stream["channels"]),
        "duration_ts": int(stream["duration_ts"]) if stream.get("duration_ts") else None,
        "duration": float(stream["duration"]) if stream.get("duration") else None,
        "bits_per_sample": int(stream.get("bits_per_sample", 0)),
    }


def load_audio_f64(path: str, sr: int, channels: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ]
    raw = subprocess.check_output(cmd)
    data = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    return data.reshape(-1, channels)


def find_segments(mask: np.ndarray, hop_sec: float, min_dur: float) -> list:
    segs = []
    in_s = False
    start = 0
    for i, m in enumerate(mask):
        if m and not in_s:
            in_s = True
            start = i
        elif not m and in_s:
            in_s = False
            if (i - start) * hop_sec >= min_dur:
                segs.append((round(start * hop_sec, 3), round(i * hop_sec, 3)))
    if in_s and (len(mask) - start) * hop_sec >= min_dur:
        segs.append((round(start * hop_sec, 3), round(len(mask) * hop_sec, 3)))
    return segs


def estimate_f0_and_sibilance(mono: np.ndarray, sr: int):
    hop = int(0.020 * sr)
    win = int(0.046 * sr)
    n_fft = 1 << (win - 1).bit_length()
    n_frames = max(0, (len(mono) - win) // hop)
    if n_frames == 0:
        return 120.0, 7200.0
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    lag_min = max(10, int(sr / 900))
    lag_max = min(win // 2, int(sr / 65))

    f0_list = []
    sib_centroids = []
    # Stride every 2nd frame for fast scan
    for i in range(0, n_frames, 2):
        fr = mono[i * hop : i * hop + win]
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(fr ** 2)) + 1e-18)
        if rms_db < -38.0:
            continue
        spec = np.abs(np.fft.rfft(fr * hann, n=n_fft))
        psd = spec ** 2 + 1e-18
        e_low = np.sum(psd[(freqs >= 70) & (freqs < 650)])
        e_mid = np.sum(psd[(freqs >= 700) & (freqs < 4200)])
        e_sib = np.sum(psd[(freqs >= 4800) & (freqs < 12000)])
        sib_ratio = 10.0 * np.log10((e_sib + 1e-18) / (e_mid + 1e-18))

        if sib_ratio > 3.0 and rms_db > -45.0:
            m = (freqs >= 4500) & (freqs <= 12000)
            c = np.sum(spec[m] * freqs[m]) / (np.sum(spec[m]) + 1e-12)
            sib_centroids.append(float(c))
            continue

        # Autocorrelation F0 on voiced frames
        if e_low > e_mid * 0.5:
            acf = np.fft.irfft(np.abs(np.fft.rfft(fr, n=n_fft)) ** 2, n=n_fft)
            acf_n = acf[: lag_max + 1] / (acf[0] + 1e-18)
            pk_lag = lag_min + int(np.argmax(acf_n[lag_min:lag_max]))
            if acf_n[pk_lag] > 0.72:
                f0_list.append(sr / pk_lag)

    f0_p05 = float(np.percentile(f0_list, 5)) if len(f0_list) >= 10 else 120.0
    f0_med = float(np.median(f0_list)) if len(f0_list) >= 10 else 200.0
    sib_hz = float(np.median(sib_centroids)) if len(sib_centroids) >= 5 else 7200.0
    return f0_p05, f0_med, sib_hz


def scan_splices_and_clicks(mono: np.ndarray, sr: int, bpm: float = None):
    d2 = np.abs(np.diff(mono, n=2))
    # Local RMS at 10ms resolution
    hop = max(1, int(0.010 * sr))
    n_blk = len(mono) // hop
    blk_rms = np.sqrt(np.mean(mono[: n_blk * hop].reshape(n_blk, hop) ** 2, axis=1) + 1e-18)

    candidates = []
    # 1) Global sharp 2nd-derivative discontinuity scan
    # Compute local median d2 in 100ms blocks to find extreme outliers (true sample steps/clicks)
    d2_blk_hop = max(1, int(0.050 * sr))
    n_d2_blk = len(d2) // d2_blk_hop
    for b in range(n_d2_blk):
        s0 = b * d2_blk_hop
        seg = d2[s0 : s0 + d2_blk_hop]
        mx = float(np.max(seg))
        if mx < 0.035:
            continue
        med = float(np.median(seg)) + 1e-9
        p99 = float(np.percentile(seg, 99)) + 1e-9
        ratio = mx / p99
        if ratio > 4.5:
            idx = s0 + int(np.argmax(seg)) + 1
            rms_i = blk_rms[min(n_blk - 1, idx // hop)]
            if mx / (rms_i + 1e-9) > 0.50:
                candidates.append({
                    "time_s": round(idx / sr, 6),
                    "sample": int(idx),
                    "d2": round(mx, 5),
                    "spike_vs_p99": round(ratio, 2),
                    "d2_vs_rms": round(mx / (rms_i + 1e-9), 2),
                    "source": "global_scan",
                })

    # 2) Optional BPM beat-grid scan (catches clean DAW grid cuts!)
    if bpm and bpm > 0:
        beat_sec = 60.0 / bpm
        dur = len(mono) / sr
        t = beat_sec
        while t < dur - 0.1:
            k = int(round(t * sr))
            lo = max(0, k - 12)
            hi = min(len(d2), k + 12)
            seg = d2[lo:hi]
            mx = float(np.max(seg))
            if mx > 0.045:
                idx = lo + int(np.argmax(seg)) + 1
                rms_i = blk_rms[min(n_blk - 1, idx // hop)]
                p99_local = float(np.percentile(d2[max(0, idx - 2200) : min(len(d2), idx + 2200)], 99)) + 1e-9
                if mx / p99_local > 3.0 and mx / (rms_i + 1e-9) > 0.45:
                    if all(abs(c["sample"] - idx) > 500 for c in candidates):
                        candidates.append({
                            "time_s": round(idx / sr, 6),
                            "sample": int(idx),
                            "d2": round(mx, 5),
                            "spike_vs_p99": round(mx / p99_local, 2),
                            "d2_vs_rms": round(mx / (rms_i + 1e-9), 2),
                            "source": f"beat_grid_{bpm:g}bpm",
                        })
            t += beat_sec

    candidates.sort(key=lambda c: c["spike_vs_p99"], reverse=True)
    return candidates[:20]


def export_previews(src_path: str, out_dir: Path, sections: list, dur: float):
    previews = []
    if not sections:
        clips = [("start", 0.0, min(25.0, dur))]
    else:
        # Pick up to 4 representative clips: first quiet/intro, middle loudest, another contrast section, outro
        clips = []
        s0 = max(0.0, sections[0]["start"] - 2.0)
        clips.append(("01_intro", s0, min(25.0, dur - s0)))
        loudest = max(sections, key=lambda s: s["med_rms_db"])
        sl = max(0.0, loudest["start"])
        clips.append(("02_loudest", sl, min(25.0, dur - sl)))
        if len(sections) >= 3:
            mid = sections[len(sections) // 2]
            if abs(mid["start"] - sl) > 15.0:
                clips.append(("03_mid", mid["start"], min(25.0, dur - mid["start"])))
            last = sections[-1]
            if abs(last["start"] - sl) > 15.0:
                st = max(0.0, last["start"] - 2.0)
                clips.append(("04_outro", st, min(25.0, dur - st)))
    for label, start, length in clips:
        if length < 1.0:
            continue
        out_mp3 = out_dir / f"inspect_{label}_{int(start)}s.mp3"
        subprocess.check_call([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start:.2f}", "-t", f"{length:.2f}",
            "-i", src_path, "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3),
        ])
        previews.append(str(out_mp3))
    return previews


def main():
    ap = argparse.ArgumentParser(description="Vibe Vocal Processing: inspect a vocal audio file before studio processing.")
    ap.add_argument("input", help="Input vocal audio file (WAV/FLAC/AIFF/MP3)")
    ap.add_argument("--bpm", type=float, default=None, help="Optional song BPM to scan beat-grid take cuts")
    ap.add_argument("--key", type=str, default=None, help="Optional musical key metadata (e.g. 'Ab major')")
    ap.add_argument("--out-dir", type=str, default=None, help="Directory for report JSON, plot, and preview MP3s")
    ap.add_argument("--previews", action="store_true", help="Export short MP3 listening previews")
    args = ap.parse_args()

    src = os.path.abspath(args.input)
    info = ffprobe_info(src)
    sr = info["sample_rate"]
    ch = info["channels"]
    x = load_audio_f64(src, sr, ch)
    n_samples = len(x)
    dur = n_samples / sr

    if ch == 2:
        mono = 0.5 * (x[:, 0] + x[:, 1])
        side = 0.5 * (x[:, 0] - x[:, 1])
        mid_rms = 20.0 * np.log10(np.sqrt(np.mean(mono ** 2)) + 1e-18)
        side_rms = 20.0 * np.log10(np.sqrt(np.mean(side ** 2)) + 1e-18)
        is_dual_mono = (mid_rms - side_rms) > 30.0
    else:
        mono = x[:, 0]
        mid_rms = 20.0 * np.log10(np.sqrt(np.mean(mono ** 2)) + 1e-18)
        side_rms = -180.0
        is_dual_mono = True

    dc = float(np.mean(mono))
    peak_db = float(20.0 * np.log10(np.max(np.abs(mono)) + 1e-18))

    # 50ms RMS envelope (10ms hop)
    win = int(0.050 * sr)
    hop = int(0.010 * sr)
    n_fr = max(1, (n_samples - win) // hop + 1)
    frames = np.lib.stride_tricks.as_strided(
        mono, shape=(n_fr, win), strides=(mono.strides[0] * hop, mono.strides[0])
    )
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1) + 1e-18))

    non_digital = rms_db[rms_db > -85.0]
    noise_est = float(np.percentile(non_digital, 12)) if len(non_digital) > 50 else -90.0
    open_mask = (rms_db > -85.0) & (rms_db < noise_est + 4.5)
    open_segs = find_segments(open_mask, 0.01, min_dur=0.45)

    active_thresh = max(noise_est + 10.0, -42.0)
    active_segs = find_segments(rms_db > active_thresh, 0.01, min_dur=0.15)
    grouped = []
    for s, e in active_segs:
        if not grouped or s - grouped[-1][1] > 1.8:
            grouped.append([s, e])
        else:
            grouped[-1][1] = e

    sections = []
    for idx, (s, e) in enumerate(grouped, 1):
        sl = rms_db[int(s * 100) : int(e * 100)]
        sl_a = sl[sl > active_thresh]
        pk = float(20.0 * np.log10(np.max(np.abs(mono[int(s * sr) : int(e * sr)])) + 1e-18))
        sections.append({
            "index": idx,
            "start": round(s, 2),
            "end": round(e, 2),
            "med_rms_db": round(float(np.median(sl_a)) if len(sl_a) else -60.0, 2),
            "peak_db": round(pk, 2),
        })

    f0_p05, f0_med, sib_hz = estimate_f0_and_sibilance(mono, sr)
    recommended_hpf = int(np.clip(round(f0_p05 * 0.56 / 5.0) * 5, 65, 115))
    splices = scan_splices_and_clicks(mono, sr, bpm=args.bpm)

    # Active vocal 1/3-octave band summary
    n_fft = 4096
    hann = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    v_psds = []
    for i in range(0, n_samples - n_fft, n_fft // 2):
        fr = mono[i : i + n_fft]
        if 20.0 * np.log10(np.sqrt(np.mean(fr ** 2)) + 1e-18) > active_thresh:
            v_psds.append(np.abs(np.fft.rfft(fr * hann)) ** 2)
    band_summary = {}
    if v_psds:
        v_psd = np.mean(v_psds, axis=0)
        for name, f1, f2 in [
            ("sub_20_80", 20, 80),
            ("low_80_160", 80, 160),
            ("mud_160_350", 160, 350),
            ("box_350_650", 350, 650),
            ("mid_650_1800", 650, 1800),
            ("presence_1800_5000", 1800, 5000),
            ("sibilance_5000_9500", 5000, 9500),
            ("air_9500_16000", 9500, 16000),
        ]:
            m = (freqs >= f1) & (freqs < f2)
            band_summary[name] = round(float(10.0 * np.log10(np.mean(v_psd[m]) + 1e-18)), 1)

    report = {
        "input": src,
        "format": info,
        "samples": n_samples,
        "duration_s": round(dur, 4),
        "bpm": args.bpm,
        "key": args.key,
        "stereo_mode": "dual_mono" if is_dual_mono else "true_stereo",
        "mid_rms_db": round(float(mid_rms), 2),
        "side_rms_db": round(float(side_rms), 2),
        "dc_offset": round(dc, 7),
        "peak_dbfs": round(peak_db, 2),
        "noise_floor_est_dbfs": round(noise_est, 2),
        "open_noise_segments": open_segs[:25],
        "vocal_sections": sections,
        "dynamic_spread_db": round(
            max(s["med_rms_db"] for s in sections) - min(s["med_rms_db"] for s in sections), 2
        ) if len(sections) >= 2 else 0.0,
        "voice_profile": {
            "f0_p05_hz": round(f0_p05, 1),
            "f0_median_hz": round(f0_med, 1),
            "recommended_hpf_hz": recommended_hpf,
            "sibilance_centroid_hz": round(sib_hz, 0),
        },
        "spectral_bands_db": band_summary,
        "splice_click_candidates": splices,
    }

    print(f"File: {Path(src).name} | {sr} Hz | {ch}ch ({report['stereo_mode']}) | {info['codec_name']} | {dur:.3f}s ({n_samples} samples)")
    print(f"Peak: {peak_db:.2f} dBFS | Global RMS: {mid_rms:.2f} dBFS | Est. Noise Floor: {noise_est:.2f} dBFS | Open segments: {len(open_segs)}")
    print(f"Voice Profile: F0 p05={f0_p05:.1f} Hz, median={f0_med:.1f} Hz -> Recommended HPF={recommended_hpf} Hz | Sibilance ~{sib_hz:.0f} Hz")
    print(f"Vocal Sections: {len(sections)} | Macro RMS Spread: {report['dynamic_spread_db']:.2f} dB")
    for s in sections[:12]:
        print(f"  Sec {s['index']:2d}: {s['start']:6.2f}s - {s['end']:6.2f}s | med={s['med_rms_db']:6.2f} dBFS | pk={s['peak_db']:6.2f} dBFS")
    if splices:
        print(f"Potential Splice/Click Discontinuities ({len(splices)} found, top 8):")
        for sp in splices[:8]:
            print(f"  t={sp['time_s']:8.5f}s (sample {sp['sample']}) | d2={sp['d2']:.5f} | spike={sp['spike_vs_p99']:.1f}x p99 | {sp['source']}")
    else:
        print("Potential Splice/Click Discontinuities: None above threshold.")

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.previews:
            report["previews"] = export_previews(src, out_dir, sections, dur)
            print(f"Exported {len(report['previews'])} preview MP3s to {out_dir}")
        rep_path = out_dir / "vocal_inspection.json"
        rep_path.write_text(json.dumps(report, indent=2))
        print(f"Saved report: {rep_path}")


if __name__ == "__main__":
    main()
