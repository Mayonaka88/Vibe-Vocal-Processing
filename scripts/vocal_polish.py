#!/usr/bin/env python3
"""
Vibe Vocal Processing — Studio DSP Engine
Human-preserving, non-generative studio vocal engineering pipeline:
  Stage 1: Click / take-splice repair (pitch-synchronous phase-aligned crossfade)
           + DC removal + voice-adaptive HPF + open-area MMSE-LSA noise removal
  Stage 2: Acoustic breath detection (voiced/sibilant/consonant-protected)
           + configurable breath reduction: off | light | medium | hard | full
  Stage 3: Adaptive de-mud/de-box EQ -> active-gated vocal rider ->
           dual-stage FET + Optical compression -> 4x oversampled warm tube &
           front-presence saturation -> finishing EQ -> split-band de-esser ->
           open-silence floor polish -> lookahead true-peak safety limiter.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path
import numpy as np
import torch
import torchaudio.functional as AF


# ---------------------------------------------------------------------------
# Style Presets (applicable across all vocal styles)
# ---------------------------------------------------------------------------
STYLE_PRESETS = {
    "balanced": {
        "hpf_offset_hz": 0,
        "demud_hz": 235.0, "demud_db": -3.5, "demud_q": 1.15,
        "dyn_mud_hz": 255.0, "dyn_mud_max_db": 2.8,
        "debox_hz": 485.0, "debox_db": -2.5, "debox_q": 1.55,
        "rider_boost_db": 4.8, "rider_cut_db": 3.5, "rider_strength": 0.68,
        "fet_thresh_db": -18.5, "fet_ratio": 4.0, "fet_att_ms": 4.0, "fet_rel_ms": 65.0,
        "opto_thresh_db": -24.0, "opto_ratio": 2.8, "opto_att_ms": 12.0,
        "tube_drive": 1.65, "tube_mix": 0.30, "presence_harm_drive": 3.2, "presence_harm_mix": 0.22,
        "pres_hz": 3200.0, "pres_db": 2.2, "pres_q": 0.85,
        "air_hz": 9500.0, "air_db": 2.4,
        "deess_max_db": 6.0, "deess_thresh_db": -26.0,
        "target_act_rms_db": -15.3,
    },
    "pop-rnb": {
        "hpf_offset_hz": 10,
        "demud_hz": 230.0, "demud_db": -3.8, "demud_q": 1.10,
        "dyn_mud_hz": 250.0, "dyn_mud_max_db": 3.0,
        "debox_hz": 480.0, "debox_db": -2.6, "debox_q": 1.50,
        "rider_boost_db": 5.5, "rider_cut_db": 4.0, "rider_strength": 0.75,
        "fet_thresh_db": -19.5, "fet_ratio": 4.5, "fet_att_ms": 3.5, "fet_rel_ms": 55.0,
        "opto_thresh_db": -25.0, "opto_ratio": 3.2, "opto_att_ms": 10.0,
        "tube_drive": 1.75, "tube_mix": 0.32, "presence_harm_drive": 3.5, "presence_harm_mix": 0.26,
        "pres_hz": 3300.0, "pres_db": 2.6, "pres_q": 0.85,
        "air_hz": 10000.0, "air_db": 3.0,
        "deess_max_db": 6.5, "deess_thresh_db": -27.0,
        "target_act_rms_db": -14.5,
    },
    "rap-hiphop": {
        "hpf_offset_hz": 15,
        "demud_hz": 215.0, "demud_db": -3.6, "demud_q": 1.20,
        "dyn_mud_hz": 240.0, "dyn_mud_max_db": 2.8,
        "debox_hz": 460.0, "debox_db": -2.4, "debox_q": 1.60,
        "rider_boost_db": 4.5, "rider_cut_db": 4.0, "rider_strength": 0.72,
        "fet_thresh_db": -20.0, "fet_ratio": 5.0, "fet_att_ms": 2.2, "fet_rel_ms": 45.0,
        "opto_thresh_db": -24.5, "opto_ratio": 3.0, "opto_att_ms": 9.0,
        "tube_drive": 1.85, "tube_mix": 0.34, "presence_harm_drive": 3.6, "presence_harm_mix": 0.25,
        "pres_hz": 2900.0, "pres_db": 2.5, "pres_q": 0.90,
        "air_hz": 9000.0, "air_db": 2.2,
        "deess_max_db": 6.0, "deess_thresh_db": -26.5,
        "target_act_rms_db": -14.2,
    },
    "ballad-acoustic": {
        "hpf_offset_hz": -5,
        "demud_hz": 240.0, "demud_db": -2.6, "demud_q": 1.20,
        "dyn_mud_hz": 260.0, "dyn_mud_max_db": 2.2,
        "debox_hz": 490.0, "debox_db": -1.8, "debox_q": 1.60,
        "rider_boost_db": 3.8, "rider_cut_db": 2.8, "rider_strength": 0.55,
        "fet_thresh_db": -17.0, "fet_ratio": 3.0, "fet_att_ms": 6.0, "fet_rel_ms": 80.0,
        "opto_thresh_db": -22.5, "opto_ratio": 2.3, "opto_att_ms": 15.0,
        "tube_drive": 1.50, "tube_mix": 0.28, "presence_harm_drive": 2.5, "presence_harm_mix": 0.14,
        "pres_hz": 3100.0, "pres_db": 1.5, "pres_q": 0.80,
        "air_hz": 10000.0, "air_db": 1.6,
        "deess_max_db": 5.0, "deess_thresh_db": -25.0,
        "target_act_rms_db": -16.5,
    },
    "rock-belt": {
        "hpf_offset_hz": 5,
        "demud_hz": 235.0, "demud_db": -3.8, "demud_q": 1.15,
        "dyn_mud_hz": 255.0, "dyn_mud_max_db": 3.4,
        "debox_hz": 500.0, "debox_db": -2.8, "debox_q": 1.50,
        "rider_boost_db": 5.0, "rider_cut_db": 4.2, "rider_strength": 0.72,
        "fet_thresh_db": -19.5, "fet_ratio": 5.0, "fet_att_ms": 3.0, "fet_rel_ms": 55.0,
        "opto_thresh_db": -24.5, "opto_ratio": 3.2, "opto_att_ms": 10.0,
        "tube_drive": 2.10, "tube_mix": 0.38, "presence_harm_drive": 3.4, "presence_harm_mix": 0.22,
        "pres_hz": 2800.0, "pres_db": 2.0, "pres_q": 0.90,
        "air_hz": 9500.0, "air_db": 1.8,
        "deess_max_db": 6.5, "deess_thresh_db": -26.0,
        "target_act_rms_db": -14.5,
    },
    "falsetto-airy": {
        "hpf_offset_hz": 20,
        "demud_hz": 250.0, "demud_db": -2.2, "demud_q": 1.25,
        "dyn_mud_hz": 270.0, "dyn_mud_max_db": 2.0,
        "debox_hz": 500.0, "debox_db": -2.0, "debox_q": 1.60,
        "rider_boost_db": 4.5, "rider_cut_db": 3.0, "rider_strength": 0.62,
        "fet_thresh_db": -18.0, "fet_ratio": 3.2, "fet_att_ms": 5.5, "fet_rel_ms": 75.0,
        "opto_thresh_db": -23.5, "opto_ratio": 2.5, "opto_att_ms": 14.0,
        "tube_drive": 1.45, "tube_mix": 0.25, "presence_harm_drive": 2.6, "presence_harm_mix": 0.16,
        "pres_hz": 3400.0, "pres_db": 1.8, "pres_q": 0.85,
        "air_hz": 10500.0, "air_db": 2.0,
        "deess_max_db": 6.5, "deess_thresh_db": -27.0,
        "target_act_rms_db": -15.8,
    },
    "spoken-podcast": {
        "hpf_offset_hz": 0,
        "demud_hz": 210.0, "demud_db": -3.2, "demud_q": 1.20,
        "dyn_mud_hz": 230.0, "dyn_mud_max_db": 2.5,
        "debox_hz": 450.0, "debox_db": -2.2, "debox_q": 1.60,
        "rider_boost_db": 4.5, "rider_cut_db": 3.5, "rider_strength": 0.70,
        "fet_thresh_db": -19.0, "fet_ratio": 3.5, "fet_att_ms": 4.0, "fet_rel_ms": 60.0,
        "opto_thresh_db": -24.0, "opto_ratio": 2.6, "opto_att_ms": 12.0,
        "tube_drive": 1.35, "tube_mix": 0.22, "presence_harm_drive": 2.4, "presence_harm_mix": 0.14,
        "pres_hz": 3000.0, "pres_db": 2.0, "pres_q": 0.90,
        "air_hz": 9000.0, "air_db": 1.5,
        "deess_max_db": 6.0, "deess_thresh_db": -26.5,
        "target_act_rms_db": -16.0,
    },
}

BREATH_MODES = {
    "off":    {"soft_db": 0.0,   "med_db": 0.0,   "loud_db": 0.0,   "desc": "Bypassed (natural breaths untouched)"},
    "light":  {"soft_db": -6.0,  "med_db": -7.5,  "loud_db": -9.0,  "desc": "Light (~50-65% reduction, organic feel)"},
    "medium": {"soft_db": -12.0, "med_db": -13.5, "loud_db": -15.0, "desc": "Medium (~75-82% reduction, balanced)"},
    "hard":   {"soft_db": -18.5, "med_db": -20.0, "loud_db": -21.0, "desc": "Hard (~88-91% reduction, subtle human studio)"},
    "full":   {"soft_db": -48.0, "med_db": -52.0, "loud_db": -55.0, "desc": "Full (~99.7% removal, hyper-clean)"},
}


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------
def ffprobe_info(path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=codec_name,sample_rate,channels",
        "-of", "json", path,
    ]
    stream = json.loads(subprocess.check_output(cmd, text=True))["streams"][0]
    return {
        "codec_name": stream.get("codec_name", "pcm_f32le"),
        "sample_rate": int(stream["sample_rate"]),
        "channels": int(stream["channels"]),
    }


def load_audio_f64(path: str, channels: int) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ])
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64).reshape(-1, channels)


def save_audio(path: str, data_2d: np.ndarray, sr: int, codec: str = "pcm_f32le"):
    out_codec = codec if codec in ("pcm_f32le", "pcm_s24le", "pcm_s16le", "pcm_f64le") else "pcm_f32le"
    ch = data_2d.shape[1]
    f32 = np.ascontiguousarray(data_2d.astype(np.float32))
    p = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error",
        "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", "-",
        "-c:a", out_codec, path,
    ], stdin=subprocess.PIPE)
    p.communicate(f32.tobytes())
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


# ---------------------------------------------------------------------------
# Biquad & Envelope Primitives
# ---------------------------------------------------------------------------
def biquad_hpf(x: np.ndarray, f0: float, Q: float = 0.7071, sr: int = 44100) -> np.ndarray:
    return AF.highpass_biquad(torch.from_numpy(x.astype(np.float64)), sr, f0, Q=Q).numpy()


def butterworth_hpf_4th(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    xt = torch.from_numpy(x.astype(np.float64))
    for Q in (0.541196100146197, 1.3065629648763766):
        xt = AF.highpass_biquad(xt, sr, cutoff_hz, Q=Q)
    return xt.numpy()


def biquad_eq(x: np.ndarray, f0: float, gain_db: float, Q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 1e-4:
        return x
    return AF.equalizer_biquad(torch.from_numpy(x.astype(np.float64)), sr, f0, gain_db, Q=Q).numpy()


def biquad_highshelf(x: np.ndarray, f0: float, gain_db: float, Q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 1e-4:
        return x
    return AF.treble_biquad(torch.from_numpy(x.astype(np.float64)), sr, gain_db, central_freq=f0, Q=Q).numpy()


def biquad_bandpass(x: np.ndarray, f0: float, Q: float, sr: int) -> np.ndarray:
    return AF.bandpass_biquad(torch.from_numpy(x.astype(np.float64)), sr, f0, Q=Q, const_skirt_gain=False).numpy()


def smooth_peak_env(x_abs: np.ndarray, att_ms: float, rel_ms: float, sr: int) -> np.ndarray:
    hop = max(1, int(round(0.0005 * sr)))
    n = len(x_abs)
    n_blk = (n + hop - 1) // hop
    pad = n_blk * hop - n
    padded = np.concatenate([x_abs, np.zeros(pad)]) if pad else x_abs
    blk_pk = np.max(padded.reshape(n_blk, hop), axis=1)
    sr_c = sr / hop
    a_att = np.exp(-1.0 / max(1e-6, att_ms * 1e-3 * sr_c))
    a_rel = np.exp(-1.0 / max(1e-6, rel_ms * 1e-3 * sr_c))
    env = np.empty(n_blk, dtype=np.float64)
    e = 0.0
    for i in range(n_blk):
        v = blk_pk[i]
        e = (a_att * e + (1.0 - a_att) * v) if v > e else (a_rel * e + (1.0 - a_rel) * v)
        env[i] = e
    return np.interp(np.arange(n), np.arange(n_blk) * hop + hop * 0.5, env)


def smooth_rms_env(x: np.ndarray, win_ms: float, att_ms: float, rel_ms: float, sr: int) -> np.ndarray:
    hop = max(1, int(round(0.0005 * sr)))
    n = len(x)
    n_blk = (n + hop - 1) // hop
    pad = n_blk * hop - n
    padded = np.concatenate([x, np.zeros(pad)]) if pad else x
    blk_sq = np.mean(padded.reshape(n_blk, hop) ** 2, axis=1)
    w = max(1, int(round((win_ms * 1e-3) * (sr / hop))))
    rms_blk = np.sqrt(np.convolve(blk_sq, np.ones(w) / w, mode="same") + 1e-18)
    sr_c = sr / hop
    a_att = np.exp(-1.0 / max(1e-6, att_ms * 1e-3 * sr_c))
    a_rel = np.exp(-1.0 / max(1e-6, rel_ms * 1e-3 * sr_c))
    env = np.empty(n_blk, dtype=np.float64)
    e = rms_blk[0]
    for i in range(n_blk):
        v = rms_blk[i]
        e = (a_att * e + (1.0 - a_att) * v) if v > e else (a_rel * e + (1.0 - a_rel) * v)
        env[i] = e
    return np.interp(np.arange(n), np.arange(n_blk) * hop + hop * 0.5, env)


def soft_knee_gr_db(level_db: np.ndarray, thresh_db: float, ratio: float, knee_db: float) -> np.ndarray:
    over = level_db - thresh_db
    half_k = 0.5 * knee_db
    gr = np.zeros_like(level_db)
    if knee_db > 0:
        in_k = (over > -half_k) & (over < half_k)
        above = over >= half_k
        gr[in_k] = ((1.0 / ratio - 1.0) * (over[in_k] + half_k) ** 2) / (2.0 * knee_db)
        gr[above] = (1.0 / ratio - 1.0) * over[above]
    else:
        above = over > 0
        gr[above] = (1.0 / ratio - 1.0) * over[above]
    return gr


# ---------------------------------------------------------------------------
# Stage 1A: Pitch-Synchronous Phase-Aligned Splice / Click Repair
# ---------------------------------------------------------------------------
def interp_cubic(sig: np.ndarray, idx_f: np.ndarray) -> np.ndarray:
    idx0 = np.floor(idx_f).astype(np.int64)
    t = idx_f - idx0
    n = len(sig) - 1
    p0 = sig[np.clip(idx0 - 1, 0, n)]
    p1 = sig[np.clip(idx0,     0, n)]
    p2 = sig[np.clip(idx0 + 1, 0, n)]
    p3 = sig[np.clip(idx0 + 2, 0, n)]
    a0 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3
    a1 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
    a2 = -0.5 * p0 + 0.5 * p2
    a3 = p1
    return ((a0 * t + a1) * t + a2) * t + a3


def estimate_local_period(sig: np.ndarray, sr: int, fmin: float = 80.0, fmax: float = 750.0):
    lag_min = max(12, int(sr / fmax))
    lag_max = min(len(sig) // 2 - 2, int(sr / fmin))
    s = sig - np.mean(sig)
    best_lag, best_r = lag_min, -1.0
    for lag in range(lag_min, lag_max):
        a, b = s[:-lag], s[lag:]
        r = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
        if r > best_r:
            best_r, best_lag = r, lag
    def corr_at(lag):
        a, b = s[:-lag], s[lag:]
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    if lag_min < best_lag < lag_max - 1:
        rm, r0, rp = corr_at(best_lag - 1), best_r, corr_at(best_lag + 1)
        den = rm - 2 * r0 + rp
        delta = np.clip(0.5 * (rm - rp) / den, -0.5, 0.5) if abs(den) > 1e-12 else 0.0
    else:
        delta = 0.0
    return best_lag + delta, best_r


def repair_single_splice(sig: np.ndarray, c: int, sr: int) -> np.ndarray:
    """Repairs a take-cut phase/amplitude discontinuity at sample c with zero timing shift."""
    out = sig.copy()
    W = int(0.035 * sr)
    if c < W + 700 or c + W + 700 >= len(sig):
        return out

    T_A, r_A = estimate_local_period(sig[c - 650 : c], sr)
    T_B, r_B = estimate_local_period(sig[c : c + 650], sr)

    if r_A > 0.70 and r_B > 0.70:
        # Pitch-synchronous phase-aligned micro-crossfade for sustained voiced splice
        XF = int(0.0045 * sr)
        u = np.arange(-W, W, dtype=np.float64)
        m_xf = (u >= -XF) & (u <= XF)
        half_T = 0.5 * min(T_A, T_B)

        def build_streams(phi):
            sA_p = np.clip((u + W) / W, 0.0, 1.0)
            shift_A = (-0.5 * phi) * 0.5 * (1.0 - np.cos(np.pi * sA_p))
            sB_p = np.clip(u / W, 0.0, 1.0)
            shift_B = (+0.5 * phi) * 0.5 * (1.0 + np.cos(np.pi * sB_p))

            idx_A = c + u + shift_A
            over_A = idx_A > (c - 2.0)
            if np.any(over_A):
                idx_A[over_A] -= np.ceil((idx_A[over_A] - (c - 2.0)) / T_A) * T_A
            sig_A = interp_cubic(sig, idx_A)

            idx_B = c + u + shift_B
            under_B = idx_B < (c + 2.0)
            if np.any(under_B):
                idx_B[under_B] += np.ceil(((c + 2.0) - idx_B[under_B]) / T_B) * T_B
            sig_B = interp_cubic(sig, idx_B)
            return sig_A, sig_B

        best_phi, best_c = 0.0, -1.0
        for ph in np.linspace(-half_T, half_T, 241):
            sA, sB = build_streams(ph)
            a, b = sA[m_xf], sB[m_xf]
            r = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
            if r > best_c:
                best_c, best_phi = r, ph
        for ph in np.linspace(best_phi - 1.5, best_phi + 1.5, 61):
            sA, sB = build_streams(ph)
            a, b = sA[m_xf], sB[m_xf]
            r = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
            if r > best_c:
                best_c, best_phi = r, ph

        sA, sB = build_streams(best_phi)
        xf_p = np.clip((u + XF) / (2.0 * XF), 0.0, 1.0)
        w_B = 0.5 * (1.0 - np.cos(np.pi * xf_p))
        out[c - W : c + W] = (1.0 - w_B) * sA + w_B * sB
    else:
        # Unvoiced / short transient impulse click: smooth cubic Hermite bridge over +-1.2 ms
        hw = max(8, int(0.0012 * sr))
        a, b = c - hw, c + hw
        y0, y1 = sig[a], sig[b]
        m0 = (sig[a] - sig[a - 4]) / 4.0
        m1 = (sig[b + 4] - sig[b]) / 4.0
        L = b - a
        t = np.linspace(0.0, 1.0, L)
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h10 = t ** 3 - 2 * t ** 2 + t
        h01 = -2 * t ** 3 + 3 * t ** 2
        h11 = t ** 3 - t ** 2
        out[a:b] = h00 * y0 + h10 * (m0 * L) + h01 * y1 + h11 * (m1 * L)
    return out


def detect_auto_splices(mono: np.ndarray, sr: int, bpm: float = None) -> list:
    d2 = np.abs(np.diff(mono, n=2))
    hop = max(1, int(0.010 * sr))
    n_blk = len(mono) // hop
    blk_rms = np.sqrt(np.mean(mono[: n_blk * hop].reshape(n_blk, hop) ** 2, axis=1) + 1e-18)
    hits = []

    # High-confidence beat-grid splices (if BPM given)
    if bpm and bpm > 0:
        beat = 60.0 / bpm
        t = beat
        while t < len(mono) / sr - 0.1:
            k = int(round(t * sr))
            lo, hi = max(0, k - 10), min(len(d2), k + 10)
            seg = d2[lo:hi]
            mx = float(np.max(seg))
            if mx > 0.055:
                idx = lo + int(np.argmax(seg)) + 1
                rms_i = blk_rms[min(n_blk - 1, idx // hop)]
                p99_loc = float(np.percentile(d2[max(0, idx - 2200) : min(len(d2), idx + 2200)], 99)) + 1e-9
                if mx / p99_loc > 3.5 and mx / (rms_i + 1e-9) > 0.55:
                    hits.append(idx)
            t += beat

    # Global severe step-discontinuity scan (catches non-grid take cuts / digital clicks)
    b_len = max(1, int(0.050 * sr))
    for b in range(len(d2) // b_len):
        s0 = b * b_len
        seg = d2[s0 : s0 + b_len]
        mx = float(np.max(seg))
        if mx < 0.075:
            continue
        p99 = float(np.percentile(seg, 99)) + 1e-9
        if mx / p99 > 6.0:
            idx = s0 + int(np.argmax(seg)) + 1
            rms_i = blk_rms[min(n_blk - 1, idx // hop)]
            if mx / (rms_i + 1e-9) > 0.70 and all(abs(idx - h) > int(0.05 * sr) for h in hits):
                hits.append(idx)
    return sorted(hits)


# ---------------------------------------------------------------------------
# Stage 1B: Open-Area Stationary MMSE-LSA Spectral Noise Removal
# ---------------------------------------------------------------------------
def exp1_fast(v: np.ndarray) -> np.ndarray:
    v = np.maximum(v, 1e-12)
    out = np.empty_like(v)
    m1 = v <= 1.0
    v1 = v[m1]
    out[m1] = (
        -np.log(v1) - 0.57721566 + 0.99999193 * v1 - 0.24991055 * v1 ** 2
        + 0.05519968 * v1 ** 3 - 0.00976004 * v1 ** 4 + 0.00107857 * v1 ** 5
    )
    m2 = ~m1
    v2 = v[m2]
    num = v2 ** 4 + 8.5733287401 * v2 ** 3 + 18.0590169730 * v2 ** 2 + 8.6347608925 * v2 + 0.2677737343
    den = v2 ** 4 + 9.5733223454 * v2 ** 3 + 25.6329561486 * v2 ** 2 + 21.0996530827 * v2 + 3.9584969228
    out[m2] = (num / den) * np.exp(-v2) / v2
    return out


def auto_open_noise_mask(power: np.ndarray, freqs: np.ndarray, times: np.ndarray, manual_regions=None):
    n_frames = power.shape[1]
    if manual_regions:
        mask = np.zeros(n_frames, dtype=bool)
        for s, e in manual_regions:
            mask |= (times >= s) & (times <= e)
        if np.sum(mask) >= 15:
            return mask

    # Frame energy in 90-12000 Hz
    m_f = (freqs >= 90) & (freqs <= 12000)
    # Estimate frame RMS in dBFS to ensure we only profile genuine open-area room noise (<-38 dBFS),
    # never mistaking loud breaths in a short non-stop chorus clip for stationary room noise!
    # Parseval scaling for Hann window of length n_fft
    n_fft = (power.shape[0] - 1) * 2
    rms_est_db = 10.0 * np.log10(np.sum(power[m_f, :], axis=0) / (0.375 * (n_fft ** 2)) + 1e-18)
    valid = (rms_est_db > -92.0) & (rms_est_db < -38.0)
    if np.sum(valid) < 25:
        return np.zeros(n_frames, dtype=bool)
    thresh = np.percentile(rms_est_db[valid], 15)
    cand = valid & (rms_est_db <= thresh + 3.0)
    # Prefer interior of contiguous open spans (>= 0.25s) to exclude vocal tails/breaths
    hop_s = float(times[1] - times[0]) if len(times) > 1 else 0.006
    min_run = max(5, int(round(0.25 / hop_s)))
    trim = max(2, int(round(0.06 / hop_s)))
    clean_mask = np.zeros(n_frames, dtype=bool)
    i = 0
    while i < n_frames:
        if cand[i]:
            j = i
            while j < n_frames and cand[j]:
                j += 1
            if j - i >= min_run:
                clean_mask[i + trim : j - trim] = True
            i = j
        else:
            i += 1
    if np.sum(clean_mask) < 20:
        clean_mask = cand
    return clean_mask


def mmse_lsa_denoise(x: np.ndarray, sr: int, mode: str = "on", manual_regions=None) -> np.ndarray:
    if mode == "off":
        return x
    n_fft = 2048 if sr <= 48000 else 4096
    hop = n_fft // 8
    xt = torch.from_numpy(x.astype(np.float64))
    win = torch.hann_window(n_fft, dtype=torch.float64)
    stft = torch.stft(xt, n_fft=n_fft, hop_length=hop, window=win, return_complex=True, center=True)
    mag = torch.abs(stft).numpy()
    phase = torch.angle(stft).numpy()
    power = mag ** 2
    n_bins, n_frames = power.shape
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    times = np.arange(n_frames) * (hop / sr)

    open_mask = auto_open_noise_mask(power, freqs, times, manual_regions=manual_regions)
    if np.sum(open_mask) < 10:
        return x  # Already digitally silent / no measurable room noise

    nf_pow = power[:, open_mask]
    fr_tot = np.sum(nf_pow, axis=0)
    keep = fr_tot <= np.percentile(fr_tot, 85)
    noise_psd = np.mean(nf_pow[:, keep], axis=1)

    if mode == "light":
        beta = np.where(freqs < 450, 1.35, 1.15)
        g_min = 10.0 ** (-20.0 / 20.0)
    else:
        beta = np.where(freqs < 450, 1.85, np.where(freqs < 1500, 1.50, 1.30))
        g_min = 10.0 ** (-34.0 / 20.0)

    noise_eff = np.maximum(noise_psd * beta, 1e-18)
    alpha = 0.98
    xi_min = 10.0 ** (-25.0 / 10.0)
    G = np.ones_like(power)
    prev_clean = np.zeros(n_bins, dtype=np.float64)

    for t in range(n_frames):
        gamma = np.minimum(power[:, t] / noise_eff, 1e6)
        if t == 0:
            xi = np.maximum(gamma - 1.0, xi_min)
        else:
            xi = np.maximum(alpha * (prev_clean / noise_eff) + (1.0 - alpha) * np.maximum(gamma - 1.0, 0.0), xi_min)
        v = (xi / (1.0 + xi)) * gamma
        g = np.clip((xi / (1.0 + xi)) * np.exp(0.5 * np.minimum(exp1_fast(v), 20.0)), g_min, 1.0)
        G[:, t] = g
        prev_clean = (g ** 2) * power[:, t]

    logG = np.log(G + 1e-12)
    logG_sm = logG.copy()
    logG_sm[1:-1, :] = 0.2 * logG[:-2, :] + 0.6 * logG[1:-1, :] + 0.2 * logG[2:, :]
    G_final = np.where(G < 0.7, np.exp(logG_sm), G)

    clean_stft = torch.from_numpy((mag * G_final) * np.exp(1j * phase))
    y = torch.istft(clean_stft, n_fft=n_fft, hop_length=hop, window=win, length=len(x), center=True)
    return y.numpy()


# ---------------------------------------------------------------------------
# Stage 2: Breath Detection & Configurable Reduction
# ---------------------------------------------------------------------------
def detect_breaths(mono: np.ndarray, sr: int) -> list:
    hop = int(round(0.010 * sr))
    win_len = int(round(0.032 * sr))
    n_fft = 1 << (win_len - 1).bit_length()
    n_samples = len(mono)
    n_frames = max(0, (n_samples - win_len) // hop + 1)
    if n_frames < 20:
        return []

    frames = np.lib.stride_tricks.as_strided(
        mono, shape=(n_frames, win_len), strides=(mono.strides[0] * hop, mono.strides[0])
    ).copy()
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1) + 1e-18))

    hann = np.hanning(win_len)
    spec = np.abs(np.fft.rfft(frames * hann, n=n_fft, axis=1))
    psd = spec ** 2 + 1e-18
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    e_low = np.sum(psd[:, (freqs >= 85) & (freqs < 650)], axis=1)
    e_mid = np.sum(psd[:, (freqs >= 700) & (freqs < 4200)], axis=1)
    e_sib = np.sum(psd[:, (freqs >= 4800) & (freqs < 11000)], axis=1)
    sib_vs_mid = 10.0 * np.log10((e_sib + 1e-18) / (e_mid + 1e-18))
    low_vs_mid = 10.0 * np.log10((e_low + 1e-18) / (e_mid + 1e-18))

    m_c = (freqs >= 100) & (freqs <= 12000)
    centroid = np.sum(spec[:, m_c] * freqs[m_c], axis=1) / (np.sum(spec[:, m_c], axis=1) + 1e-12)
    m_sfm = (freqs >= 400) & (freqs <= 5000)
    sfm = np.exp(np.mean(np.log(psd[:, m_sfm]), axis=1)) / (np.mean(psd[:, m_sfm], axis=1) + 1e-18)

    lag_min = max(10, int(sr / 950))
    lag_max = min(n_fft // 2, int(sr / 85))
    acf_fft = np.fft.irfft(np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2, n=n_fft, axis=1)
    acf_norm = acf_fft[:, : lag_max + 1] / (acf_fft[:, 0:1] + 1e-18)
    periodicity = np.max(acf_norm[:, lag_min:lag_max], axis=1)

    is_voiced = (rms_db > -55.0) & ((periodicity > 0.75) | ((sfm < 0.032) & (periodicity > 0.48)))
    is_sibilant = (rms_db > -58.0) & ((sib_vs_mid > -2.5) | (centroid > 5300.0))

    is_breath = (
        (rms_db > -64.0)
        & (~is_voiced)
        & (~is_sibilant)
        & (periodicity < 0.74)
        & (sfm > 0.040)
        & (low_vs_mid < 10.5)
        & (sib_vs_mid < -4.0)
        & (centroid >= 1300.0)
        & (centroid <= 5100.0)
    )

    # Close gaps up to 40ms if no voiced/sibilant frames inside
    mask = is_breath.copy()
    i = 0
    while i < n_frames:
        if mask[i]:
            j = i
            while j < n_frames and mask[j]:
                j += 1
            k = j
            while k < min(n_frames, j + 5) and not mask[k]:
                k += 1
            if k < min(n_frames, j + 5) and mask[k]:
                if not np.any(is_voiced[j:k]) and not np.any(is_sibilant[j:k]):
                    mask[j:k] = True
                    continue
            i = j
        else:
            i += 1

    raw_segs = []
    in_s, s_i = False, 0
    for i in range(n_frames):
        if mask[i] and not in_s:
            in_s, s_i = True, i
        elif not mask[i] and in_s:
            in_s = False
            raw_segs.append((s_i, i))
    if in_s:
        raw_segs.append((s_i, n_frames))

    breaths = []
    for s_i, e_i in raw_segs:
        dur_ms = (e_i - s_i) * 10.0
        if dur_ms < 120.0 or dur_ms > 1500.0:
            continue
        pk_rms = float(np.max(rms_db[s_i:e_i]))
        if pk_rms < -57.0:
            continue
        med_sfm = float(np.median(sfm[s_i:e_i]))
        if med_sfm < 0.065:
            continue

        # Protect intra-word 'h' / aspiration tightly sandwiched between loud vowels
        left_loud = np.any(is_voiced[max(0, s_i - 4) : s_i] & (rms_db[max(0, s_i - 4) : s_i] > -28.0))
        right_loud = np.any(is_voiced[e_i : min(n_frames, e_i + 4)] & (rms_db[e_i : min(n_frames, e_i + 4)] > -28.0))
        if dur_ms < 160.0 and left_loud and right_loud:
            continue

        orig_s, orig_e = s_i, e_i
        while s_i > max(0, orig_s - 8):
            if is_voiced[s_i - 1] or is_sibilant[s_i - 1] or rms_db[s_i - 1] <= -68.0:
                break
            if rms_db[s_i - 1] > rms_db[s_i] + 3.0:
                break
            if low_vs_mid[s_i - 1] > 10.0 or sib_vs_mid[s_i - 1] > -3.0:
                break
            s_i -= 1
        while e_i < min(n_frames - 1, orig_e + 8):
            if is_voiced[e_i] or is_sibilant[e_i] or rms_db[e_i] <= -68.0:
                break
            if rms_db[e_i] > rms_db[e_i - 1] + 2.5:
                break
            if low_vs_mid[e_i] > 10.0 or sib_vs_mid[e_i] > -3.0:
                break
            e_i += 1
        if e_i - s_i > 12:
            tail = rms_db[e_i - 6 : e_i]
            mp = int(np.argmin(tail))
            if mp < len(tail) - 1 and tail[-1] - tail[mp] > 5.0:
                e_i = (e_i - 6) + mp + 1
        if e_i < n_frames - 2 and is_voiced[e_i] and rms_db[e_i - 1] > -30.0:
            e_i = max(s_i + 8, e_i - 1)

        t_start = max(0.0, (s_i * hop) / sr)
        t_end = min(n_samples / sr, (e_i * hop + win_len // 2) / sr)
        if (t_end - t_start) * 1000.0 < 110.0:
            continue
        breaths.append({
            "start": round(t_start, 3),
            "end": round(t_end, 3),
            "dur_ms": round((t_end - t_start) * 1000.0, 1),
            "peak_rms_db": round(pk_rms, 1),
        })

    merged = []
    for b in breaths:
        if merged and b["start"] <= merged[-1]["end"] + 0.04:
            f1, f2 = int(merged[-1]["end"] * 100), int(b["start"] * 100)
            if f2 <= f1 or not np.any(is_voiced[f1:f2]):
                merged[-1]["end"] = max(merged[-1]["end"], b["end"])
                merged[-1]["dur_ms"] = round((merged[-1]["end"] - merged[-1]["start"]) * 1000.0, 1)
                merged[-1]["peak_rms_db"] = max(merged[-1]["peak_rms_db"], b["peak_rms_db"])
                continue
        merged.append(b)
    return merged


def build_breath_gain_env(n_samples: int, sr: int, breaths: list, mode: str, override_db: float = None) -> np.ndarray:
    gain_env = np.ones(n_samples, dtype=np.float64)
    if mode == "off" and override_db is None:
        return gain_env
    cfg = BREATH_MODES[mode]
    fade_samp = int(round((0.015 if mode == "full" else 0.020) * sr))
    for b in breaths:
        a = max(0, int(round(b["start"] * sr)))
        c = min(n_samples, int(round(b["end"] * sr)))
        if c <= a + 4:
            continue
        if override_db is not None:
            target_db = -abs(override_db)
        else:
            pk = b.get("peak_rms_db", -38.0)
            if pk > -30.0:
                target_db = cfg["loud_db"]
            elif pk > -40.0:
                target_db = cfg["med_db"]
            else:
                target_db = cfg["soft_db"]
        g_target = 10.0 ** (target_db / 20.0)
        length = c - a
        if length <= 2 * fade_samp:
            t_u = np.linspace(0.0, 2.0 * np.pi, length)
            dip = 1.0 - (1.0 - g_target) * 0.5 * (1.0 - np.cos(t_u))
        else:
            dip = np.full(length, g_target, dtype=np.float64)
            r_in = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_samp) / fade_samp))
            dip[:fade_samp] = g_target + (1.0 - g_target) * r_in
            dip[-fade_samp:] = g_target + (1.0 - g_target) * r_in[::-1]
        gain_env[a:c] = np.minimum(gain_env[a:c], dip)
    return gain_env


def export_breath_montage(mono: np.ndarray, sr: int, breaths: list, out_mp3: Path):
    gap = np.zeros(int(0.18 * sr), dtype=np.float64)
    chunks = []
    for b in breaths:
        seg = mono[int(b["start"] * sr) : int(b["end"] * sr)].copy()
        fl = min(int(0.005 * sr), len(seg) // 2)
        if fl > 1:
            r = 0.5 * (1.0 - np.cos(np.pi * np.arange(fl) / fl))
            seg[:fl] *= r
            seg[-fl:] *= r[::-1]
        chunks.extend([seg, gap])
    montage = np.concatenate(chunks) if chunks else np.zeros(sr)
    montage *= 0.7 / (np.max(np.abs(montage)) + 1e-12)
    f32 = np.ascontiguousarray(montage.astype(np.float32))
    p = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error",
        "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
        "-c:a", "libmp3lame", "-b:a", "160k", str(out_mp3),
    ], stdin=subprocess.PIPE)
    p.communicate(f32.tobytes())


# ---------------------------------------------------------------------------
# Stage 3: Adaptive Studio Vocal Polish Chain
# ---------------------------------------------------------------------------
def estimate_voice_adaptation(mono: np.ndarray, sr: int):
    hop = int(0.025 * sr)
    win = int(0.046 * sr)
    n_fft = 1 << (win - 1).bit_length()
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    lag_min, lag_max = max(10, int(sr / 900)), min(win // 2, int(sr / 65))
    f0s, sibs = [], []
    for i in range(0, max(0, (len(mono) - win) // hop), 3):
        fr = mono[i * hop : i * hop + win]
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(fr ** 2)) + 1e-18)
        if rms_db < -38.0:
            continue
        spec = np.abs(np.fft.rfft(fr * hann, n=n_fft))
        psd = spec ** 2 + 1e-18
        e_low = np.sum(psd[(freqs >= 70) & (freqs < 650)])
        e_mid = np.sum(psd[(freqs >= 700) & (freqs < 4200)])
        e_sib = np.sum(psd[(freqs >= 4800) & (freqs < 12000)])
        if 10.0 * np.log10((e_sib + 1e-18) / (e_mid + 1e-18)) > 3.0:
            m = (freqs >= 4500) & (freqs <= 12000)
            sibs.append(float(np.sum(spec[m] * freqs[m]) / (np.sum(spec[m]) + 1e-12)))
            continue
        if e_low > e_mid * 0.5:
            acf = np.fft.irfft(np.abs(np.fft.rfft(fr, n=n_fft)) ** 2, n=n_fft)
            acf_n = acf[: lag_max + 1] / (acf[0] + 1e-18)
            pk = lag_min + int(np.argmax(acf_n[lag_min:lag_max]))
            if acf_n[pk] > 0.72:
                f0s.append(sr / pk)
    f0_p05 = float(np.percentile(f0s, 5)) if len(f0s) >= 10 else 140.0
    hpf_hz = float(np.clip(round(f0_p05 * 0.56 / 5.0) * 5.0, 65.0, 110.0))
    sib_hz = float(np.clip(np.median(sibs) if len(sibs) >= 5 else 7200.0, 5500.0, 9200.0))
    return hpf_hz, sib_hz


def dynamic_eq_band_stereo(X: np.ndarray, f0: float, Q: float, thresh_db: float, max_cut_db: float, sr: int) -> np.ndarray:
    bands = np.column_stack([biquad_bandpass(X[:, c], f0, Q, sr) for c in range(X.shape[1])])
    mono_b = np.mean(bands, axis=1)
    env = smooth_rms_env(mono_b, win_ms=25.0, att_ms=15.0, rel_ms=95.0, sr=sr)
    gr_db = np.maximum(-max_cut_db, soft_knee_gr_db(20.0 * np.log10(env + 1e-12), thresh_db, 2.5, 6.0))
    g_lin = 10.0 ** (gr_db / 20.0)
    return X - (1.0 - g_lin)[:, None] * bands


def vocal_rider_gain(mono: np.ndarray, sr: int, target_db: float, max_boost: float, max_cut: float, strength: float) -> np.ndarray:
    hop = max(1, int(round(0.005 * sr)))
    n = len(mono)
    n_blk = (n + hop - 1) // hop
    pad = n_blk * hop - n
    padded = np.concatenate([mono, np.zeros(pad)]) if pad else mono
    blk_sq = np.mean(padded.reshape(n_blk, hop) ** 2, axis=1)
    w = max(1, int(round(0.220 / 0.005)))
    rms_db = 20.0 * np.log10(np.sqrt(np.convolve(blk_sq, np.ones(w) / w, mode="same") + 1e-18))

    # Adaptive active gate: 18 dB below 90th-percentile active vocal level, clamped [-44, -36]
    act_p90 = float(np.percentile(rms_db[rms_db > -60.0], 90)) if np.any(rms_db > -60.0) else -18.0
    gate_db = float(np.clip(act_p90 - 22.0, -44.0, -36.0))
    act = np.clip((rms_db - (gate_db - 4.0)) / 8.0, 0.0, 1.0)
    act = 0.5 * (1.0 - np.cos(np.pi * act))

    desired = act * np.clip((target_db - rms_db) * strength, -max_cut, max_boost)
    sr_c = sr / hop
    a_down = np.exp(-1.0 / (0.140 * sr_c))
    a_up = np.exp(-1.0 / (0.320 * sr_c))
    sm = np.empty(n_blk, dtype=np.float64)
    g = 0.0
    for i in range(n_blk):
        d = desired[i]
        g = (a_down * g + (1.0 - a_down) * d) if d < g else (a_up * g + (1.0 - a_up) * d)
        sm[i] = g
    g_db = np.interp(np.arange(n), np.arange(n_blk) * hop + hop * 0.5, sm)
    return 10.0 ** (g_db / 20.0)


def oversampled_saturation_1ch(x: np.ndarray, sr: int, tube_drive: float, tube_mix: float, harm_drive: float, harm_mix: float, os_factor: int = 4) -> np.ndarray:
    if tube_mix <= 1e-4 and harm_mix <= 1e-4:
        return x
    n = len(x)
    xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
    x_up = AF.resample(xt, sr, sr * os_factor, resampling_method="sinc_interp_kaiser", lowpass_filter_width=32).squeeze(0).numpy().astype(np.float64)

    u = tube_drive * x_up
    y_tube_up = np.tanh(u + 0.12 * (u ** 2) * np.tanh(u * 2.0 + 1.0)) / tube_drive
    y_tube_up -= np.mean(y_tube_up)
    y_tube = AF.resample(torch.from_numpy(y_tube_up.astype(np.float32)).unsqueeze(0), sr * os_factor, sr, resampling_method="sinc_interp_kaiser", lowpass_filter_width=32).squeeze(0).numpy().astype(np.float64)
    y_tube = y_tube[:n] if len(y_tube) >= n else np.pad(y_tube, (0, n - len(y_tube)))
    y_tube = biquad_hpf(y_tube, 25.0, 0.7071, sr)

    x_hi = biquad_hpf(x, 1100.0, 0.7071, sr)
    x_hi_up = AF.resample(torch.from_numpy(x_hi.astype(np.float32)).unsqueeze(0), sr, sr * os_factor, resampling_method="sinc_interp_kaiser", lowpass_filter_width=32).squeeze(0).numpy().astype(np.float64)
    harm_up = (np.tanh(harm_drive * x_hi_up) / harm_drive) - x_hi_up
    harm = AF.resample(torch.from_numpy(harm_up.astype(np.float32)).unsqueeze(0), sr * os_factor, sr, resampling_method="sinc_interp_kaiser", lowpass_filter_width=32).squeeze(0).numpy().astype(np.float64)
    harm = harm[:n] if len(harm) >= n else np.pad(harm, (0, n - len(harm)))
    harm = biquad_hpf(harm, 1500.0, 0.7071, sr)

    return (1.0 - tube_mix) * x + tube_mix * y_tube + harm_mix * harm


def lookahead_limiter_stereo(X: np.ndarray, ceiling_db: float, lookahead_ms: float, rel_ms: float, sr: int) -> np.ndarray:
    ceiling = 10.0 ** (ceiling_db / 20.0)
    n = X.shape[0]
    abs_x = np.max(np.abs(X), axis=1)
    la = max(2, int(round(lookahead_ms * 1e-3 * sr)))
    w = 2 * la + 1
    xp = np.pad(abs_x, (la, la), mode="constant")
    rem = (w - (len(xp) % w)) % w
    if rem:
        xp = np.pad(xp, (0, rem), mode="constant")
    blocks = xp.reshape(-1, w)
    pref = np.maximum.accumulate(blocks, axis=1).ravel()
    suff = np.maximum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
    slide_max = np.maximum(suff[:n], pref[w - 1 : w - 1 + n])
    req_g = np.minimum(1.0, ceiling / np.maximum(slide_max, 1e-12))

    hop = max(1, int(round(0.00025 * sr)))
    n_blk = (n + hop - 1) // hop
    pad = n_blk * hop - n
    req_pad = np.concatenate([req_g, np.ones(pad)]) if pad else req_g
    blk_min = np.min(req_pad.reshape(n_blk, hop), axis=1)
    a_r = np.exp(-1.0 / ((rel_ms * 1e-3) * (sr / hop)))
    g_sm = np.empty(n_blk, dtype=np.float64)
    g = 1.0
    for i in range(n_blk):
        v = blk_min[i]
        g = v if v < g else (a_r * g + (1.0 - a_r) * v)
        g_sm[i] = g
    g_env = np.interp(np.arange(n), np.arange(n_blk) * hop + hop * 0.5, g_sm)
    k_len = max(3, int(0.0015 * sr))
    g_env = np.convolve(g_env, np.ones(k_len) / k_len, mode="same")
    g_env = np.minimum(g_env, ceiling / np.maximum(abs_x, 1e-12))
    return X * g_env[:, None]


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def parse_noise_regions(spec: str):
    if not spec:
        return None
    out = []
    for part in spec.split(","):
        a, b = part.strip().split("-")
        out.append((float(a), float(b)))
    return out


def main():
    ap = argparse.ArgumentParser(description="Vibe Vocal Processing — Studio DSP Pipeline")
    ap.add_argument("input", help="Input raw vocal audio file")
    ap.add_argument("-o", "--output", required=True, help="Output polished WAV path")
    ap.add_argument("--work-dir", default=None, help="Optional scratch directory for reports/montage/intermediates")
    ap.add_argument("--bpm", type=float, default=None, help="Track BPM (improves beat-grid splice detection)")
    ap.add_argument("--style", choices=list(STYLE_PRESETS.keys()), default="balanced", help="Vocal style preset")
    ap.add_argument("--denoise", choices=["on", "light", "off"], default="on", help="Open-area noise removal mode")
    ap.add_argument("--noise-regions", default=None, help="Optional open noise windows '14.2-15.3,16.3-17.9'")
    ap.add_argument("--repair-clicks", default="auto", help="'auto', 'off', or comma-separated timestamps in seconds (e.g. '88.0,112.5')")
    ap.add_argument("--breath-mode", choices=list(BREATH_MODES.keys()), default="hard",
                    help="Breath attenuation preset: off | light | medium | hard (~90%%) | full (complete removal)")
    ap.add_argument("--breath-db", type=float, default=None, help="Optional exact breath reduction in dB (overrides --breath-mode)")
    ap.add_argument("--breath-json", default=None, help="Optional pre-verified breaths JSON file")
    ap.add_argument("--breath-montage", action="store_true", help="Export breath_montage.mp3 to --work-dir for ear verification")
    ap.add_argument("--hpf-hz", type=float, default=None, help="Override voice-adaptive HPF cutoff (Hz)")
    ap.add_argument("--deess-hz", type=float, default=None, help="Override voice-adaptive de-esser center (Hz)")
    ap.add_argument("--sat-scale", type=float, default=1.0, help="Multiplier for saturation amount (0.0 = off, 1.0 = default, 1.5 = warmer)")
    ap.add_argument("--target-rms", type=float, default=None, help="Override active vocal RMS target (dBFS)")
    ap.add_argument("--ceiling-db", type=float, default=-1.0, help="True-peak safety ceiling (dBFS, default -1.0)")
    ap.add_argument("--trim-edges", action="store_true", help="Cleanly fade pre-take / post-take dead air clicks outside vocal span")
    ap.add_argument("--skip-polish", action="store_true", help="Run only Stage 1 (clicks + denoise) and Stage 2 (breaths)")
    args = ap.parse_args()

    src = os.path.abspath(args.input)
    out_path = os.path.abspath(args.output)
    work_dir = Path(args.work_dir) if args.work_dir else None
    if work_dir:
        work_dir.mkdir(parents=True, exist_ok=True)

    info = ffprobe_info(src)
    sr, orig_ch, codec = info["sample_rate"], info["channels"], info["codec_name"]
    X_in = load_audio_f64(src, orig_ch)
    n_samples = X_in.shape[0]

    # Detect dual-mono vs true stereo
    if orig_ch == 2:
        mid = 0.5 * (X_in[:, 0] + X_in[:, 1])
        side = 0.5 * (X_in[:, 0] - X_in[:, 1])
        mid_db = 20.0 * np.log10(np.sqrt(np.mean(mid ** 2)) + 1e-18)
        side_db = 20.0 * np.log10(np.sqrt(np.mean(side ** 2)) + 1e-18)
        is_dual_mono = (mid_db - side_db) > 30.0
    else:
        mid = X_in[:, 0]
        is_dual_mono = True

    X = mid[:, None].copy() if is_dual_mono else X_in.copy()
    print(f"Loaded {Path(src).name}: {sr} Hz, {orig_ch}ch ({'dual-mono' if is_dual_mono else 'true-stereo'}), {codec}, {n_samples/sr:.3f}s")

    # Remove DC offset
    X -= np.mean(X, axis=0, keepdims=True)

    # ------------------------------------------------------------------
    # Stage 1A: Click & Take-Splice Repair (before STFT denoise & dynamics!)
    # ------------------------------------------------------------------
    splice_samples = []
    if args.repair_clicks.lower() == "auto":
        splice_samples = detect_auto_splices(np.mean(X, axis=1), sr, bpm=args.bpm)
    elif args.repair_clicks.lower() != "off":
        mono_ref = np.mean(X, axis=1)
        d2 = np.abs(np.diff(mono_ref, n=2))
        for tok in args.repair_clicks.split(","):
            t_s = float(tok.strip())
            k0 = int(round(t_s * sr))
            lo, hi = max(10, k0 - int(0.15 * sr)), min(len(d2) - 10, k0 + int(0.15 * sr))
            idx = lo + int(np.argmax(d2[lo:hi])) + 1
            splice_samples.append(idx)

    if splice_samples:
        print(f"Stage 1A (Click/Splice Repair): repairing {len(splice_samples)} discontinuity point(s):")
        for c_idx in splice_samples:
            print(f"  -> t={c_idx/sr:.5f}s (sample {c_idx})")
            for ch_i in range(X.shape[1]):
                X[:, ch_i] = repair_single_splice(X[:, ch_i], c_idx, sr)
    else:
        print("Stage 1A (Click/Splice Repair): no splice clicks detected/requested.")

    # Voice-adaptive pitch & sibilance profiling
    auto_hpf_hz, auto_sib_hz = estimate_voice_adaptation(np.mean(X, axis=1), sr)
    preset = STYLE_PRESETS[args.style]
    hpf_denoise_hz = float(np.clip((args.hpf_hz if args.hpf_hz else auto_hpf_hz + preset["hpf_offset_hz"]), 60.0, 140.0))
    deess_hz = float(args.deess_hz if args.deess_hz else auto_sib_hz)
    print(f"Voice Calibration (style='{args.style}'): HPF={hpf_denoise_hz:.0f} Hz, De-Esser={deess_hz:.0f} Hz")

    # ------------------------------------------------------------------
    # Stage 1B: Sub-Rumble HPF + Open-Area MMSE-LSA Noise Removal
    # ------------------------------------------------------------------
    print(f"Stage 1B (Noise Removal: mode='{args.denoise}'): 4th-order HPF @ {hpf_denoise_hz:.0f} Hz + MMSE-LSA...")
    manual_noise = parse_noise_regions(args.noise_regions)
    for ch_i in range(X.shape[1]):
        X[:, ch_i] = butterworth_hpf_4th(X[:, ch_i], hpf_denoise_hz, sr)
        X[:, ch_i] = mmse_lsa_denoise(X[:, ch_i], sr, mode=args.denoise, manual_regions=manual_noise)

    # ------------------------------------------------------------------
    # Stage 2: Breath Detection & Configurable Reduction
    # ------------------------------------------------------------------
    if args.breath_json:
        breaths = json.loads(Path(args.breath_json).read_text())
        print(f"Stage 2 (Breaths): loaded {len(breaths)} breaths from {args.breath_json}")
    else:
        breaths = detect_breaths(np.mean(X, axis=1), sr)
        print(f"Stage 2 (Breaths): detected {len(breaths)} breaths | mode='{args.breath_mode}' ({BREATH_MODES[args.breath_mode]['desc']})")

    if work_dir:
        (work_dir / "detected_breaths.json").write_text(json.dumps(breaths, indent=2))
        if args.breath_montage and breaths:
            export_breath_montage(np.mean(X, axis=1), sr, breaths, work_dir / "breath_montage.mp3")
            print(f"  Saved verification montage: {work_dir / 'breath_montage.mp3'}")

    breath_env = build_breath_gain_env(n_samples, sr, breaths, args.breath_mode, override_db=args.breath_db)
    X *= breath_env[:, None]

    if args.skip_polish:
        X_out = np.column_stack([X[:, 0], X[:, 0]]) if (orig_ch == 2 and is_dual_mono) else X
        save_audio(out_path, X_out, sr, codec)
        print(f"Saved cleaned (Stage 1+2 only) vocal: {out_path}")
        return

    # ------------------------------------------------------------------
    # Stage 3: Studio Polish Chain (De-Mud -> Ride -> FET -> Opto -> Sat -> EQ -> De-Ess -> Limit)
    # ------------------------------------------------------------------
    print(f"Stage 3 (Studio Polish: style='{args.style}')...")
    # 3.1 De-Mud & De-Box EQ
    hpf2_hz = min(145.0, hpf_denoise_hz + 10.0)
    for ch_i in range(X.shape[1]):
        X[:, ch_i] = biquad_hpf(X[:, ch_i], hpf2_hz, 0.7071, sr)
        X[:, ch_i] = biquad_eq(X[:, ch_i], preset["demud_hz"], preset["demud_db"], preset["demud_q"], sr)
        X[:, ch_i] = biquad_eq(X[:, ch_i], preset["debox_hz"], preset["debox_db"], preset["debox_q"], sr)
    X = dynamic_eq_band_stereo(X, preset["dyn_mud_hz"], 1.2, thresh_db=-24.0, max_cut_db=preset["dyn_mud_max_db"], sr=sr)

    # 3.2 Normalize working gain to ~-19.5 dBFS active RMS before dynamics so thresholds work on ANY recording gain!
    mono_w = np.mean(X, axis=1)
    env_w = smooth_rms_env(mono_w, 40.0, 20.0, 120.0, sr)
    env_w_db = 20.0 * np.log10(env_w + 1e-12)
    p90_w = float(np.percentile(env_w_db[env_w_db > -65.0], 90)) if np.any(env_w_db > -65.0) else -20.0
    act_m = env_w_db > max(p90_w - 16.0, -45.0)
    cur_rms = float(20.0 * np.log10(np.sqrt(np.mean(mono_w[act_m] ** 2)) + 1e-12)) if np.any(act_m) else -20.0
    pre_trim_db = float(np.clip(-19.5 - cur_rms, -18.0, 24.0))
    X *= 10.0 ** (pre_trim_db / 20.0)
    print(f"  Input gain staging: active RMS {cur_rms:.2f} -> -19.50 dBFS (trim {pre_trim_db:+.2f} dB)")

    # 3.3 Smooth Active-Gated Vocal Rider
    rider_g = vocal_rider_gain(
        np.mean(X, axis=1), sr, target_db=-19.5,
        max_boost=preset["rider_boost_db"], max_cut=preset["rider_cut_db"], strength=preset["rider_strength"]
    )
    X *= rider_g[:, None]

    # 3.4 Dual-Stage Compression (FET -> Opto, stereo-linked)
    sc_fet = biquad_hpf(np.mean(X, axis=1), 130.0, 0.7071, sr)
    env_fet = smooth_peak_env(np.abs(sc_fet), preset["fet_att_ms"], preset["fet_rel_ms"], sr)
    gr_fet = soft_knee_gr_db(20.0 * np.log10(env_fet + 1e-12), preset["fet_thresh_db"], preset["fet_ratio"], 6.0)
    X *= (10.0 ** ((gr_fet + 2.5) / 20.0))[:, None]

    sc_opto = biquad_hpf(np.mean(X, axis=1), 120.0, 0.7071, sr)
    env_opto = 0.60 * smooth_rms_env(sc_opto, 15.0, preset["opto_att_ms"], 75.0, sr) + \
               0.40 * smooth_rms_env(sc_opto, 30.0, preset["opto_att_ms"] * 2.0, 360.0, sr)
    gr_opto = soft_knee_gr_db(20.0 * np.log10(env_opto + 1e-12), preset["opto_thresh_db"], preset["opto_ratio"], 8.0)
    X *= (10.0 ** ((gr_opto + 4.5) / 20.0))[:, None]
    print(f"  Compression GR: FET max={np.min(gr_fet):.2f} dB | Opto max={np.min(gr_opto):.2f} dB")

    # 3.5 4x Oversampled Subtle Analog Saturation
    t_mix = np.clip(preset["tube_mix"] * args.sat_scale, 0.0, 0.7)
    h_mix = np.clip(preset["presence_harm_mix"] * args.sat_scale, 0.0, 0.5)
    for ch_i in range(X.shape[1]):
        X[:, ch_i] = oversampled_saturation_1ch(
            X[:, ch_i], sr, preset["tube_drive"], t_mix, preset["presence_harm_drive"], h_mix, os_factor=4
        )

    # 3.6 Presence & Silky Air Finishing EQ
    for ch_i in range(X.shape[1]):
        X[:, ch_i] = biquad_eq(X[:, ch_i], preset["pres_hz"], preset["pres_db"], preset["pres_q"], sr)
        X[:, ch_i] = biquad_highshelf(X[:, ch_i], preset["air_hz"], preset["air_db"], 0.70, sr)

    # 3.7 Split-Band Studio De-Esser (tuned to singer's actual sibilance centroid!)
    sib_bands = np.column_stack([biquad_bandpass(X[:, c], deess_hz, 1.35, sr) for c in range(X.shape[1])])
    env_sib = smooth_peak_env(np.abs(np.mean(sib_bands, axis=1)), 1.5, 35.0, sr)
    gr_deess = np.maximum(-preset["deess_max_db"], soft_knee_gr_db(20.0 * np.log10(env_sib + 1e-12), preset["deess_thresh_db"], 4.0, 4.0))
    X = X - (1.0 - 10.0 ** (gr_deess / 20.0))[:, None] * sib_bands

    # 3.8 Gentle Open-Silence Floor Polish
    env_fl = smooth_rms_env(np.mean(X, axis=1), 40.0, 20.0, 160.0, sr)
    env_fl_db = 20.0 * np.log10(env_fl + 1e-12)
    exp_db = np.clip((env_fl_db - (-56.0)) * 0.8, -12.0, 0.0)
    X *= (10.0 ** (exp_db / 20.0))[:, None]

    # Optional clean fade outside vocal take start/end (removes recording start/stop clicks)
    if args.trim_edges:
        act_idx = np.where(env_fl_db > -36.0)[0]
        if len(act_idx) > 0:
            first_i = max(0, int(act_idx[0]) - int(0.35 * sr))
            last_i = min(n_samples, int(act_idx[-1]) + int(1.0 * sr))
            fade_l = int(0.25 * sr)
            if first_i > fade_l:
                X[: first_i - fade_l] = 0.0
                r_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_l) / fade_l))
                X[first_i - fade_l : first_i] *= r_in[:, None]
            if last_i + fade_l < n_samples:
                r_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_l) / fade_l))
                X[last_i : last_i + fade_l] *= r_out[:, None]
                X[last_i + fade_l :] = 0.0

    # 3.9 Final Studio Gain Staging & Lookahead True-Peak Limiter
    act_f = env_fl_db > -30.0
    target_rms = args.target_rms if args.target_rms is not None else preset["target_act_rms_db"]
    cur_f = float(20.0 * np.log10(np.sqrt(np.mean(np.mean(X[act_f], axis=1) ** 2)) + 1e-12)) if np.any(act_f) else target_rms
    X *= 10.0 ** ((target_rms - cur_f) / 20.0)
    X = lookahead_limiter_stereo(X, ceiling_db=args.ceiling_db, lookahead_ms=2.0, rel_ms=55.0, sr=sr)

    # Restore exact channel layout & write output
    X_out = np.column_stack([X[:, 0], X[:, 0]]) if (orig_ch == 2 and is_dual_mono) else X
    save_audio(out_path, X_out, sr, codec)
    pk_final = 20.0 * np.log10(np.max(np.abs(X_out)) + 1e-12)
    print(f"Done! Saved: {out_path} ({X_out.shape[0]} samples, peak={pk_final:.2f} dBFS)")


if __name__ == "__main__":
    main()
