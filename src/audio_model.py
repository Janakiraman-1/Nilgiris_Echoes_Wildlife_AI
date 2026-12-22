"""Bioacoustic feature extraction, noise separation, and spectrogram generation.

100% offline-ready using SciPy/NumPy DSP (MFCC, delta-MFCC, spectral flatness,
spectral contrast, harmonic-to-noise ratio, and bandpass energy ratios), with an
optional hook for external .onnx / .tflite audio embedding models.
"""

from __future__ import annotations

import logging
import subprocess
import uuid
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, resample_poly, spectrogram

from src.config import AUDIO_SAMPLE_RATE, OUTPUTS_DIR
from src.metric_head import predict_probs_with_bundle

logger = logging.getLogger(__name__)

_EXTERNAL_AUDIO_EMBEDDER: Optional[Callable[[np.ndarray, int], np.ndarray]] = None


def register_external_audio_model(model_path: str | Path) -> bool:
    """Optional hook to attach a local .onnx or .tflite audio embedding model."""
    global _EXTERNAL_AUDIO_EMBEDDER
    path = Path(model_path)
    if not path.exists():
        logger.warning("External audio model not found: %s", path)
        return False

    suffix = path.suffix.lower()
    if suffix == ".onnx":
        try:
            import onnxruntime as ort  # type: ignore

            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name

            def _onnx_embed(wave: np.ndarray, sr: int) -> np.ndarray:
                x = wave.astype(np.float32)[None, :]
                out = session.run(None, {input_name: x})[0]
                vec = np.asarray(out, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(vec)) + 1e-8
                return vec / norm

            _EXTERNAL_AUDIO_EMBEDDER = _onnx_embed
            logger.info("Registered ONNX audio model from %s", path)
            return True
        except Exception as exc:
            logger.warning("Could not load ONNX audio model (%s): %s", path, exc)
            return False

    logger.info("Unsupported external audio model suffix %s; using SciPy DSP", suffix)
    return False


def load_wav_audio(
    audio_path: str | Path, target_sr: int = AUDIO_SAMPLE_RATE
) -> Tuple[np.ndarray, int]:
    """Load .wav, .m4a, .mp3, .flac, or .ogg audio into normalized float32 mono waveform."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    suffix = path.suffix.lower()
    wave: Optional[np.ndarray] = None
    sr: int = target_sr

    if suffix == ".wav":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sr_raw, data = wavfile.read(str(path))
            arr = np.asarray(data)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            if np.issubdtype(arr.dtype, np.integer):
                info = np.iinfo(arr.dtype)
                scale = max(abs(info.min), abs(info.max))
                wave = arr.astype(np.float32) / float(scale)
            else:
                wave = arr.astype(np.float32)
            sr = int(sr_raw)
        except Exception:
            wave = None

    if wave is None and suffix in {".wav", ".flac", ".ogg"}:
        try:
            import soundfile as sf

            data, sr_raw = sf.read(str(path), dtype="float32")
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            wave = arr
            sr = int(sr_raw)
        except Exception:
            wave = None

    if wave is None:
        # Universal decoder via imageio-ffmpeg (handles .m4a, 24-bit wav, mp3, aac, etc.)
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "pipe:1",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        wave = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        sr = int(target_sr)

    wave = np.nan_to_num(wave, nan=0.0, posinf=0.0, neginf=0.0)
    if sr != target_sr and len(wave) > 0:
        from math import gcd

        g = gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        wave = resample_poly(wave, up, down).astype(np.float32)
        sr = target_sr

    # Trim or pad very short clips to at least 0.5s
    min_len = int(0.5 * target_sr)
    if len(wave) < min_len:
        wave = np.pad(wave, (0, min_len - len(wave)))

    return wave, int(sr)


def _bandpass_filter(
    wave: np.ndarray, sr: int, low_hz: float = 50.0, high_hz: float = 7500.0
) -> np.ndarray:
    """Apply a gentle 4th-order Butterworth bandpass filter."""
    nyq = 0.5 * sr
    low = max(1e-4, min(0.95, low_hz / nyq))
    high = max(low + 1e-3, min(0.99, high_hz / nyq))
    b, a = butter(4, [low, high], btype="band")
    return filtfilt(b, a, wave).astype(np.float32)


def _mel_filterbank(
    sr: int, n_fft: int, n_mels: int = 32, fmin: float = 50.0, fmax: float = 7800.0
) -> np.ndarray:
    """Construct a triangular Mel filterbank matrix [n_mels, n_fft // 2 + 1]."""
    def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
        return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)

    fmax = min(fmax, 0.5 * sr)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        f_left = max(0, min(n_freqs - 1, f_left))
        f_center = max(f_left + 1, min(n_freqs - 1, f_center))
        f_right = max(f_center + 1, min(n_freqs, f_right))
        for k in range(f_left, f_center):
            fb[m - 1, k] = (k - f_left) / max(1, (f_center - f_left))
        for k in range(f_center, f_right):
            fb[m - 1, k] = (f_right - k) / max(1, (f_right - f_center))
    return fb


def _compute_frames(wave: np.ndarray, frame_len: int = 512, hop: int = 160) -> np.ndarray:
    """Slice 1D waveform into Hann-windowed overlapping frames."""
    if len(wave) < frame_len:
        wave = np.pad(wave, (0, frame_len - len(wave)))
    n_frames = 1 + (len(wave) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = wave[idx]
    window = np.hanning(frame_len).astype(np.float32)
    return frames * window[None, :]


def _compute_hnr(frames: np.ndarray, sr: int) -> Tuple[float, float]:
    """Estimate autocorrelation-based harmonic-to-noise ratio across active frames."""
    min_lag = max(4, int(sr / 2800.0))
    max_lag = min(frames.shape[1] - 2, int(sr / 65.0))
    if max_lag <= min_lag:
        return 0.0, 0.0

    energies = np.sum(frames ** 2, axis=1)
    thresh = np.percentile(energies, 40) if len(energies) > 0 else 0.0
    hnrs = []
    for i, frame in enumerate(frames):
        if energies[i] <= max(1e-9, thresh):
            continue
        ac = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
        r0 = float(ac[0]) + 1e-9
        peak = float(np.max(ac[min_lag:max_lag]))
        ratio = max(0.0, min(0.999, peak / r0))
        hnrs.append(ratio)

    if not hnrs:
        return 0.0, 0.0
    arr = np.asarray(hnrs, dtype=np.float32)
    return float(np.mean(arr)), float(np.percentile(arr, 90))


def extract_acoustic_features(
    wave: np.ndarray, sr: int = AUDIO_SAMPLE_RATE
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract deterministic 96-dim bioacoustic embedding + interpretable DSP metrics."""
    raw_rms = float(np.sqrt(np.mean(wave ** 2))) + 1e-9
    peak_amp = float(np.max(np.abs(wave))) if len(wave) > 0 else 0.0

    # Handle near-silence cleanly
    if raw_rms < 1e-5:
        zero_vec = np.zeros(112, dtype=np.float32)
        metrics = {
            "rms": raw_rms,
            "peak_amp": peak_amp,
            "spectral_flatness": 1.0,
            "hnr_mean": 0.0,
            "hnr_p90": 0.0,
            "crest_factor": 1.0,
            "flux_mean": 0.0,
            "centroid_hz": 0.0,
            "active_ratio": 0.0,
            "bio_band_ratio": 0.0,
            "snr_db": 0.0,
            "heuristic_bio_score": 0.02,
            "is_silent": 1.0,
        }
        return zero_vec, metrics

    # For long GBIF field recordings (>5.5s), focus spectral analysis on the highest-energy 5s window
    # matching ESC-10 duration so silent field pauses don't dilute active animal calls.
    if len(wave) > int(5.5 * sr):
        win_len = int(5.0 * sr)
        hop_w = int(0.5 * sr)
        best_start = 0
        best_e = -1.0
        for st in range(0, len(wave) - win_len + 1, hop_w):
            e = float(np.mean(wave[st : st + win_len] ** 2))
            if e > best_e:
                best_e = e
                best_start = st
        wave_active = wave[best_start : best_start + win_len]
    else:
        wave_active = wave

    # Normalize amplitude for scale-invariant timbre/spectral analysis
    norm_wave = wave_active / (np.max(np.abs(wave_active)) + 1e-6)
    filtered = _bandpass_filter(norm_wave, sr)
    pre_emph = np.append(filtered[0], filtered[1:] - 0.95 * filtered[:-1])

    n_fft = 512
    hop = 160
    frames = _compute_frames(pre_emph, frame_len=n_fft, hop=hop)
    raw_frames = _compute_frames(filtered, frame_len=n_fft, hop=hop)

    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1))
    power = (spec ** 2) + 1e-9
    raw_power = (np.abs(np.fft.rfft(raw_frames, n=n_fft, axis=1)) ** 2) + 1e-9
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # 1. Mel-Frequency Cepstral Coefficients (20 MFCCs + 12 deltas) + PCEN (8 dims) -> 72 dims
    mel_fb = _mel_filterbank(sr, n_fft=n_fft, n_mels=32)
    mel_pow = np.matmul(power, mel_fb.T) + 1e-6
    mel_spec = np.log(mel_pow)

    # Per-Channel Energy Normalization (PCEN) to suppress stationary rain/wind hiss
    s_ema = np.zeros_like(mel_pow)
    s_ema[0] = mel_pow[0]
    alpha_pcen = 0.08
    for t_i in range(1, len(mel_pow)):
        s_ema[t_i] = (1.0 - alpha_pcen) * s_ema[t_i - 1] + alpha_pcen * mel_pow[t_i]
    pcen_spec = (mel_pow / ((1e-4 + s_ema) ** 0.8) + 2.0) ** 0.5 - (2.0 ** 0.5)
    pcen_8 = np.array([float(np.mean(pcen_spec[:, j * 4 : (j + 1) * 4])) for j in range(8)], dtype=np.float32)
    pcen_8_std = np.array([float(np.std(pcen_spec[:, j * 4 : (j + 1) * 4])) for j in range(8)], dtype=np.float32)
    pcen_feats = np.concatenate([pcen_8[:4], pcen_8_std[:4]]).astype(np.float32)  # 8 dims
    mfcc = dct(mel_spec, type=2, axis=1, norm="ortho")[:, :20]
    mfcc_mean = np.mean(mfcc, axis=0)
    mfcc_std = np.std(mfcc, axis=0)

    if len(mfcc) >= 3:
        delta = np.diff(mfcc[:, :12], axis=0, prepend=mfcc[:1, :12])
    else:
        delta = np.zeros((len(mfcc), 12), dtype=np.float32)
    delta_mean = np.mean(delta, axis=0)
    delta_std = np.std(delta, axis=0)

    # 2. Spectral descriptors -> 16 dims
    mag_sum = np.sum(spec, axis=1) + 1e-9
    centroid = np.sum(spec * freqs[None, :], axis=1) / mag_sum
    bandwidth = np.sqrt(
        np.sum(spec * ((freqs[None, :] - centroid[:, None]) ** 2), axis=1) / mag_sum
    )
    cum_power = np.cumsum(power, axis=1)
    total_power = cum_power[:, -1:] + 1e-9
    rolloff_idx = np.argmax(cum_power >= 0.85 * total_power, axis=1)
    rolloff = freqs[rolloff_idx]

    # Wiener entropy / spectral flatness (close to 1 = white noise, close to 0 = harmonic bio-call)
    log_pow = np.log(raw_power + 1e-10)
    flatness = np.exp(np.mean(log_pow, axis=1)) / (np.mean(raw_power, axis=1) + 1e-10)

    # Spectral flux
    spec_norm = spec / mag_sum[:, None]
    flux = np.sqrt(np.sum(np.diff(spec_norm, axis=0, prepend=spec_norm[:1]) ** 2, axis=1))

    # Zero-crossing rate
    signs = np.signbit(raw_frames)
    zcr = np.mean(np.abs(np.diff(signs.astype(np.float32), axis=1)), axis=1)

    # Spectral contrast across 7 frequency bands -> 7 dims
    band_edges = [50, 180, 420, 950, 1800, 3200, 5200, 7800]
    contrasts = []
    for b0, b1 in zip(band_edges[:-1], band_edges[1:]):
        mask = (freqs >= b0) & (freqs < b1)
        if not np.any(mask):
            contrasts.append(0.0)
            continue
        band_vals = np.log10(raw_power[:, mask] + 1e-9)
        hi = np.percentile(band_vals, 90, axis=1)
        lo = np.percentile(band_vals, 15, axis=1)
        contrasts.append(float(np.mean(hi - lo)))

    # Harmonic-to-Percussive Energy Ratio proxy (temporal median vs frequency median on log-power)
    from scipy.ndimage import median_filter
    log_sp = np.log10(raw_power + 1e-9)
    h_filt = median_filter(log_sp, size=(9, 1)) if log_sp.shape[0] >= 9 else log_sp
    p_filt = median_filter(log_sp, size=(1, 9)) if log_sp.shape[1] >= 9 else log_sp
    h_energy = float(np.mean(10.0 ** np.clip(h_filt, -9, 3)))
    p_energy = float(np.mean(10.0 ** np.clip(p_filt, -9, 3)))
    hp_ratio = float(h_energy / (h_energy + p_energy + 1e-9))

    # 3. Energy bands & temporal structure -> 10 dims
    frame_rms = np.sqrt(np.mean(raw_frames ** 2, axis=1)) + 1e-9
    med_rms = float(np.median(frame_rms)) + 1e-9
    crest_factor = float(np.percentile(frame_rms, 95) / med_rms)
    active_ratio = float(np.mean(frame_rms > 1.8 * med_rms))

    total_raw_pow = np.sum(raw_power) + 1e-9
    band_ratios = []
    for b0, b1 in [(50, 300), (300, 1000), (1000, 2800), (2800, 7500)]:
        mask = (freqs >= b0) & (freqs < b1)
        band_ratios.append(float(np.sum(raw_power[:, mask]) / total_raw_pow))

    bio_band_ratio = band_ratios[0] + band_ratios[1] + band_ratios[2]
    hnr_mean, hnr_p90 = _compute_hnr(raw_frames, sr)

    snr_db = float(
        20.0 * np.log10((np.percentile(frame_rms, 95) + 1e-6) / (np.percentile(frame_rms, 15) + 1e-6))
    )

    # Assemble deterministic 96-dim feature vector
    scalars = np.array(
        [
            float(np.mean(centroid)) / 4000.0,
            float(np.std(centroid)) / 2000.0,
            float(np.mean(bandwidth)) / 3000.0,
            float(np.std(bandwidth)) / 1500.0,
            float(np.mean(rolloff)) / 6000.0,
            float(np.std(rolloff)) / 2000.0,
            float(np.mean(flatness)),
            float(np.std(flatness)),
            float(np.mean(flux)) * 10.0,
            float(np.std(flux)) * 10.0,
            float(np.mean(zcr)) * 5.0,
            float(np.std(zcr)) * 5.0,
            min(5.0, crest_factor) / 5.0,
            active_ratio,
            hnr_mean,
            hnr_p90,
            hp_ratio,
            *contrasts,       # 7 dims
            *band_ratios,     # 4 dims
            float(np.mean(frame_rms)),
            float(np.std(frame_rms)),
            min(40.0, max(0.0, snr_db)) / 40.0,
            bio_band_ratio,
            float(np.percentile(flatness, 15)),
            float(np.percentile(flux, 90)) * 10.0,
            float(np.mean(pcen_8)),
            float(np.max(pcen_8)),
            float(np.mean(pcen_8_std)),
            float(np.max(pcen_8_std)),
            float(np.percentile(pcen_spec, 90)),
            float(np.percentile(pcen_spec, 10)),
        ],
        dtype=np.float32,
    )  # 40 dims

    # Combine: 20 + 20 + 12 + 12 + 40 + 8 = 112 dims
    raw_feat = np.concatenate(
        [mfcc_mean / 25.0, mfcc_std / 15.0, delta_mean / 8.0, delta_std / 8.0, scalars, pcen_feats]
    ).astype(np.float32)

    if _EXTERNAL_AUDIO_EMBEDDER is not None:
        try:
            ext_vec = _EXTERNAL_AUDIO_EMBEDDER(filtered, sr)
            raw_feat = np.concatenate([raw_feat, ext_vec]).astype(np.float32)
        except Exception as exc:
            logger.warning("External audio embedder failed; using DSP features: %s", exc)

    raw_feat = np.nan_to_num(raw_feat, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(raw_feat)) + 1e-8
    emb = (raw_feat / norm).astype(np.float32)

    # Interpretable bio-signal vs environmental noise heuristic prior
    flatness_p15 = float(np.percentile(flatness, 15))
    flatness_mean = float(np.mean(flatness))
    mean_contrast = float(np.mean(contrasts))
    flux_p90 = float(np.percentile(flux, 90))

    harmonic_term = min(1.0, max(0.0, (hnr_p90 - 0.18) / 0.50))
    tonality_term = min(1.0, max(0.0, (0.42 - flatness_p15) / 0.36))
    contrast_term = min(1.0, max(0.0, (mean_contrast - 1.1) / 2.2))
    modulation_term = min(1.0, max(0.0, (crest_factor - 1.15) / 2.0 + (flux_p90 - 0.04) / 0.18)) * 0.5
    heuristic_bio = float(
        np.clip(
            0.34 * harmonic_term
            + 0.30 * tonality_term
            + 0.22 * contrast_term
            + 0.14 * modulation_term,
            0.0,
            1.0,
        )
    )

    metrics = {
        "rms": raw_rms,
        "peak_amp": peak_amp,
        "spectral_flatness": flatness_mean,
        "spectral_flatness_p15": flatness_p15,
        "hnr_mean": hnr_mean,
        "hnr_p90": hnr_p90,
        "crest_factor": crest_factor,
        "flux_mean": float(np.mean(flux)),
        "mean_contrast": mean_contrast,
        "centroid_hz": float(np.mean(centroid)),
        "active_ratio": active_ratio,
        "bio_band_ratio": bio_band_ratio,
        "snr_db": snr_db,
        "heuristic_bio_score": heuristic_bio,
        "is_silent": 0.0,
    }
    return emb, metrics


def render_spectrogram_png(
    wave: np.ndarray,
    sr: int,
    out_path: str | Path,
    title: str = "Bioacoustic Spectrogram",
) -> Path:
    """Render and save a clean dark-mode spectrogram PNG using SciPy + Matplotlib."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    f, t, sxx = spectrogram(wave, fs=sr, nperseg=512, noverlap=384, scaling="density")
    sxx_db = 10.0 * np.log10(sxx + 1e-10)
    vmax = float(np.percentile(sxx_db, 99.5)) if sxx_db.size else 0.0
    vmin = max(vmax - 70.0, float(np.percentile(sxx_db, 5))) if sxx_db.size else -80.0

    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=130)
    fig.patch.set_facecolor("#0b1512")
    ax.set_facecolor("#0b1512")
    mesh = ax.pcolormesh(t, f / 1000.0, sxx_db, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax)
    ax.set_ylim(0, min(8.0, sr / 2000.0))
    ax.set_xlabel("Time (s)", color="#c7ddd3", fontsize=9)
    ax.set_ylabel("Frequency (kHz)", color="#c7ddd3", fontsize=9)
    ax.set_title(title, color="#e8f5ef", fontsize=10, pad=8)
    ax.tick_params(colors="#9bb8ab", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#264439")

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Power (dB)", color="#c7ddd3", fontsize=8)
    cbar.ax.tick_params(colors="#9bb8ab", labelsize=7)

    fig.tight_layout()
    fig.savefig(str(out), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


class AudioAnalyzer:
    """Bioacoustic analyzer wrapping DSP features, spectrogram output, and trained head."""

    def __init__(self, model_bundle: Optional[Dict[str, Any]] = None) -> None:
        self.bundle = model_bundle or {}

    def analyze(
        self,
        audio_path: Optional[str | Path],
        observation_id: Optional[str] = None,
        save_spectrogram: bool = True,
    ) -> Dict[str, Any]:
        """Analyze an audio clip and return embedding, bio/noise scores, and species probs."""
        obs_id = observation_id or uuid.uuid4().hex[:10]
        if not audio_path or not Path(audio_path).exists():
            return {
                "available": False,
                "reason": "missing_audio",
                "embedding": np.zeros(112, dtype=np.float32),
                "bio_signal_score": 0.0,
                "env_noise_score": 0.0,
                "species_probs": {},
                "top_species": None,
                "confidence": 0.0,
                "entropy": 1.0,
                "metrics": {},
                "spectrogram_path": None,
                "spectrogram_url": None,
            }

        wave, sr = load_wav_audio(audio_path)
        # Multi-window peak-energy pooling: score overlapping windows and aggregate top-3 bio-energy windows
        win_len = int(5.0 * sr)
        windows: List[np.ndarray] = [wave]
        if len(wave) > int(5.5 * sr):
            hop = int(2.5 * sr)
            candidates: List[np.ndarray] = []
            for start in range(0, max(1, len(wave) - win_len + 1), hop):
                candidates.append(wave[start : start + win_len])
            if len(wave) % hop != 0 and len(wave) >= win_len:
                candidates.append(wave[-win_len:])
            if candidates:
                windows = candidates
        elif len(wave) >= int(2.5 * sr):
            sub_len = int(0.65 * len(wave))
            windows = [wave, wave[:sub_len], wave[-sub_len:]]

        win_results: List[Tuple[np.ndarray, Dict[str, float], float]] = []
        for w_seg in windows:
            w_emb, w_met = extract_acoustic_features(w_seg, sr)
            w_energy = float(w_met.get("rms", 0.0)) * (0.4 + 0.6 * float(w_met.get("heuristic_bio_score", 0.0)))
            win_results.append((w_emb, w_met, w_energy))

        # Keep full-clip metrics as base, aggregate top-3 highest-energy windows
        emb_full, metrics = win_results[0][0], win_results[0][1]
        if len(win_results) > 1:
            top_k = sorted(win_results, key=lambda x: x[2], reverse=True)[:3]
            w_weights = np.array([max(1e-4, item[2] + 0.05) for item in top_k], dtype=np.float32)
            w_weights /= float(np.sum(w_weights))
            emb = np.sum([item[0] * wt for item, wt in zip(top_k, w_weights)], axis=0).astype(np.float32)
            emb /= float(np.linalg.norm(emb)) + 1e-8
            metrics = dict(metrics)
            metrics["heuristic_bio_score"] = float(
                np.clip(
                    0.5 * metrics["heuristic_bio_score"]
                    + 0.5 * max(float(item[1]["heuristic_bio_score"]) for item in top_k),
                    0.0,
                    1.0,
                )
            )
        else:
            emb = emb_full
            top_k = win_results

        spec_path = None
        spec_url = None
        if save_spectrogram:
            spec_file = OUTPUTS_DIR / f"spec_{obs_id}.png"
            render_spectrogram_png(wave, sr, spec_file, title=f"Spectrogram ({Path(audio_path).name})")
            spec_path = str(spec_file)
            spec_url = f"/outputs/{spec_file.name}"

        bio_score = metrics["heuristic_bio_score"]
        probs: Dict[str, float] = {}
        top_species: Optional[str] = None
        confidence = 0.0
        entropy = 1.0

        # Apply trained audio classifier and learned bio-vs-noise gate if loaded
        if self.bundle:
            scaler = self.bundle.get("scaler")
            x = emb.reshape(1, -1)
            x_scaled = scaler.transform(x) if scaler is not None else x

            noise_clf = self.bundle.get("noise_clf")
            if noise_clf is not None:
                p_bio_learned = float(noise_clf.predict_proba(x_scaled)[0, 1])
                # Blend learned detector with physical harmonicity/tonality prior
                bio_score = float(np.clip(0.65 * p_bio_learned + 0.35 * metrics["heuristic_bio_score"], 0.0, 1.0))

            if metrics.get("is_silent", 0.0) > 0.5:
                bio_score = 0.02

            species_clf = self.bundle.get("species_clf")
            classes = self.bundle.get("classes", [])
            if (species_clf is not None or self.bundle.get("metric_state")) and len(classes) > 0:
                p_vec = predict_probs_with_bundle(self.bundle, emb.reshape(1, -1))[0]
                probs = {str(c): float(p) for c, p in zip(classes, p_vec)}
                best_idx = int(np.argmax(p_vec))
                top_species = str(classes[best_idx])
                confidence = float(p_vec[best_idx])
                entropy = float(-np.sum(p_vec * np.log(p_vec)) / np.log(max(2, len(classes))))

        env_noise_score = float(np.clip(1.0 - bio_score, 0.0, 1.0))

        return {
            "available": True,
            "reason": "ok" if metrics.get("is_silent", 0.0) < 0.5 else "silent_audio",
            "embedding": emb,
            "bio_signal_score": round(bio_score, 4),
            "env_noise_score": round(env_noise_score, 4),
            "species_probs": probs,
            "top_species": top_species,
            "confidence": round(confidence, 4),
            "entropy": round(entropy, 4),
            "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
            "spectrogram_path": spec_path,
            "spectrogram_url": spec_url,
        }
