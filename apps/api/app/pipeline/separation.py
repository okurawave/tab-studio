from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.domain.models import GuitarStyleHint
from app.pipeline.dsp import (
    TARGET_SAMPLE_RATE,
    band_energy_ratio,
    bandpass_filter,
    get_torch_device,
    hpss_separate,
    load_audio,
    resample_audio,
    save_wav,
    to_mono,
    to_stereo,
)


AUX_SAMPLE_RATE = 22050
ENVELOPE_HOP_SEC = 0.050
ENVELOPE_WIN_SEC = 0.050


@dataclass
class SeparationResult:
    mix_classification: str  # "band_mix" | "solo_guitar"
    separation_engine: str
    device_used: str
    guitar_path: Path
    backing_path: Path
    warnings: list[str] = field(default_factory=list)
    bass_path: Path | None = None
    lead_aux_path: Path | None = None
    stem_envelopes_path: Path | None = None


def list_available_separators() -> list[dict[str, object]]:
    """Report available stem separation engines for `/api/models`."""
    device, _ = get_torch_device()
    has_demucs = importlib.util.find_spec("demucs") is not None and importlib.util.find_spec("torch") is not None
    return [
        {
            "id": "htdemucs_6s",
            "name": "Demucs htdemucs_6s (6-stem Guitar)",
            "available": has_demucs,
            "device": device if has_demucs else "cpu",
        },
        {
            "id": "dsp_hpss_midside",
            "name": "DSP HPSS + Guitar Bandpass Fallback",
            "available": True,
            "device": "cpu",
        },
        {
            "id": "bypass_solo",
            "name": "Solo Guitar Direct Bypass",
            "available": True,
            "device": "cpu",
        },
    ]


def classify_mix(
    audio: np.ndarray,
    sr: int,
    style_hint: GuitarStyleHint = GuitarStyleHint.AUTO,
) -> tuple[str, dict[str, float]]:
    """Classify audio as 'band_mix' vs 'solo_guitar' using HPSS percussive + sub-bass (<85Hz) ratios."""
    mono = to_mono(audio)
    # Analyze up to 30 seconds from the middle for speed and stability
    max_samples = min(len(mono), 30 * sr)
    start = max(0, (len(mono) - max_samples) // 2)
    excerpt = mono[start : start + max_samples]

    harm, perc = hpss_separate(excerpt, sr, n_fft=2048, hop_length=512, kernel_size=17)
    harm_e = float(np.mean(harm**2)) + 1e-12
    perc_e = float(np.mean(perc**2))
    perc_ratio = perc_e / (harm_e + perc_e)
    sub_bass_ratio = band_energy_ratio(excerpt, sr, low_hz=20.0, high_hz=85.0)
    metrics = {
        "percussive_ratio": round(perc_ratio, 4),
        "sub_bass_ratio": round(sub_bass_ratio, 4),
    }

    if style_hint == GuitarStyleHint.SOLO_GUITAR:
        return "solo_guitar", metrics
    if style_hint in (GuitarStyleHint.ELECTRIC_BAND, GuitarStyleHint.ACOUSTIC_BAND):
        return "band_mix", metrics

    # Auto classification:
    # Solo guitar (standard tuning E2 = 82.4Hz) has minimal sub-85Hz energy (<1%) and low percussive ratio (~1-3%).
    # Full bands with kick/bass/drums exhibit clear sub-bass energy (>=3%) and/or percussive transients.
    is_band = (
        (sub_bass_ratio >= 0.030)
        or (perc_ratio >= 0.12)
        or (sub_bass_ratio >= 0.020 and perc_ratio >= 0.04)
    )
    return ("band_mix" if is_band else "solo_guitar"), metrics


def _frame_rms_envelope(
    mono: np.ndarray,
    sr: int,
    hop_sec: float = ENVELOPE_HOP_SEC,
    win_sec: float = ENVELOPE_WIN_SEC,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1D float32 frame-center timestamps and RMS envelope at `hop_sec` spacing."""
    arr = np.asarray(mono, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0 or sr <= 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    hop = max(1, int(round(hop_sec * sr)))
    win = max(1, int(round(win_sec * sr)))
    n_frames = max(1, int(np.ceil(n / hop)))
    pad_len = max(0, (n_frames - 1) * hop + win - n)
    if pad_len > 0:
        arr = np.pad(arr, (0, pad_len), mode="constant")

    csum = np.empty(arr.size + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(arr * arr, out=csum[1:])

    starts = np.arange(n_frames, dtype=np.int64) * hop
    ends = starts + win
    rms = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / float(win)))
    times = (starts + 0.5 * win) / float(sr)
    return times.astype(np.float32), rms.astype(np.float32)


def _match_length_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.size == target_len:
        return arr
    if arr.size > target_len:
        return arr[:target_len]
    return np.pad(arr, (0, target_len - arr.size), mode="constant")


def _extract_demucs_aux_artifacts(
    stems_mono: dict[str, np.ndarray],
    sr: int,
    out_dir: Path,
) -> tuple[Path, Path, Path]:
    """Write `bass_aux.wav`, `stem_envelopes.npz`, and soft-gated `guitar_lead_aux.wav`."""
    ref_len = max((s.size for s in stems_mono.values()), default=0)
    zero_ref = np.zeros(ref_len, dtype=np.float32)

    guitar_m = _match_length_1d(stems_mono.get("guitar", zero_ref), ref_len)
    piano_m = _match_length_1d(stems_mono.get("piano", zero_ref), ref_len)
    other_m = _match_length_1d(stems_mono.get("other", zero_ref), ref_len)
    vocals_m = _match_length_1d(stems_mono.get("vocals", zero_ref), ref_len)
    bass_m = _match_length_1d(stems_mono.get("bass", zero_ref), ref_len)

    # 1. Save 22.05kHz mono bass_aux.wav for Stage 3 bass-F0 root estimation
    bass_22k = resample_audio(bass_m, sr, AUX_SAMPLE_RATE).astype(np.float32)
    bass_path = save_wav(out_dir / "bass_aux.wav", bass_22k, sample_rate=AUX_SAMPLE_RATE)

    # 2. Compute 50ms RMS envelopes for all relevant stems + 250..4200Hz mid-hi bands
    guitar_mid_hi_sig = bandpass_filter(guitar_m, sr, low_hz=250.0, high_hz=4200.0, order=4)
    other_mid_hi_sig = bandpass_filter(other_m, sr, low_hz=250.0, high_hz=4200.0, order=4)

    times, guitar_env = _frame_rms_envelope(guitar_m, sr)
    _, piano_env = _frame_rms_envelope(piano_m, sr)
    _, other_env = _frame_rms_envelope(other_m, sr)
    _, vocals_env = _frame_rms_envelope(vocals_m, sr)
    _, bass_env = _frame_rms_envelope(bass_m, sr)
    _, guitar_mid_hi_env = _frame_rms_envelope(guitar_mid_hi_sig, sr)
    _, other_mid_hi_env = _frame_rms_envelope(other_mid_hi_sig, sr)

    envelopes_path = out_dir / "stem_envelopes.npz"
    np.savez_compressed(
        str(envelopes_path),
        times=times,
        guitar=guitar_env,
        piano=piano_env,
        other=other_env,
        vocals=vocals_env,
        bass=bass_env,
        guitar_mid_hi=guitar_mid_hi_env,
        other_mid_hi=other_mid_hi_env,
    )

    # 3. Construct soft-gated 22.05kHz mono guitar_lead_aux.wav from `other` stem (220..4200Hz)
    #    Only opens when `other` has strong harmonic prominence AND piano & vocals are quiet.
    other_22k = resample_audio(other_m, sr, AUX_SAMPLE_RATE).astype(np.float32)
    other_bp = bandpass_filter(other_22k, AUX_SAMPLE_RATE, low_hz=220.0, high_hz=4200.0, order=4)
    if other_bp.size >= 256 and times.size > 0:
        other_harm, other_perc = hpss_separate(
            other_bp,
            AUX_SAMPLE_RATE,
            n_fft=1024,
            hop_length=256,
            kernel_size=13,
        )
        _, harm_env = _frame_rms_envelope(other_harm, AUX_SAMPLE_RATE)
        _, perc_env = _frame_rms_envelope(other_perc, AUX_SAMPLE_RATE)

        n_env = times.size
        harm_env = _match_length_1d(harm_env, n_env)
        perc_env = _match_length_1d(perc_env, n_env)

        eps = 1e-7
        harm_ratio = harm_env / (harm_env + perc_env + eps)
        harm_gate = np.clip((harm_ratio - 0.45) / 0.25, 0.0, 1.0)

        # Energy floor relative to overall guitar/other mid-hi activity
        guitar_ref = float(np.percentile(guitar_mid_hi_env, 90)) if guitar_mid_hi_env.size else 0.0
        energy_floor = max(0.008, 0.12 * guitar_ref)
        energy_gate = np.clip((other_mid_hi_env - energy_floor) / max(0.010, energy_floor), 0.0, 1.0)

        # Reject frames where piano or vocals compete with `other_mid_hi`
        piano_snr = other_mid_hi_env / (piano_env + eps)
        vocal_snr = other_mid_hi_env / (vocals_env + eps)
        combined_snr = other_mid_hi_env / (piano_env + vocals_env + eps)
        quiet_gate = (
            np.clip((piano_snr - 1.5) / 1.5, 0.0, 1.0)
            * np.clip((vocal_snr - 1.5) / 1.5, 0.0, 1.0)
            * np.clip((combined_snr - 1.2) / 1.5, 0.0, 1.0)
        )

        frame_gate = (harm_gate * energy_gate * quiet_gate).astype(np.float32)
        if frame_gate.size >= 3:
            frame_gate = np.convolve(frame_gate, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")

        sample_times = np.arange(other_bp.size, dtype=np.float32) / float(AUX_SAMPLE_RATE)
        sample_gate = np.interp(sample_times, times, frame_gate).astype(np.float32)
        lead_aux = (other_bp * sample_gate).astype(np.float32)
    else:
        lead_aux = np.zeros_like(other_bp, dtype=np.float32)

    lead_aux_path = save_wav(out_dir / "guitar_lead_aux.wav", lead_aux, sample_rate=AUX_SAMPLE_RATE)
    return bass_path, lead_aux_path, envelopes_path


def _separate_with_demucs_6s(
    stereo: np.ndarray,
    sr: int,
    prefer_gpu: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray], str]:
    """Run Demucs `htdemucs_6s` safely chunked for 8GB VRAM GPUs (single GPU pass for all 6 stems)."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device_str = "cuda:0" if (prefer_gpu and torch.cuda.is_available()) else "cpu"
    device = torch.device(device_str)

    model = get_model("htdemucs_6s")
    model.to(device)
    model.eval()

    target_sr = int(getattr(model, "samplerate", TARGET_SAMPLE_RATE))
    work_audio = stereo
    if sr != target_sr:
        work_audio = resample_audio(stereo, sr, target_sr)

    wav_tensor = torch.from_numpy(work_audio).float().unsqueeze(0)  # (1, 2, T)
    try:
        with torch.no_grad():
            # segment=7.8s keeps peak VRAM well under 4GB on RTX 3060 Ti (8GB)
            sources = apply_model(
                model,
                wav_tensor,
                device=device,
                shifts=1,
                split=True,
                overlap=0.25,
                segment=7.8,
                progress=False,
            )
        source_names = list(getattr(model, "sources", []))
        if "guitar" in source_names:
            guitar_idx = source_names.index("guitar")
        elif "other" in source_names:
            guitar_idx = source_names.index("other")
        else:
            guitar_idx = len(source_names) - 1

        n = stereo.shape[1]

        def _extract_stereo(idx: int) -> np.ndarray:
            stem = sources[0, idx].detach().cpu().numpy().astype(np.float32)
            if target_sr != sr:
                stem = resample_audio(stem, target_sr, sr)
            if stem.shape[1] > n:
                stem = stem[:, :n]
            elif stem.shape[1] < n:
                stem = np.pad(stem, ((0, 0), (0, n - stem.shape[1])))
            return stem

        guitar_np = _extract_stereo(guitar_idx)
        stems_mono: dict[str, np.ndarray] = {"guitar": to_mono(guitar_np)}
        for name in ("drums", "bass", "other", "vocals", "piano"):
            if name in source_names:
                stem_idx = source_names.index(name)
                if stem_idx == guitar_idx:
                    stems_mono[name] = stems_mono["guitar"]
                else:
                    stems_mono[name] = to_mono(_extract_stereo(stem_idx))

        return guitar_np, stems_mono, device_str
    finally:
        del model
        if device_str.startswith("cuda"):
            torch.cuda.empty_cache()


def _separate_with_dsp_fallback(stereo: np.ndarray, sr: int) -> np.ndarray:
    """Deterministic DSP guitar isolation via HPSS harmonic + guitar-bandpass + mid/side weighting."""
    stereo = to_stereo(stereo)
    left, right = stereo[0], stereo[1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    # Extract harmonic components of mid and side; drums/percussion stay in backing
    mid_harm, _ = hpss_separate(mid, sr, n_fft=2048, hop_length=512, kernel_size=17)
    side_harm, _ = hpss_separate(side, sr, n_fft=2048, hop_length=512, kernel_size=17)

    # Filter to guitar fundamental + upper harmonics range (85Hz..5200Hz), removing sub-bass (<85Hz)
    mid_guitar = bandpass_filter(mid_harm, sr, low_hz=95.0, high_hz=5000.0, order=4)
    side_guitar = bandpass_filter(side_harm, sr, low_hz=85.0, high_hz=5500.0, order=4)

    # Reconstruct stereo guitar stem slightly emphasizing stereo guitar width
    g_left = 0.65 * mid_guitar + 0.90 * side_guitar
    g_right = 0.65 * mid_guitar - 0.90 * side_guitar
    guitar = np.stack([g_left, g_right], axis=0).astype(np.float32)
    return np.clip(guitar, -0.99, 0.99)


def separate_stems(
    full_mix_path: Path | str,
    output_dir: Path | str,
    style_hint: GuitarStyleHint = GuitarStyleHint.AUTO,
    prefer_gpu: bool = True,
    allow_demucs: bool = True,
) -> SeparationResult:
    """Stage 2: Classify mix and produce `guitar.wav` and `backing.wav`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    guitar_path = out_dir / "guitar.wav"
    backing_path = out_dir / "backing.wav"
    warnings: list[str] = []

    stereo, sr = load_audio(full_mix_path, target_sr=TARGET_SAMPLE_RATE, mono=False)
    mix_class, _metrics = classify_mix(stereo, sr, style_hint=style_hint)

    if mix_class == "solo_guitar":
        save_wav(guitar_path, stereo, sr)
        # Keep silent/quiet backing stem so backing player/export always finds a valid WAV
        backing = np.zeros_like(stereo, dtype=np.float32)
        save_wav(backing_path, backing, sr)
        device_used, _ = get_torch_device()
        return SeparationResult(
            mix_classification="solo_guitar",
            separation_engine="bypass_solo",
            device_used=device_used if prefer_gpu else "cpu",
            guitar_path=guitar_path,
            backing_path=backing_path,
            warnings=warnings,
        )

    guitar: np.ndarray | None = None
    demucs_stems_mono: dict[str, np.ndarray] | None = None
    engine = "dsp_hpss_midside"
    device_used = "cpu"

    if allow_demucs and importlib.util.find_spec("demucs") is not None and importlib.util.find_spec("torch") is not None:
        try:
            guitar, demucs_stems_mono, device_used = _separate_with_demucs_6s(stereo, sr, prefer_gpu=prefer_gpu)
            engine = "htdemucs_6s"
        except Exception as exc:
            warnings.append(f"Demucs htdemucs_6s unavailable ({exc}); fell back to DSP HPSS separation.")

    if guitar is None:
        guitar = _separate_with_dsp_fallback(stereo, sr)
        engine = "dsp_hpss_midside"
        device_used = "cpu"

    backing = np.clip(stereo - guitar, -0.99, 0.99).astype(np.float32)
    save_wav(guitar_path, guitar, sr)
    save_wav(backing_path, backing, sr)

    bass_path: Path | None = None
    lead_aux_path: Path | None = None
    stem_envelopes_path: Path | None = None
    if demucs_stems_mono is not None:
        try:
            bass_path, lead_aux_path, stem_envelopes_path = _extract_demucs_aux_artifacts(
                demucs_stems_mono,
                sr,
                out_dir,
            )
        except Exception as exc:
            warnings.append(f"Auxiliary multi-stem feature extraction failed ({exc}); continuing with guitar stem only.")

    return SeparationResult(
        mix_classification="band_mix",
        separation_engine=engine,
        device_used=device_used,
        guitar_path=guitar_path,
        backing_path=backing_path,
        warnings=warnings,
        bass_path=bass_path,
        lead_aux_path=lead_aux_path,
        stem_envelopes_path=stem_envelopes_path,
    )
