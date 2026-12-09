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
    save_wav,
    to_mono,
    to_stereo,
)


@dataclass
class SeparationResult:
    mix_classification: str  # "band_mix" | "solo_guitar"
    separation_engine: str
    device_used: str
    guitar_path: Path
    backing_path: Path
    warnings: list[str] = field(default_factory=list)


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


def _separate_with_demucs_6s(
    stereo: np.ndarray,
    sr: int,
    prefer_gpu: bool = True,
) -> tuple[np.ndarray, str]:
    """Run Demucs `htdemucs_6s` safely chunked for 8GB VRAM GPUs."""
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
        from app.pipeline.dsp import resample_audio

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

        guitar_np = sources[0, guitar_idx].detach().cpu().numpy().astype(np.float32)
        if target_sr != sr:
            from app.pipeline.dsp import resample_audio

            guitar_np = resample_audio(guitar_np, target_sr, sr)
        # Match exact length to original stereo mix
        n = stereo.shape[1]
        if guitar_np.shape[1] > n:
            guitar_np = guitar_np[:, :n]
        elif guitar_np.shape[1] < n:
            guitar_np = np.pad(guitar_np, ((0, 0), (0, n - guitar_np.shape[1])))
        return guitar_np, device_str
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
    engine = "dsp_hpss_midside"
    device_used = "cpu"

    if allow_demucs and importlib.util.find_spec("demucs") is not None and importlib.util.find_spec("torch") is not None:
        try:
            guitar, device_used = _separate_with_demucs_6s(stereo, sr, prefer_gpu=prefer_gpu)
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

    return SeparationResult(
        mix_classification="band_mix",
        separation_engine=engine,
        device_used=device_used,
        guitar_path=guitar_path,
        backing_path=backing_path,
        warnings=warnings,
    )
