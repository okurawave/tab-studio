from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from app.domain.models import SeparationBackend, StemRole
from app.engines.dsp import (
    ensure_stereo,
    harmonic_percussive_masks,
    istft_complex,
    match_length,
    peak_normalize,
    resample_audio,
    sos_filter,
    stft_complex,
)
from app.engines.ml_health import detect_torch_device
from app.engines.optional_imports import optional_module

logger = logging.getLogger(__name__)

STEM_LABELS: dict[StemRole, str] = {
    StemRole.FULL_MIX: "Full Mix",
    StemRole.GUITAR: "Guitar",
    StemRole.GUITAR_LEAD: "Guitar Lead",
    StemRole.GUITAR_RHYTHM: "Guitar Rhythm",
    StemRole.BASS: "Bass",
    StemRole.DRUMS: "Drums",
    StemRole.VOCALS: "Vocals",
    StemRole.OTHER: "Other",
    StemRole.BACKING_NO_GUITAR: "Backing (No Guitar)",
}

REQUIRED_ROLES = (
    StemRole.FULL_MIX,
    StemRole.GUITAR,
    StemRole.BASS,
    StemRole.DRUMS,
    StemRole.VOCALS,
    StemRole.BACKING_NO_GUITAR,
)

_NPERSEG = 2048
_HOP = 512


@dataclass(frozen=True)
class SeparationOutcome:
    stems: dict[StemRole, np.ndarray]
    engine_name: str
    warnings: list[str]
    fallback_used: bool = False
    fallback_reason: str | None = None


def separate_with_metadata(
    audio: np.ndarray,
    sample_rate: int,
    backend: SeparationBackend = SeparationBackend.AUTO,
) -> SeparationOutcome:
    """Separate audio into stems while explicitly tracking fallback usage and reason."""
    stereo = ensure_stereo(audio)
    if backend == SeparationBackend.NONE:
        return SeparationOutcome(
            stems=separate_none(stereo),
            engine_name="none-bypass",
            warnings=[],
            fallback_used=False,
            fallback_reason=None,
        )
    if backend == SeparationBackend.DSP:
        return SeparationOutcome(
            stems=separate_dsp(stereo, sample_rate),
            engine_name="dsp-mid-side-hpss",
            warnings=[],
            fallback_used=False,
            fallback_reason=None,
        )
    if backend != SeparationBackend.AUTO and backend != SeparationBackend.DEMUCS:
        raise AssertionError(f"Unhandled SeparationBackend: {backend!r}")

    demucs_stems, failure_reason = _separate_demucs(stereo, sample_rate)
    if demucs_stems is not None:
        return SeparationOutcome(
            stems=demucs_stems,
            engine_name="demucs",
            warnings=[],
            fallback_used=False,
            fallback_reason=None,
        )

    reason = (
        f"StemSeparation: demucs unavailable ({failure_reason}); fell back to dsp-mid-side-hpss."
        if failure_reason
        else "StemSeparation: demucs is not available; fell back to dsp-mid-side-hpss."
    )
    return SeparationOutcome(
        stems=separate_dsp(stereo, sample_rate),
        engine_name="dsp-mid-side-hpss",
        warnings=[reason],
        fallback_used=True,
        fallback_reason=reason,
    )


def separate(
    audio: np.ndarray,
    sample_rate: int,
    backend: SeparationBackend = SeparationBackend.AUTO,
) -> tuple[dict[StemRole, np.ndarray], str, list[str]]:
    """Return stem waveforms, the engine name, and any non-fatal warnings."""
    outcome = separate_with_metadata(audio, sample_rate, backend=backend)
    return outcome.stems, outcome.engine_name, outcome.warnings


def separate_none(audio: np.ndarray) -> dict[StemRole, np.ndarray]:
    """Skip source separation and pass the original mix through as the guitar stem.

    Non-guitar roles are silent: nothing was separated out of the mix. This is an
    explicit bypass (``none-bypass``), not a DSP fallback.
    """
    stereo = np.array(ensure_stereo(audio), dtype=np.float32, copy=True)
    silence = np.zeros_like(stereo)
    return {
        StemRole.FULL_MIX: stereo,
        StemRole.GUITAR: stereo.copy(),
        StemRole.BASS: silence.copy(),
        StemRole.DRUMS: silence.copy(),
        StemRole.VOCALS: silence.copy(),
        StemRole.BACKING_NO_GUITAR: silence.copy(),
    }


def separate_dsp(audio: np.ndarray, sample_rate: int) -> dict[StemRole, np.ndarray]:
    """Mid/side split, band filters, and an HPSS approximation. Always emits every required stem."""
    stereo = ensure_stereo(audio)
    length = stereo.shape[0]
    left = stereo[:, 0]
    right = stereo[:, 1]
    mid = (0.5 * (left + right)).astype(np.float32)
    side = (0.5 * (left - right)).astype(np.float32)

    _, _, mid_spectrum = stft_complex(mid, sample_rate, _NPERSEG, _HOP)
    _, _, side_spectrum = stft_complex(side, sample_rate, _NPERSEG, _HOP)
    mid_harm_mask, mid_perc_mask = harmonic_percussive_masks(np.abs(mid_spectrum))
    side_harm_mask, side_perc_mask = harmonic_percussive_masks(np.abs(side_spectrum))

    mid_harm = match_length(istft_complex(mid_spectrum * mid_harm_mask, sample_rate, _NPERSEG, _HOP), length)
    mid_perc = match_length(istft_complex(mid_spectrum * mid_perc_mask, sample_rate, _NPERSEG, _HOP), length)
    side_harm = match_length(istft_complex(side_spectrum * side_harm_mask, sample_rate, _NPERSEG, _HOP), length)
    side_perc = match_length(istft_complex(side_spectrum * side_perc_mask, sample_rate, _NPERSEG, _HOP), length)

    bass = sos_filter(mid_harm, sample_rate, 180.0, "lowpass")
    vocal_band = sos_filter(mid_harm, sample_rate, (300.0, 3200.0), "bandpass")
    vocal = vocal_band - sos_filter(vocal_band, sample_rate, 220.0, "lowpass")
    guitar_side = sos_filter(side_harm, sample_rate, (110.0, 5500.0), "bandpass")
    guitar_mid = sos_filter(mid_harm - bass, sample_rate, (160.0, 4500.0), "bandpass")
    guitar = guitar_side + 0.45 * guitar_mid
    drums = mid_perc + side_perc

    def as_stereo(mono: np.ndarray, left_gain: float, right_gain: float, peak: float = 0.9) -> np.ndarray:
        stacked = np.stack([mono * left_gain, mono * right_gain], axis=1)
        return peak_normalize(match_length(stacked, length), peak)

    full = match_length(stereo, length)
    guitar_stem = as_stereo(guitar, 0.95, 0.8)
    bass_stem = as_stereo(bass, 1.0, 1.0)
    drum_stem = as_stereo(drums, 0.85, 1.0)
    vocal_stem = as_stereo(vocal, 1.0, 1.0)
    backing = peak_normalize(bass_stem * 0.95 + drum_stem * 0.9 + vocal_stem * 0.75, 0.95)
    return {
        StemRole.FULL_MIX: full.astype(np.float32),
        StemRole.GUITAR: guitar_stem,
        StemRole.BASS: bass_stem,
        StemRole.DRUMS: drum_stem,
        StemRole.VOCALS: vocal_stem,
        StemRole.BACKING_NO_GUITAR: backing.astype(np.float32),
    }


def _separate_demucs(audio: np.ndarray, sample_rate: int) -> tuple[dict[StemRole, np.ndarray] | None, str | None]:
    pretrained = optional_module("demucs.pretrained")
    apply_module = optional_module("demucs.apply")
    torch = optional_module("torch")
    if pretrained is None or apply_module is None or torch is None:
        missing: list[str] = []
        if pretrained is None or apply_module is None:
            missing.append("demucs")
        if torch is None:
            missing.append("torch")
        return None, f"{', '.join(missing)} not installed"
    device = detect_torch_device()
    try:
        model_name = "htdemucs_6s"
        try:
            model = pretrained.get_model(model_name)
        except Exception:
            model_name = "htdemucs"
            model = pretrained.get_model(model_name)
        model.eval()
        if hasattr(model, "to"):
            model = model.to(device)
        waveform = torch.tensor(np.ascontiguousarray(audio.T), dtype=torch.float32)
        model_rate = int(getattr(model, "samplerate", 44100))
        if sample_rate != model_rate:
            waveform_np = resample_audio(audio, sample_rate, model_rate)
            waveform = torch.tensor(np.ascontiguousarray(waveform_np.T), dtype=torch.float32)
        reference = waveform.mean(0)
        std = reference.std().clamp_min(1e-8)
        waveform = (waveform - reference.mean()) / std
        with torch.no_grad():
            sources = apply_module.apply_model(model, waveform[None], device=device, progress=False)[0]
        scale = float(std)
        bias = float(reference.mean())
        named: dict[str, np.ndarray] = {}
        for index, name in enumerate(list(model.sources)):
            stem = sources[index].detach().cpu().numpy().T.astype(np.float32)
            stem = stem * scale + bias
            if sample_rate != model_rate:
                stem = resample_audio(stem, model_rate, sample_rate)
            named[name] = match_length(ensure_stereo(stem), audio.shape[0])
        return _map_demucs(named, audio), None
    except Exception as exc:
        logger.exception("demucs separation failed on %s; falling back to DSP", device)
        return None, f"demucs execution failed on {device}: {exc}"


def _map_demucs(sources: dict[str, np.ndarray], full_mix: np.ndarray) -> dict[StemRole, np.ndarray]:
    guitar = sources.get("guitar")
    if guitar is None:
        guitar = sources.get("other", np.zeros_like(full_mix))
    bass = sources.get("bass", np.zeros_like(full_mix))
    drums = sources.get("drums", np.zeros_like(full_mix))
    vocals = sources.get("vocals", np.zeros_like(full_mix))
    backing = np.clip(full_mix - guitar, -1.0, 1.0).astype(np.float32)
    return {
        StemRole.FULL_MIX: ensure_stereo(full_mix),
        StemRole.GUITAR: ensure_stereo(guitar),
        StemRole.BASS: ensure_stereo(bass),
        StemRole.DRUMS: ensure_stereo(drums),
        StemRole.VOCALS: ensure_stereo(vocals),
        StemRole.BACKING_NO_GUITAR: ensure_stereo(backing),
    }
