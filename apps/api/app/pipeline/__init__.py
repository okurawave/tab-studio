from __future__ import annotations

from app.pipeline.demo import synthesize_guitar_demo, write_demo_audio
from app.pipeline.dsp import (
    TARGET_SAMPLE_RATE,
    get_torch_device,
    load_audio,
    save_wav,
)
from app.pipeline.fingering import (
    rank_capo_and_tunings,
    shift_note_string,
    solve_fingering,
)
from app.pipeline.ingest import (
    IngestResult,
    ffmpeg_available,
    find_ffmpeg,
    find_ffprobe,
    ingest_file,
    ingest_url,
)
from app.pipeline.quantizer import quantize_raw_notes
from app.pipeline.rhythm_chords import (
    RhythmChordsResult,
    analyze_rhythm_and_chords,
    build_adjusted_beat_anchors,
    list_available_beat_trackers,
    ms_to_tick,
    recognize_chords,
    tick_to_ms,
)
from app.pipeline.separation import (
    SeparationResult,
    classify_mix,
    list_available_separators,
    separate_stems,
)
from app.pipeline.transcriber import (
    BasicPitchTranscriber,
    CustomCheckpointTranscriber,
    CustomModelManifest,
    GuitarDSPTranscriber,
    TranscriberBackend,
    YourMT3Transcriber,
    discover_custom_transcribers,
    discover_transcribers,
    get_transcriber,
    list_transcribers,
)

__all__ = [
    "TARGET_SAMPLE_RATE",
    "BasicPitchTranscriber",
    "CustomCheckpointTranscriber",
    "CustomModelManifest",
    "GuitarDSPTranscriber",
    "IngestResult",
    "RhythmChordsResult",
    "SeparationResult",
    "TranscriberBackend",
    "YourMT3Transcriber",
    "analyze_rhythm_and_chords",
    "build_adjusted_beat_anchors",
    "classify_mix",
    "discover_custom_transcribers",
    "discover_transcribers",
    "ffmpeg_available",
    "find_ffmpeg",
    "find_ffprobe",
    "get_torch_device",
    "get_transcriber",
    "ingest_file",
    "ingest_url",
    "list_available_beat_trackers",
    "list_available_separators",
    "list_transcribers",
    "load_audio",
    "ms_to_tick",
    "quantize_raw_notes",
    "rank_capo_and_tunings",
    "recognize_chords",
    "save_wav",
    "separate_stems",
    "shift_note_string",
    "solve_fingering",
    "synthesize_guitar_demo",
    "tick_to_ms",
    "write_demo_audio",
]
