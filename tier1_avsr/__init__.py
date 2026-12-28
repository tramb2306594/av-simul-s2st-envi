"""Không gian làm việc Tầng 1 của Sinh viên 1 (SV1: Thị giác Khẩu hình & Streaming AVSR)."""
from .avsr_worker import AVSRWorker, build_hf_whisper_backend, export_tier1_events_jsonl
from .dynamic_gating import (
    compute_dynamic_modality_gate,
    compute_gate_trajectory,
    detect_visual_pause_cue,
)
from .eval_avsr_metrics import (
    compute_cla_asr_latency_ms,
    compute_relative_werr_pct,
    compute_wer_cer,
    normalize_english_asr_text,
)
from .mouth_roi import MouthChunkFeatures, MouthROIExtractor
from .noise_occlusion_mixer import (
    generate_benchmark_noise_track,
    load_video_frames_25fps,
    load_wav_mono_16k,
    measure_empirical_snr_db,
    mix_audio_at_snr_db,
    simulate_visual_occlusion,
)
from .vad_snr import OnlineVADSNREstimator, VADSNRChunkStatus

__all__ = [
    "AVSRWorker",
    "MouthChunkFeatures",
    "MouthROIExtractor",
    "OnlineVADSNREstimator",
    "VADSNRChunkStatus",
    "build_hf_whisper_backend",
    "compute_cla_asr_latency_ms",
    "compute_dynamic_modality_gate",
    "compute_gate_trajectory",
    "compute_relative_werr_pct",
    "compute_wer_cer",
    "detect_visual_pause_cue",
    "export_tier1_events_jsonl",
    "generate_benchmark_noise_track",
    "load_video_frames_25fps",
    "load_wav_mono_16k",
    "measure_empirical_snr_db",
    "mix_audio_at_snr_db",
    "normalize_english_asr_text",
    "simulate_visual_occlusion",
]
