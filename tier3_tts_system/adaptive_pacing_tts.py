"""Thuật toán Đóng góp Khoa học của SV3: Queue-Aware Adaptive Speech Pacing & Cosine Cross-Fading."""
import time
from typing import Callable, Iterable, List, Optional, Tuple
import numpy as np
from common.schemas import Tier2SimulMTEvent, Tier3TTSTelemetry
from .vi_text_normalizer import normalize_vietnamese_spoken_text


def compute_adaptive_pacing_speed(
    backlog_ms: float,
    enable_adaptive: bool = True,
    trigger_ms: float = 1200.0,
    span_ms: float = 1800.0,
    max_speed: float = 1.20,
) -> float:
    """Tính hệ số tốc độ đọc gamma(Q_t) in [1.00, max_speed] theo độ trễ tồn đọng hàng đợi."""
    if not enable_adaptive or backlog_ms <= trigger_ms:
        return 1.00
    ratio = min(1.0, (backlog_ms - trigger_ms) / max(1.0, span_ms))
    return round(float(1.00 + (max_speed - 1.00) * ratio), 3)


def cosine_crossfade_chunks(
    master_wav: Optional[np.ndarray],
    new_chunk_wav: np.ndarray,
    sample_rate: int = 22050,
    crossfade_ms: int = 20,
) -> np.ndarray:
    """Nối mượt biên độ hai cụm âm thanh bằng cửa sổ lượng giác Cosine/Sine bảo toàn công suất."""
    if master_wav is None or len(master_wav) == 0:
        return new_chunk_wav.copy()
    n_fade = int(sample_rate * crossfade_ms / 1000.0)
    n = min(n_fade, len(master_wav) // 2, len(new_chunk_wav) // 2)
    if n <= 4:
        return np.concatenate([master_wav, new_chunk_wav])

    theta = np.linspace(0.0, np.pi / 2.0, n, dtype=np.float32)
    blended = master_wav[-n:] * np.cos(theta) + new_chunk_wav[:n] * np.sin(theta)
    return np.concatenate([master_wav[:-n], blended, new_chunk_wav[n:]])


def _default_cpu_sine_synth(clean_vi_text: str, speed: float, sample_rate: int) -> np.ndarray:
    """Hàm tổng hợp sóng âm giả lập siêu tốc trên CPU (ước lượng ~260ms/âm tiết) để test luồng & độ trễ khi chưa gắn file ONNX."""
    n_syllables = max(1, len(clean_vi_text.split()))
    dur_sec = (n_syllables * 0.24) / max(0.8, speed)
    t = np.linspace(0.0, dur_sec, int(sample_rate * dur_sec), endpoint=False, dtype=np.float32)
    return (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


class TTSWorker:
    def __init__(
        self,
        sample_rate: int = 22050,
        enable_adaptive_pacing: bool = True,
        crossfade_ms: int = 20,
        backend_synth_fn: Optional[Callable[[str, float, int], np.ndarray]] = None,
    ):
        self.sample_rate = sample_rate
        self.enable_adaptive_pacing = enable_adaptive_pacing
        self.crossfade_ms = crossfade_ms
        self.backend_synth_fn = backend_synth_fn or _default_cpu_sine_synth

    def process_events(self, t2_events: Iterable[Tier2SimulMTEvent]) -> Tuple[np.ndarray, List[Tier3TTSTelemetry]]:
        master_wav: Optional[np.ndarray] = None
        logs: List[Tier3TTSTelemetry] = []
        speaker_cursor_ms = 0.0

        for ev in t2_events:
            norm_vi = normalize_vietnamese_spoken_text(ev.text_vi_committed)
            if not norm_vi:
                continue

            backlog_ms = max(0.0, speaker_cursor_ms - float(ev.commit_ts_ms))
            speed = compute_adaptive_pacing_speed(backlog_ms, enable_adaptive=self.enable_adaptive_pacing)

            t0 = time.perf_counter()
            wav_chunk = self.backend_synth_fn(norm_vi, speed, self.sample_rate)
            synth_ms = (time.perf_counter() - t0) * 1000.0

            dur_ms = len(wav_chunk) / float(self.sample_rate) * 1000.0
            synth_start = int(ev.commit_ts_ms)
            ready_ts = int(round(ev.commit_ts_ms + synth_ms))
            play_start = int(round(max(float(ready_ts), speaker_cursor_ms)))
            play_end = int(round(play_start + dur_ms))
            speaker_cursor_ms = float(play_end)

            master_wav = cosine_crossfade_chunks(master_wav, wav_chunk, self.sample_rate, self.crossfade_ms)
            logs.append(Tier3TTSTelemetry(
                session_id=ev.session_id,
                segment_id=ev.segment_id,
                tts_synth_start_ts_ms=synth_start,
                tts_first_audio_ready_ts_ms=ready_ts,
                speaker_play_start_ts_ms=play_start,
                speaker_play_end_ts_ms=play_end,
                ttfa_ms=round(synth_ms, 2),
                rtf=round(synth_ms / max(dur_ms, 1.0), 4),
                pacing_speed_factor=speed,
                queue_backlog_ms=round(backlog_ms, 2),
                end_to_end_latency_ms=round(float(play_start - ev.src_audio_end_ts_ms), 2),
            ))

        if master_wav is None:
            master_wav = np.zeros(self.sample_rate // 10, dtype=np.float32)
        return master_wav, logs
