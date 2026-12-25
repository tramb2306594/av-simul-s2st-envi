"""Định nghĩa Dataclass chuẩn hóa cho toàn bộ gói tin liên tầng (khớp 100% pipeline_contracts.json)."""
from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List


@dataclass
class WordTimestamp:
    word: str
    start_ms: int
    end_ms: int


@dataclass
class Tier1AVSREvent:
    """Gói tin xuất từ Tầng 1 (SV1: Streaming AVSR) sang Tầng 2 (SV2: Simultaneous MT)."""
    session_id: str
    chunk_id: int
    ts_audio_start_ms: int
    ts_audio_end_ms: int
    ts_emit_ms: int
    text_en_confirmed: str
    text_en_tentative: str
    snr_db: float
    lip_confidence: float
    mouth_aspect_ratio: float
    gate_weight: float
    visual_pause_cue: bool
    is_utterance_end: bool
    word_timestamps: List[Dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload: str) -> "Tier1AVSREvent":
        return cls(**json.loads(payload))


@dataclass
class Tier2SimulMTEvent:
    """Gói tin bất biến xuất từ Tầng 2 (SV2: Simultaneous MT) sang Tầng 3 (SV3: Streaming TTS)."""
    session_id: str
    segment_id: int
    source_chunk_ids: List[int]
    src_en_consumed: str
    src_audio_end_ts_ms: int
    commit_ts_ms: int
    text_vi_committed: str
    commit_reason: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload: str) -> "Tier2SimulMTEvent":
        return cls(**json.loads(payload))


@dataclass
class Tier3TTSTelemetry:
    """Bản ghi đo đạc độ trễ đầu-cuối và điều tốc hàng đợi tại Tầng 3 (SV3)."""
    session_id: str
    segment_id: int
    tts_synth_start_ts_ms: int
    tts_first_audio_ready_ts_ms: int
    speaker_play_start_ts_ms: int
    speaker_play_end_ts_ms: int
    ttfa_ms: float
    rtf: float
    pacing_speed_factor: float
    queue_backlog_ms: float
    end_to_end_latency_ms: float
    vram_allocated_mb: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class LRS3EnViManifestItem:
    """Cấu trúc 1 mẫu dữ liệu trong tập chuẩn đóng góp LRS3-EnVi-Simul (600 câu chia Gói A/B/C)."""
    utt_id: str
    speaker_id: str
    video_path: str
    audio_clean_path: str
    duration_sec: float
    ref_en: str
    ref_vi_simul: str
    ref_vi_offline: str
    package_id: str = "A"
    primary_annotator: str = "SV1"
    cross_reviewer: str = "SV3"
    fps: int = 25

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)
