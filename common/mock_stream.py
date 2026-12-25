"""Bộ phát luồng gói tin giả lập (Mock Stream) giúp SV2 và SV3 lập trình & test trên CPU không cần đợi SV1."""
import time
from typing import Iterator, List
from .schemas import Tier1AVSREvent, Tier2SimulMTEvent


def generate_mock_tier1_events(session_id: str = "mock_ted_01", realtime_sleep: bool = False) -> Iterator[Tier1AVSREvent]:
    """Mô phỏng diễn giả nói câu có cụm danh từ đảo ngữ dài + quay mặt che miệng ở chunk 2."""
    script = [
        # (confirmed, tentative, lip_conf, mar, gate, pause_cue, is_end)
        ("Today we present", "a highly", 0.93, 0.18, 0.88, False, False),
        ("a highly reliable", "multimodal", 0.18, 0.00, 0.03, False, False),  # Quay mặt che miệng -> cổng g(t) tự hạ!
        ("multimodal medical", "diagnosis", 0.91, 0.21, 0.87, False, False),
        ("diagnosis system.", "", 0.95, 0.03, 0.90, True, False),             # Khép môi ngắt hơi -> visual_pause_cue!
        ("In 2025 AI helps", "doctors detect", 0.92, 0.17, 0.86, False, False),
        ("doctors detect diseases faster.", "", 0.94, 0.02, 0.89, True, True),
    ]
    for cid, (conf_txt, tent_txt, l_conf, mar, gate, v_pause, is_end) in enumerate(script):
        if realtime_sleep:
            time.sleep(0.5)
        s_ms = cid * 500
        e_ms = (cid + 1) * 500
        yield Tier1AVSREvent(
            session_id=session_id,
            chunk_id=cid,
            ts_audio_start_ms=s_ms,
            ts_audio_end_ms=e_ms,
            ts_emit_ms=e_ms + 75,
            text_en_confirmed=conf_txt,
            text_en_tentative=tent_txt,
            snr_db=0.0,
            lip_confidence=l_conf,
            mouth_aspect_ratio=mar,
            gate_weight=gate,
            visual_pause_cue=v_pause,
            is_utterance_end=is_end,
        )


def generate_mock_tier2_events(session_id: str = "mock_ted_01") -> List[Tier2SimulMTEvent]:
    """Dữ liệu mẫu đầu ra Tầng 2 để SV3 test độc lập TTSWorker và Adaptive Pacing."""
    samples = [
        (0, [0], "Today we present", 500, 640, "Hôm nay chúng tôi giới thiệu", "local_agreement"),
        (1, [1, 2, 3], "a highly reliable multimodal medical diagnosis system.", 2000, 2190,
         "một hệ thống chẩn đoán y khoa đa phương thức rất đáng tin cậy.", "visual_pause_cue"),
        (2, [4, 5], "In 2025 AI helps doctors detect diseases faster.", 3000, 3180,
         "Vào năm 2025 AI giúp các bác sĩ phát hiện bệnh nhanh hơn.", "vad_eos"),
    ]
    return [
        Tier2SimulMTEvent(
            session_id=session_id,
            segment_id=sid,
            source_chunk_ids=cids,
            src_en_consumed=src,
            src_audio_end_ts_ms=a_end,
            commit_ts_ms=c_ts,
            text_vi_committed=vi,
            commit_reason=rsn,
        )
        for sid, cids, src, a_end, c_ts, vi, rsn in samples
    ]
