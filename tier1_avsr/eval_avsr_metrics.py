"""Bộ đo lường chuẩn Tầng 1 của SV1: WER (%), CER (%), WERR (%) và độ trễ nhận dạng luồng CLA-ASR (ms)."""
import re
from typing import Dict, List, Sequence
import jiwer
import numpy as np

from common.schemas import Tier1AVSREvent


def normalize_english_asr_text(text: str) -> str:
    """Chuẩn hóa văn bản tiếng Anh trước khi tính WER/CER theo chuẩn benchmark LRS3-TED / Whisper."""
    s = text.lower().strip()
    s = re.sub(r"[^\w\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_wer_cer(references: Sequence[str], hypotheses: Sequence[str]) -> Dict[str, float]:
    """Tính tỷ lệ lỗi từ WER (%) và tỷ lệ lỗi ký tự CER (%) trên tập câu kiểm thử."""
    if len(references) != len(hypotheses):
        raise ValueError("Số lượng câu tham chiếu và câu dự đoán phải bằng nhau.")
    norm_refs: List[str] = []
    norm_hyps: List[str] = []
    for r, h in zip(references, hypotheses):
        nr = normalize_english_asr_text(r)
        if not nr:
            continue
        norm_refs.append(nr)
        norm_hyps.append(normalize_english_asr_text(h))

    if not norm_refs:
        return {"wer_pct": 0.0, "cer_pct": 0.0}

    wer_val = float(jiwer.wer(norm_refs, norm_hyps)) * 100.0
    cer_val = float(jiwer.cer(norm_refs, norm_hyps)) * 100.0
    return {
        "wer_pct": round(wer_val, 2),
        "cer_pct": round(cer_val, 2),
    }


def compute_relative_werr_pct(baseline_wer_pct: float, proposed_wer_pct: float) -> float:
    """Tính mức giảm lỗi từ tương đối WERR (%) của mô hình đề xuất so với baseline (dương = cải thiện)."""
    if baseline_wer_pct <= 1e-6:
        return 0.0
    werr = ((baseline_wer_pct - proposed_wer_pct) / baseline_wer_pct) * 100.0
    return round(float(werr), 2)


def compute_cla_asr_latency_ms(
    events: Sequence[Tier1AVSREvent],
    computation_aware: bool = True,
) -> float:
    """Tính độ trễ phát từ trung bình CLA-ASR (Chunk-Level Emission Latency, ms) của Tầng 1.

    Đo khoảng cách thời gian từ mốc kết thúc phát âm thực tế của từ (word end_ms) đến thời điểm
    Tầng 1 chốt từ đó sang Tầng 2 (`ts_emit_ms` nếu tính cả thời gian suy luận, hoặc `ts_audio_end_ms`).
    """
    delays: List[float] = []
    for ev in events:
        if not ev.text_en_confirmed.strip():
            continue
        emit_ts = float(ev.ts_emit_ms if computation_aware else ev.ts_audio_end_ms)
        if ev.word_timestamps:
            for w_info in ev.word_timestamps:
                w_end = float(w_info.get("end_ms", ev.ts_audio_end_ms))
                delays.append(max(0.0, emit_ts - w_end))
        else:
            mid_audio_ts = 0.5 * float(ev.ts_audio_start_ms + ev.ts_audio_end_ms)
            words = ev.text_en_confirmed.strip().split()
            delays.extend([max(0.0, emit_ts - mid_audio_ts)] * len(words))

    if not delays:
        return 0.0
    return round(float(np.mean(delays)), 2)
