"""Thuật toán Đóng góp Khoa học của SV1: Confidence-Aware Dynamic Modality Gating & Visual Pause Cue."""
import math
from typing import Sequence


def compute_dynamic_modality_gate(
    lip_confidence: float,
    snr_db: float,
    fusion_mode: str = "dynamic_gated_av",
    tau_conf: float = 0.65,
    snr_midpoint_db: float = 5.0,
) -> float:
    """Tính trọng số cổng g(t) in [0, 1] điều tiết tầng Gated Cross-Attention.

    - Khi mất khuôn mặt / bị micro che miệng (lip_confidence < tau_conf): g(t) -> 0 (chống sập nhánh âm thanh).
    - Khi mặt rõ và nhiễu nền nặng (snr_db <= snr_midpoint_db): g(t) -> 1 (tăng cường đọc khẩu hình).
    """
    if fusion_mode == "audio_only":
        return 0.0
    if fusion_mode == "static_av":
        return 1.0
    if fusion_mode == "hard_switch":
        return 1.0 if lip_confidence >= tau_conf else 0.0

    sig_lip = 1.0 / (1.0 + math.exp(-12.0 * (lip_confidence - tau_conf)))
    sig_snr = 1.0 / (1.0 + math.exp(0.35 * (snr_db - snr_midpoint_db)))
    gate = sig_lip * (0.25 + 0.75 * sig_snr)
    return round(float(max(0.0, min(1.0, gate))), 4)


def detect_visual_pause_cue(
    mar_history: Sequence[float],
    lip_confidence: float,
    tau_conf: float = 0.65,
    mar_closed_thresh: float = 0.05,
    min_closed_frames: int = 3,
) -> bool:
    """Phát hiện dấu hiệu khép môi ngắt hơi cuối cụm từ (xuất hiện sớm 50-150ms trước khoảng lặng âm thanh)."""
    if lip_confidence < tau_conf or len(mar_history) < min_closed_frames:
        return False
    tail = mar_history[-min_closed_frames:]
    return all(m <= mar_closed_thresh for m in tail)
