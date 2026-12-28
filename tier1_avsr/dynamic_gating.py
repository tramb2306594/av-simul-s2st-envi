"""Thuật toán Đóng góp Khoa học của SV1: Confidence-Aware Dynamic Modality Gating & Visual Pause Cue."""
import math
from typing import List, Sequence, Union

VALID_FUSION_MODES = (
    "audio_only",
    "static_av",
    "no_gating_static",
    "hard_switch",
    "hard_threshold_switch",
    "dynamic_gated_av",
    "soft_confidence_snr_gate",
)


def compute_dynamic_modality_gate(
    lip_confidence: float,
    snr_db: float,
    fusion_mode: str = "dynamic_gated_av",
    tau_conf: float = 0.65,
    snr_midpoint_db: float = 5.0,
    lip_steepness: float = 12.0,
    snr_steepness: float = 0.35,
    min_clean_visual_weight: float = 0.25,
) -> float:
    """Tính trọng số cổng g(t) in [0, 1] điều tiết tầng Gated Cross-Attention.

    - Khi mất khuôn mặt / bị micro che miệng (lip_confidence < tau_conf): g(t) -> 0 (chống sập nhánh âm thanh).
    - Khi mặt rõ và nhiễu nền nặng (snr_db <= snr_midpoint_db): g(t) -> 1 (tăng cường đọc khẩu hình).
    - Hỗ trợ đầy đủ tên biến thể trong configs/experiment_grid.yaml (Thực nghiệm 1 & 2).
    """
    if fusion_mode not in VALID_FUSION_MODES:
        raise ValueError(f"fusion_mode không hợp lệ: {fusion_mode}. Chọn trong {VALID_FUSION_MODES}")

    if fusion_mode == "audio_only":
        return 0.0
    if fusion_mode in ("static_av", "no_gating_static"):
        return 1.0
    if fusion_mode in ("hard_switch", "hard_threshold_switch"):
        return 1.0 if lip_confidence >= tau_conf else 0.0

    sig_lip = 1.0 / (1.0 + math.exp(-lip_steepness * (float(lip_confidence) - float(tau_conf))))
    sig_snr = 1.0 / (1.0 + math.exp(snr_steepness * (float(snr_db) - float(snr_midpoint_db))))
    gate = sig_lip * (min_clean_visual_weight + (1.0 - min_clean_visual_weight) * sig_snr)
    return round(float(max(0.0, min(1.0, gate))), 4)


def compute_gate_trajectory(
    lip_confidences: Sequence[float],
    snr_dbs: Union[float, Sequence[float]],
    fusion_mode: str = "dynamic_gated_av",
    tau_conf: float = 0.65,
    snr_midpoint_db: float = 5.0,
) -> List[float]:
    """Tính quỹ đạo cổng động g(t) qua toàn bộ các chunk để vẽ biểu đồ Thực nghiệm 2."""
    if isinstance(snr_dbs, (int, float)):
        snr_list = [float(snr_dbs)] * len(lip_confidences)
    else:
        snr_list = list(snr_dbs)
    return [
        compute_dynamic_modality_gate(
            lip_confidence=c,
            snr_db=s,
            fusion_mode=fusion_mode,
            tau_conf=tau_conf,
            snr_midpoint_db=snr_midpoint_db,
        )
        for c, s in zip(lip_confidences, snr_list)
    ]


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
    return all(float(m) <= mar_closed_thresh for m in tail)
