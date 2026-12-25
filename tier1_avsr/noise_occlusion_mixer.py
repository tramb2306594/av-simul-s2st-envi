"""Công cụ trộn nhiễu âm thanh theo mức SNR chuẩn xác & giả lập che khuất vùng miệng cho Thực nghiệm 1 & 2 (SV1)."""
from typing import Optional
import numpy as np


def mix_audio_at_snr_db(clean_pcm_float: np.ndarray, noise_pcm_float: np.ndarray, snr_db: Optional[float]) -> np.ndarray:
    """Trộn sóng âm sạch [-1, 1] với nhiễu theo đúng định nghĩa tỷ số công suất SNR (dB)."""
    if snr_db is None or math_is_clean(snr_db):
        return clean_pcm_float.copy()
    if len(noise_pcm_float) < len(clean_pcm_float):
        reps = int(np.ceil(len(clean_pcm_float) / max(1, len(noise_pcm_float))))
        noise_seg = np.tile(noise_pcm_float, reps)[: len(clean_pcm_float)]
    else:
        noise_seg = noise_pcm_float[: len(clean_pcm_float)]

    p_sig = float(np.mean(clean_pcm_float ** 2) + 1e-12)
    p_noi = float(np.mean(noise_seg ** 2) + 1e-12)
    scale = np.sqrt(p_sig / (p_noi * (10.0 ** (float(snr_db) / 10.0))))
    mixed = clean_pcm_float + scale * noise_seg
    peak = float(np.max(np.abs(mixed)))
    return (mixed / peak * 0.98).astype(np.float32) if peak > 0.98 else mixed.astype(np.float32)


def math_is_clean(snr_db: float) -> bool:
    return snr_db >= 50.0 or np.isinf(snr_db)


def simulate_visual_occlusion(
    mouth_frames: np.ndarray,
    occlusion_ratio: float = 0.0,
    mode: str = "zero_frame",
    seed: int = 42,
) -> np.ndarray:
    """Giả lập mất/che khuất khung hình miệng [T, H, W] ở tỷ lệ 0.0 -> 1.0 (Thực nghiệm 2 Ablation)."""
    out = mouth_frames.copy()
    total_frames = out.shape[0]
    n_occ = int(round(total_frames * max(0.0, min(1.0, occlusion_ratio))))
    if n_occ == 0 or total_frames == 0:
        return out

    # Tạo đoạn che liên tục ở giữa câu (mô phỏng diễn giả quay đầu nhìn slide hoặc bị micro che)
    start_idx = max(0, (total_frames - n_occ) // 2)
    end_idx = min(total_frames, start_idx + n_occ)
    rng = np.random.default_rng(seed)

    if mode == "zero_frame":
        out[start_idx:end_idx] = 0
    elif mode == "mouth_box_mask":
        h, w = out.shape[1], out.shape[2]
        out[start_idx:end_idx, h // 4 : 3 * h // 4, w // 6 : 5 * w // 6] = 0
    else:
        out[start_idx:end_idx] = rng.integers(0, 60, size=out[start_idx:end_idx].shape, dtype=out.dtype)
    return out
