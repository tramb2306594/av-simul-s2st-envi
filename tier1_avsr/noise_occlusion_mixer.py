"""Công cụ trộn nhiễu âm thanh theo mức SNR chuẩn xác & giả lập che khuất vùng miệng cho Thực nghiệm 1 & 2 (SV1)."""
from typing import List, Optional, Union
import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def math_is_clean(snr_db: Union[float, str, None]) -> bool:
    if snr_db is None:
        return True
    if isinstance(snr_db, str):
        return snr_db.strip().lower() == "clean"
    return float(snr_db) >= 50.0 or np.isinf(float(snr_db))


def mix_audio_at_snr_db(
    clean_pcm_float: np.ndarray,
    noise_pcm_float: np.ndarray,
    snr_db: Optional[Union[float, str]],
) -> np.ndarray:
    """Trộn sóng âm sạch [-1, 1] với nhiễu theo đúng định nghĩa tỷ số công suất RMS SNR (dB)."""
    clean_f32 = np.asarray(clean_pcm_float, dtype=np.float32).reshape(-1)
    if snr_db is None or math_is_clean(snr_db):
        return clean_f32.copy()

    noise_f32 = np.asarray(noise_pcm_float, dtype=np.float32).reshape(-1)
    if len(noise_f32) == 0 or len(clean_f32) == 0:
        return clean_f32.copy()

    if len(noise_f32) < len(clean_f32):
        reps = int(np.ceil(len(clean_f32) / max(1, len(noise_f32))))
        noise_seg = np.tile(noise_f32, reps)[: len(clean_f32)]
    else:
        noise_seg = noise_f32[: len(clean_f32)]

    p_sig = float(np.mean(clean_f32 ** 2) + 1e-12)
    p_noi = float(np.mean(noise_seg ** 2) + 1e-12)
    target_snr = float(snr_db)
    scale = np.sqrt(p_sig / (p_noi * (10.0 ** (target_snr / 10.0))))
    mixed = clean_f32 + scale * noise_seg
    peak = float(np.max(np.abs(mixed)))
    return (mixed / peak * 0.98).astype(np.float32) if peak > 0.98 else mixed.astype(np.float32)


def measure_empirical_snr_db(clean_pcm: np.ndarray, mixed_or_noise_pcm: np.ndarray, is_noise_only: bool = True) -> float:
    """Kiểm chứng ngược mức SNR (dB) thực tế giữa tín hiệu sạch và tín hiệu nhiễu."""
    c = np.asarray(clean_pcm, dtype=np.float64).reshape(-1)
    m = np.asarray(mixed_or_noise_pcm, dtype=np.float64).reshape(-1)[: len(c)]
    noise = m if is_noise_only else (m - c)
    p_s = float(np.mean(c ** 2) + 1e-12)
    p_n = float(np.mean(noise ** 2) + 1e-12)
    return round(10.0 * float(np.log10(p_s / p_n)), 2)


def generate_benchmark_noise_track(
    num_samples: int,
    noise_type: str = "musan_babble_30spk",
    sample_rate: int = 16000,
    seed: int = 42,
) -> np.ndarray:
    """Tạo tín hiệu nhiễu chuẩn hóa theo phổ đặc trưng (Babble 30 người, Music, Natural, 1-Spk Interferer)
    dùng khi test offline trên Laptop CPU chưa gắn ổ cứng chứa bộ MUSAN gốc (~11 GB).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)

    if noise_type == "musan_babble_30spk":
        # Chồng 30 luồng dao động điều biên tần số tiếng nói (120Hz - 3400Hz) mô phỏng đám đông hội thảo
        babble = np.zeros(num_samples, dtype=np.float32)
        for spk in range(30):
            f0 = rng.uniform(110.0, 260.0)
            mod_rate = rng.uniform(2.5, 5.5)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            env = 0.5 * (1.0 + np.sin(2.0 * np.pi * mod_rate * t + phase))
            carrier = (
                np.sin(2.0 * np.pi * f0 * t + phase)
                + 0.5 * np.sin(2.0 * np.pi * 2.3 * f0 * t)
                + 0.25 * rng.standard_normal(num_samples).astype(np.float32)
            )
            babble += env.astype(np.float32) * carrier.astype(np.float32)
        noise = babble
    elif noise_type == "musan_music":
        # Hòa âm hợp âm nền liên tục
        freqs = [220.0, 277.18, 329.63, 440.0, 659.25]
        noise = sum(np.sin(2.0 * np.pi * f * t) for f in freqs).astype(np.float32)
        noise += 0.15 * rng.standard_normal(num_samples).astype(np.float32)
    elif noise_type == "lrs3_interferer_1spk":
        # 1 người nói chen bên cạnh có nhịp ngắt câu rõ rệt (kiểm tra Active Speaker Isolation)
        env = np.clip(np.sin(2.0 * np.pi * 3.2 * t) * 1.6, 0.0, 1.0)
        formants = np.sin(2.0 * np.pi * 185.0 * t) + 0.6 * np.sin(2.0 * np.pi * 720.0 * t)
        noise = (env * formants + 0.1 * rng.standard_normal(num_samples)).astype(np.float32)
    else:
        # musan_natural: nhiễu hồng (1/f) mô phỏng gió / điều hòa phòng họp
        white = rng.standard_normal(num_samples)
        spec = np.fft.rfft(white)
        freqs = np.linspace(1.0, sample_rate / 2.0, len(spec))
        pink_spec = spec / np.sqrt(freqs)
        noise = np.fft.irfft(pink_spec, n=num_samples).astype(np.float32)

    peak = float(np.max(np.abs(noise)) + 1e-8)
    return (noise / peak * 0.5).astype(np.float32)


def simulate_visual_occlusion(
    mouth_frames: np.ndarray,
    occlusion_ratio: float = 0.0,
    mode: str = "zero_frame",
    seed: int = 42,
) -> np.ndarray:
    """Giả lập mất/che khuất khung hình miệng [T, H, W] (hoặc [T, H, W, C]) ở tỷ lệ 0.0 -> 1.0.

    Hỗ trợ đầy đủ các chế độ của Thực nghiệm 2 (configs/experiment_grid.yaml):
      - 'zero_frame' / 'zero_frame_head_turn': Mất hoàn toàn vùng mặt khi diễn giả quay đầu nhìn slide.
      - 'gaussian_blur_sigma5': Mất nét / nhòe khẩu hình nặng (Gaussian Blur sigma=5).
      - 'mouth_box_mask': Micro cầm tay hoặc bàn tay che chính giữa vùng môi.
      - 'random_noise': Nhiễu cảm biến camera ánh sáng yếu.
    """
    out = np.asarray(mouth_frames).copy()
    total_frames = out.shape[0]
    n_occ = int(round(total_frames * max(0.0, min(1.0, float(occlusion_ratio)))))
    if n_occ == 0 or total_frames == 0:
        return out

    # Đặt đoạn che liên tục ở giữa câu (mô phỏng diễn giả quay đầu nhìn slide hoặc đưa micro che miệng)
    start_idx = max(0, (total_frames - n_occ) // 2)
    end_idx = min(total_frames, start_idx + n_occ)
    rng = np.random.default_rng(seed)

    if mode in ("zero_frame", "zero_frame_head_turn"):
        out[start_idx:end_idx] = 0
    elif mode == "mouth_box_mask":
        h, w = out.shape[1], out.shape[2]
        out[start_idx:end_idx, h // 4 : 3 * h // 4, w // 6 : 5 * w // 6] = 0
    elif mode == "gaussian_blur_sigma5":
        for idx in range(start_idx, end_idx):
            blurred = cv2.GaussianBlur(out[idx], (21, 21), sigmaX=5.0, sigmaY=5.0)
            # Làm phẳng nhẹ tương phản mô phỏng mất hội tụ ống kính / che mờ
            mean_v = float(np.mean(blurred))
            out[idx] = np.clip(0.35 * (blurred.astype(np.float32) - mean_v) + mean_v, 0, 255).astype(out.dtype)
    else:
        out[start_idx:end_idx] = rng.integers(0, 60, size=out[start_idx:end_idx].shape, dtype=out.dtype)
    return out


def load_wav_mono_16k(wav_path: str, target_sr: int = 16000) -> np.ndarray:
    """Đọc file .wav bất kỳ và chuẩn hóa về float32 mono [-1, 1] ở đúng 16,000 Hz."""
    sr, arr = wavfile.read(wav_path)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    pcm = arr.astype(np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        max_int = float(np.iinfo(arr.dtype).max)
        pcm = pcm / max_int
    elif float(np.max(np.abs(pcm)) if len(pcm) else 0.0) > 1.5:
        pcm = pcm / 32768.0
    if sr != target_sr and len(pcm) > 0:
        g = int(np.gcd(sr, target_sr))
        pcm = resample_poly(pcm, target_sr // g, sr // g).astype(np.float32)
    return pcm


def load_video_frames_25fps(video_path: str, target_fps: float = 25.0) -> List[np.ndarray]:
    """Đọc file video .mp4 và nội suy chỉ số khung hình về đúng tốc độ chuẩn 25 fps của LRS3-TED."""
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 1.0 or np.isnan(src_fps):
        src_fps = target_fps

    raw_frames: List[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        raw_frames.append(frame)
    cap.release()

    if not raw_frames or abs(src_fps - target_fps) < 0.2:
        return raw_frames

    duration_sec = len(raw_frames) / src_fps
    target_count = max(1, int(round(duration_sec * target_fps)))
    indices = np.clip(np.round(np.linspace(0, len(raw_frames) - 1, target_count)).astype(int), 0, len(raw_frames) - 1)
    return [raw_frames[i] for i in indices]
