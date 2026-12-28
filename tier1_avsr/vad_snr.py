"""Bộ lọc khoảng lặng VAD (Silero ONNX / Adaptive Energy) & Ước lượng SNR tức thời cho Tầng 1 (SV1)."""
from dataclasses import dataclass
import os
from typing import Optional
import numpy as np


@dataclass
class VADSNRChunkStatus:
    """Trạng thái âm thanh và nhiễu nền đo được trên từng chunk 16kHz."""
    is_speech: bool
    speech_frame_ratio: float
    estimated_snr_db: float
    trailing_silence_ms: float
    is_utterance_end: bool


class OnlineVADSNREstimator:
    """Theo dõi hoạt động giọng nói (VAD) và ước lượng tỷ số tín hiệu trên nhiễu SNR (dB) trực tuyến.

    - Nếu cung cấp file `silero_vad.onnx`, tự động chạy Silero VAD v5 qua `onnxruntime`.
    - Nếu không có file trọng số ngoài, sử dụng bộ VAD năng lượng thích ứng kết hợp độ phẳng phổ
      (Adaptive Energy + Spectral Flatness) chạy độc lập 100% trên CPU.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 40,
        min_silence_ms: int = 500,
        speech_pad_ms: int = 100,
        vad_threshold: float = 0.50,
        initial_noise_rms: float = 0.008,
        silero_onnx_path: Optional[str] = None,
    ):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.min_silence_ms = float(min_silence_ms)
        self.speech_pad_ms = float(speech_pad_ms)
        self.vad_threshold = vad_threshold

        self._noise_power_ema = float(initial_noise_rms ** 2)
        self._speech_power_ema = float((initial_noise_rms * 5.0) ** 2)
        self._noise_initialized = False
        self._has_spoken_in_utterance = False
        self._trailing_silence_ms = 0.0

        self._ort_session = None
        self._silero_state = None
        if silero_onnx_path and os.path.isfile(silero_onnx_path):
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                self._ort_session = ort.InferenceSession(
                    silero_onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._silero_state = np.zeros((2, 1, 128), dtype=np.float32)
            except Exception:
                self._ort_session = None

    def reset_state(self) -> None:
        self._has_spoken_in_utterance = False
        self._trailing_silence_ms = 0.0
        if self._silero_state is not None:
            self._silero_state.fill(0.0)

    def _frame_is_speech_energy(self, frame: np.ndarray, power: float) -> bool:
        if power < 1e-7:
            return False
        # Độ phẳng phổ (Spectral Flatness): nhiễu trắng/babble đều phổ phẳng hơn âm hữu thanh có formant rõ
        spec = np.abs(np.fft.rfft(frame * np.hanning(len(frame)))) + 1e-10
        geo_mean = float(np.exp(np.mean(np.log(spec))))
        arith_mean = float(np.mean(spec))
        flatness = geo_mean / (arith_mean + 1e-10)

        snr_ratio = power / (self._noise_power_ema + 1e-10)
        return bool((snr_ratio >= 2.6 and flatness < 0.62) or snr_ratio >= 4.5)

    def _frame_is_speech_silero(self, frame: np.ndarray) -> bool:
        # Silero VAD v5 chuẩn nhận cửa sổ 512 mẫu @ 16kHz (32ms)
        win = 512 if self.sample_rate == 16000 else 256
        seg = frame[:win] if len(frame) >= win else np.pad(frame, (0, win - len(frame)))
        inp = {
            "input": seg[np.newaxis, :].astype(np.float32),
            "state": self._silero_state,
            "sr": np.array(self.sample_rate, dtype=np.int64),
        }
        out, new_state = self._ort_session.run(None, inp)
        self._silero_state = new_state
        return float(np.squeeze(out)) >= self.vad_threshold

    def process_audio_chunk(
        self,
        audio_chunk: np.ndarray,
        override_snr_db: Optional[float] = None,
    ) -> VADSNRChunkStatus:
        """Phân tích 1 đoạn PCM float32 [-1, 1] ở 16kHz, cập nhật ước lượng SNR và kiểm tra ngắt câu."""
        pcm = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
        if len(pcm) == 0:
            return VADSNRChunkStatus(
                is_speech=False,
                speech_frame_ratio=0.0,
                estimated_snr_db=round(float(override_snr_db if override_snr_db is not None else 0.0), 2),
                trailing_silence_ms=self._trailing_silence_ms,
                is_utterance_end=False,
            )

        n_frames = max(1, int(np.ceil(len(pcm) / self.frame_samples)))
        frame_powers = []
        frames_list = []
        for idx in range(n_frames):
            seg = pcm[idx * self.frame_samples : (idx + 1) * self.frame_samples]
            if len(seg) < self.frame_samples:
                seg = np.pad(seg, (0, self.frame_samples - len(seg)))
            frames_list.append(seg)
            frame_powers.append(float(np.mean(seg ** 2) + 1e-12))

        # Khởi tạo nền nhiễu ban đầu từ phân vị năng lượng thấp nhất của chunk đầu tiên
        if not self._noise_initialized and frame_powers:
            min_p = float(np.percentile(frame_powers, 20))
            self._noise_power_ema = max(1e-8, min_p)
            self._speech_power_ema = max(self._noise_power_ema * 4.0, float(np.percentile(frame_powers, 85)))
            self._noise_initialized = True

        speech_flags = []
        for seg, pwr in zip(frames_list, frame_powers):
            if self._ort_session is not None:
                is_sp = self._frame_is_speech_silero(seg)
            else:
                is_sp = self._frame_is_speech_energy(seg, pwr)
            speech_flags.append(is_sp)

            if is_sp:
                self._speech_power_ema = 0.80 * self._speech_power_ema + 0.20 * pwr
                self._has_spoken_in_utterance = True
                self._trailing_silence_ms = 0.0
                # Theo dõi sàn nhiễu cực tiểu chậm ngay cả khi nói liên tục (Minimum Statistics)
                if pwr < self._noise_power_ema:
                    self._noise_power_ema = 0.90 * self._noise_power_ema + 0.10 * pwr
            else:
                self._noise_power_ema = 0.85 * self._noise_power_ema + 0.15 * pwr
                if self._has_spoken_in_utterance:
                    self._trailing_silence_ms += self.frame_ms

        speech_ratio = float(np.mean(speech_flags)) if speech_flags else 0.0
        chunk_has_speech = speech_ratio >= 0.20

        if override_snr_db is not None:
            est_snr = float(override_snr_db)
        else:
            clean_est = max(1e-10, self._speech_power_ema - self._noise_power_ema)
            est_snr = 10.0 * float(np.log10(clean_est / (self._noise_power_ema + 1e-10)))
            est_snr = float(np.clip(est_snr, -15.0, 35.0))

        utt_end = bool(self._has_spoken_in_utterance and self._trailing_silence_ms >= self.min_silence_ms)
        if utt_end:
            self._has_spoken_in_utterance = False

        return VADSNRChunkStatus(
            is_speech=chunk_has_speech,
            speech_frame_ratio=round(speech_ratio, 3),
            estimated_snr_db=round(est_snr, 2),
            trailing_silence_ms=round(self._trailing_silence_ms, 1),
            is_utterance_end=utt_end,
        )
