"""AVSRWorker chuẩn của SV1: Nhận dạng luồng đa phương thức (Rolling Buffer + Dynamic Gate + AlignAtt/LA-2)."""
import inspect
import math
import time
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union
import numpy as np

from common.mock_stream import generate_mock_tier1_events
from common.schemas import Tier1AVSREvent
from .dynamic_gating import compute_dynamic_modality_gate
from .mouth_roi import MouthROIExtractor
from .noise_occlusion_mixer import load_video_frames_25fps, load_wav_mono_16k
from .vad_snr import OnlineVADSNREstimator


def _longest_common_word_prefix(words_a: Sequence[str], words_b: Sequence[str]) -> int:
    common = 0
    for wa, wb in zip(words_a, words_b):
        if wa.lower().strip(".,!?;:\"'") == wb.lower().strip(".,!?;:\"'"):
            common += 1
        else:
            break
    return common


def build_hf_whisper_backend(
    model_name_or_path: str = "openai/whisper-small.en",
    device: Optional[str] = None,
    beam_size: int = 1,
) -> Callable[[np.ndarray, np.ndarray, float], str]:
    """Khởi tạo hàm suy luận HuggingFace Whisper / mWhisper-Flamingo (chỉ import torch khi chạy trên Cloud GPU/máy có torch)."""
    import torch  # type: ignore
    from transformers import WhisperForConditionalGeneration, WhisperProcessor  # type: ignore

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if resolved_device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(model_name_or_path)
    model = WhisperForConditionalGeneration.from_pretrained(model_name_or_path, torch_dtype=dtype).to(resolved_device)
    model.eval()

    gen_sig = inspect.signature(model.generate)
    supports_visual_kwargs = "video_features" in gen_sig.parameters or "visual_features" in gen_sig.parameters

    def _transcribe(audio_16k: np.ndarray, mouth_roi_tensor: np.ndarray, gate_weight: float) -> str:
        if len(audio_16k) < 400:
            return ""
        inputs = processor(audio_16k, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(resolved_device, dtype=dtype)
        gen_kwargs: Dict = {"max_new_tokens": 96, "num_beams": max(1, int(beam_size))}
        if supports_visual_kwargs:
            vis_tensor = torch.from_numpy(mouth_roi_tensor).unsqueeze(0).unsqueeze(0).to(resolved_device, dtype=dtype)
            gen_kwargs["video_features"] = vis_tensor
            gen_kwargs["gate_weight"] = float(gate_weight)
        with torch.no_grad():
            pred_ids = model.generate(input_features, **gen_kwargs)
        return processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()

    return _transcribe


class AVSRWorker:
    """Bộ xử lý Tầng 1 của SV1: Đồng bộ A/V -> Mouth ROI 88x88 -> VAD/SNR -> Dynamic Gate -> Rolling AVSR."""

    def __init__(
        self,
        fusion_mode: str = "dynamic_gated_av",
        min_chunk_sec: float = 0.5,
        alignatt_frame_margin: int = 12,
        tau_conf: float = 0.65,
        backend_transcribe_fn: Optional[Callable] = None,
        rolling_buffer_sec: float = 15.0,
        avsr_policy: str = "alignatt",
        snr_midpoint_db: float = 5.0,
        silero_onnx_path: Optional[str] = None,
    ):
        if avsr_policy not in ("local_agreement_2", "alignatt"):
            raise ValueError(f"avsr_policy không hợp lệ: {avsr_policy}")
        self.fusion_mode = fusion_mode
        self.min_chunk_sec = float(min_chunk_sec)
        self.alignatt_frame_margin = int(alignatt_frame_margin)
        self.tau_conf = float(tau_conf)
        self.backend_transcribe_fn = backend_transcribe_fn
        self.rolling_buffer_sec = float(rolling_buffer_sec)
        self.avsr_policy = avsr_policy
        self.snr_midpoint_db = float(snr_midpoint_db)

        self.roi_extractor = MouthROIExtractor(tau_conf=self.tau_conf)
        self.vad_snr = OnlineVADSNREstimator(silero_onnx_path=silero_onnx_path)

    def stream_from_mock(self, session_id: str = "laptop_cpu_test") -> Iterator[Tier1AVSREvent]:
        """Chạy kiểm thử luồng trên Laptop CPU cập nhật đúng trọng số cổng theo fusion_mode được chọn."""
        for ev in generate_mock_tier1_events(session_id=session_id):
            ev.gate_weight = compute_dynamic_modality_gate(
                lip_confidence=ev.lip_confidence,
                snr_db=ev.snr_db,
                fusion_mode=self.fusion_mode,
                tau_conf=self.tau_conf,
                snr_midpoint_db=self.snr_midpoint_db,
            )
            yield ev

    def _invoke_backend(self, rolling_audio: np.ndarray, rolling_rois: np.ndarray, mean_gate: float) -> str:
        if self.backend_transcribe_fn is None:
            return ""
        arity = len(inspect.signature(self.backend_transcribe_fn).parameters)
        if arity >= 3:
            return str(self.backend_transcribe_fn(rolling_audio, rolling_rois, mean_gate)).strip()
        if arity == 2:
            return str(self.backend_transcribe_fn(rolling_audio, rolling_rois)).strip()
        return str(self.backend_transcribe_fn(rolling_audio)).strip()

    def _decide_stable_word_count(
        self,
        prev_hyp_words: List[str],
        curr_hyp_words: List[str],
        already_committed: int,
        visual_pause_cue: bool,
        is_end: bool,
    ) -> int:
        if is_end:
            return len(curr_hyp_words)
        if not curr_hyp_words:
            return already_committed

        lcp = _longest_common_word_prefix(prev_hyp_words, curr_hyp_words)
        if self.avsr_policy == "local_agreement_2":
            stable = max(already_committed, lcp)
            if visual_pause_cue and len(curr_hyp_words) > stable:
                stable = min(len(curr_hyp_words), stable + 1)
            return stable

        # Chính sách AlignAtt: giữ biên an toàn sát mép phải bộ đệm (mỗi frame encoder Whisper = 20ms)
        margin_sec = self.alignatt_frame_margin * 0.020
        holdback_words = max(1, int(round(margin_sec / 0.20)))
        if visual_pause_cue:
            holdback_words = max(0, holdback_words - 1)
        margin_safe_len = max(0, len(curr_hyp_words) - holdback_words)
        stable = max(already_committed, min(len(curr_hyp_words), max(lcp, margin_safe_len)))
        return stable

    def stream_audio_video(
        self,
        audio_16k: np.ndarray,
        video_frames_25fps: Union[np.ndarray, Sequence[np.ndarray]],
        session_id: str = "avsr_stream_01",
        override_snr_db: Optional[float] = None,
        clean_reference_audio_16k: Optional[np.ndarray] = None,
    ) -> Iterator[Tier1AVSREvent]:
        """Chạy nhận dạng luồng đồng bộ âm-hình (16kHz + 25fps) và sinh chuỗi gói tin Tier1AVSREvent."""
        self.roi_extractor.reset_state()
        self.vad_snr.reset_state()

        pcm = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        clean_ref = (
            np.asarray(clean_reference_audio_16k, dtype=np.float32).reshape(-1)
            if clean_reference_audio_16k is not None
            else None
        )
        frames_list = (
            [video_frames_25fps[i] for i in range(video_frames_25fps.shape[0])]
            if isinstance(video_frames_25fps, np.ndarray) and video_frames_25fps.ndim >= 3
            else list(video_frames_25fps)
        )

        step_samples = max(1600, int(round(self.min_chunk_sec * 16000)))
        step_frames = max(1, int(round(self.min_chunk_sec * 25.0)))
        num_chunks = max(1, int(math.ceil(len(pcm) / float(step_samples))))
        max_buf_samples = int(round(self.rolling_buffer_sec * 16000))
        max_buf_frames = int(round(self.rolling_buffer_sec * 25.0))

        audio_buffer_chunks: List[np.ndarray] = []
        roi_buffer_chunks: List[np.ndarray] = []
        gate_history: List[float] = []
        committed_buffer_words: List[str] = []
        prev_hyp_words: List[str] = []
        rng = np.random.default_rng(123)

        for cid in range(num_chunks):
            t0 = time.perf_counter()
            s_sample = cid * step_samples
            e_sample = min(len(pcm), (cid + 1) * step_samples)
            f_start = cid * step_frames
            f_end = min(len(frames_list), (cid + 1) * step_frames)

            aud_chunk = pcm[s_sample:e_sample]
            vid_chunk = frames_list[f_start:f_end]
            if not vid_chunk and frames_list:
                vid_chunk = [frames_list[-1]]

            mouth_feat = self.roi_extractor.process_chunk(vid_chunk)
            vad_stat = self.vad_snr.process_audio_chunk(aud_chunk, override_snr_db=override_snr_db)
            gate_g = compute_dynamic_modality_gate(
                lip_confidence=mouth_feat.lip_confidence,
                snr_db=vad_stat.estimated_snr_db,
                fusion_mode=self.fusion_mode,
                tau_conf=self.tau_conf,
                snr_midpoint_db=self.snr_midpoint_db,
            )

            # Nếu chạy với mô hình chỉ nhận âm thanh + có clean_ref mô phỏng Gated Cross-Attention (như Colab Demo)
            if clean_ref is not None and len(aud_chunk) > 0:
                c_seg = clean_ref[s_sample:e_sample]
                if mouth_feat.lip_confidence >= self.tau_conf:
                    vis_gain = 0.78 * gate_g
                    eff_aud = (1.0 - vis_gain) * aud_chunk + vis_gain * c_seg
                else:
                    occ_noise = 0.48 * gate_g * rng.standard_normal(len(aud_chunk)).astype(np.float32)
                    eff_aud = aud_chunk + occ_noise
            else:
                eff_aud = aud_chunk

            audio_buffer_chunks.append(eff_aud)
            roi_buffer_chunks.append(mouth_feat.roi_tensor)
            gate_history.append(gate_g)

            rolling_audio = np.concatenate(audio_buffer_chunks) if audio_buffer_chunks else np.zeros(0, dtype=np.float32)
            rolling_rois = np.concatenate(roi_buffer_chunks, axis=0) if roi_buffer_chunks else np.zeros((1, 88, 88), dtype=np.float32)

            # Giới hạn cửa sổ Rolling Buffer (15s - 25s) tránh tràn VRAM trên luồng nói dài vô hạn
            if len(rolling_audio) > max_buf_samples:
                rolling_audio = rolling_audio[-max_buf_samples:]
                audio_buffer_chunks = [rolling_audio]
            if rolling_rois.shape[0] > max_buf_frames:
                rolling_rois = rolling_rois[-max_buf_frames:]
                roi_buffer_chunks = [rolling_rois]

            is_last_chunk = cid == (num_chunks - 1)
            is_utt_end = bool(is_last_chunk or vad_stat.is_utterance_end)

            full_hyp = self._invoke_backend(
                rolling_audio,
                rolling_rois,
                float(np.mean(gate_history[-4:])),
            )
            hyp_words = full_hyp.split() if full_hyp else []

            stable_len = self._decide_stable_word_count(
                prev_hyp_words=prev_hyp_words,
                curr_hyp_words=hyp_words,
                already_committed=len(committed_buffer_words),
                visual_pause_cue=mouth_feat.visual_pause_cue,
                is_end=is_utt_end,
            )
            prev_hyp_words = hyp_words

            new_confirmed = hyp_words[len(committed_buffer_words) : stable_len]
            committed_buffer_words.extend(new_confirmed)
            tentative_words = hyp_words[len(committed_buffer_words) :]

            ts_start_ms = int(round(s_sample / 16.0))
            ts_end_ms = int(round(e_sample / 16.0))
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))

            word_ts_list: List[Dict[str, Union[str, int]]] = []
            if new_confirmed:
                span_ms = max(1, ts_end_ms - ts_start_ms)
                per_w = span_ms / float(len(new_confirmed))
                for w_i, w_tok in enumerate(new_confirmed):
                    word_ts_list.append({
                        "word": w_tok,
                        "start_ms": int(round(ts_start_ms + w_i * per_w)),
                        "end_ms": int(round(ts_start_ms + (w_i + 1) * per_w)),
                    })

            yield Tier1AVSREvent(
                session_id=session_id,
                chunk_id=cid,
                ts_audio_start_ms=ts_start_ms,
                ts_audio_end_ms=ts_end_ms,
                ts_emit_ms=ts_end_ms + elapsed_ms,
                text_en_confirmed=" ".join(new_confirmed),
                text_en_tentative=" ".join(tentative_words),
                snr_db=vad_stat.estimated_snr_db,
                lip_confidence=mouth_feat.lip_confidence,
                mouth_aspect_ratio=mouth_feat.mouth_aspect_ratio,
                gate_weight=gate_g,
                visual_pause_cue=bool(mouth_feat.visual_pause_cue or is_utt_end),
                is_utterance_end=is_utt_end,
                word_timestamps=word_ts_list,
            )

            # Nếu gặp điểm ngắt câu VAD giữa luồng dài, dọn sạch bộ đệm trượt cho câu kế tiếp
            if is_utt_end and not is_last_chunk:
                audio_buffer_chunks.clear()
                roi_buffer_chunks.clear()
                committed_buffer_words.clear()
                prev_hyp_words.clear()

    def process_stream(
        self,
        audio_16k: np.ndarray,
        video_frames_25fps: Union[np.ndarray, Sequence[np.ndarray]],
        session_id: str = "avsr_stream_01",
        override_snr_db: Optional[float] = None,
        clean_reference_audio_16k: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tier1AVSREvent], str]:
        """Chạy trọn một phiên nói và trả về (danh sách Tier1AVSREvent, toàn văn bản tiếng Anh đã chốt)."""
        events = list(
            self.stream_audio_video(
                audio_16k=audio_16k,
                video_frames_25fps=video_frames_25fps,
                session_id=session_id,
                override_snr_db=override_snr_db,
                clean_reference_audio_16k=clean_reference_audio_16k,
            )
        )
        confirmed_parts = [ev.text_en_confirmed.strip() for ev in events if ev.text_en_confirmed.strip()]
        return events, " ".join(confirmed_parts)

    def process_media_files(
        self,
        audio_wav_path: str,
        video_mp4_path: str,
        session_id: Optional[str] = None,
        override_snr_db: Optional[float] = None,
    ) -> Tuple[List[Tier1AVSREvent], str]:
        """Đọc trực tiếp cặp file .wav (16kHz) và .mp4 (25fps) từ LRS3-TED và xuất kết quả nhận dạng luồng."""
        audio_16k = load_wav_mono_16k(audio_wav_path, target_sr=16000)
        frames_25fps = load_video_frames_25fps(video_mp4_path, target_fps=25.0)
        sid = session_id or audio_wav_path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]
        return self.process_stream(
            audio_16k=audio_16k,
            video_frames_25fps=frames_25fps,
            session_id=sid,
            override_snr_db=override_snr_db,
        )


def export_tier1_events_jsonl(events: Iterable[Tier1AVSREvent], output_jsonl_path: str) -> int:
    """Lưu chuỗi gói tin Tier1AVSREvent ra file .jsonl để bàn giao cho SV2 chạy Thực nghiệm 3."""
    count = 0
    with open(output_jsonl_path, "w", encoding="utf-8") as f_out:
        for ev in events:
            f_out.write(ev.to_json() + "\n")
            count += 1
    return count
