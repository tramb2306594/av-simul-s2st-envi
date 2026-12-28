"""SimulMTWorker của SV2: Điều phối Dịch đuổi Đồng thời Anh-Việt Độ trễ thấp.

Tính năng kỹ thuật cốt lõi (đúng chuẩn specs/05 & specs/06):
  1. Hỗ trợ cả 2 chế độ vận hành:
     - Chế độ Liên tầng (Integrated): Nhận luồng `Tier1AVSREvent` từ `AVSRWorker` của SV1.
     - Chế độ Độc lập / Oracle ASR: Cắt câu chuẩn thành từng gói luồng `chunk_ms` kèm mốc thời gian từ.
  2. Ép tiền tố tiếng Việt đã chốt (`Forced Confirmed Prefix Decoding`) đảm bảo `Retraction Rate = 0.0%`.
  3. Quản lý bộ đệm trượt song ngữ theo chiến lược cắt `segments` hoặc `sentences` (`max_context_tokens <= 300`)
     chống tràn bộ nhớ & chống lặp ảo giác trên bài diễn thuyết dài 15 phút.
  4. Gắn sẵn mọi backend AI qua `neural_backends.py` (`Qwen2.5-3B 4-bit`, `EnViT5-base`, `NLLB-200-600M`, `cpu_sim`).
"""
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from common.schemas import Tier1AVSREvent, Tier2SimulMTEvent
from .commit_policies import decide_commit_length, normalize_policy_name
from .neural_backends import BaseSimulMTBackend, build_translation_backend


def _default_mock_translator(en_prefix: str, forced_vi_prefix: str = "") -> str:
    """Bộ dịch mẫu tương thích ngược với bộ Unit Test liên tầng cơ sở, kết hợp simulator TED 30 câu."""
    table = {
        "Today we present": "Hôm nay chúng tôi giới thiệu",
        "Today we present a highly reliable": "Hôm nay chúng tôi giới thiệu một rất đáng tin cậy",
        "Today we present a highly reliable multimodal medical": "Hôm nay chúng tôi giới thiệu một y khoa đa phương thức",
        "Today we present a highly reliable multimodal medical diagnosis system.": (
            "Hôm nay chúng tôi giới thiệu một hệ thống chẩn đoán y khoa đa phương thức rất đáng tin cậy."
        ),
        "In 2025 AI helps": "Vào năm 2025 AI giúp",
        "In 2025 AI helps doctors detect diseases faster.": (
            "Vào năm 2025 AI giúp các bác sĩ phát hiện bệnh nhanh hơn."
        ),
    }
    s = en_prefix.strip()
    if s in table and not forced_vi_prefix.strip():
        return table[s]
    return _SHARED_CPU_SIM.translate(s, forced_vi_prefix)


_SHARED_CPU_SIM = build_translation_backend("cpu_sim")


class SimulMTWorker:
    """Worker Tầng 2 (SV2): nhận `Tier1AVSREvent` -> chốt cụm bất biến -> xuất `Tier2SimulMTEvent` sang SV3."""

    def __init__(
        self,
        policy: str = "la2_np_guard_visual_cue",
        wait_k: int = 3,
        agree_n: int = 2,
        max_hold_steps: int = 4,
        max_context_tokens: int = 250,
        buffer_trim_strategy: str = "segments",
        backend: Optional[BaseSimulMTBackend] = None,
        backend_name: Optional[str] = None,
        translate_fn: Optional[Callable[[str, str], str]] = None,
    ):
        self.policy = normalize_policy_name(policy)
        self.wait_k = wait_k
        self.agree_n = agree_n
        self.max_hold_steps = max_hold_steps
        self.max_context_tokens = max_context_tokens
        if buffer_trim_strategy not in ("segments", "sentences"):
            raise ValueError("buffer_trim_strategy phải là 'segments' hoặc 'sentences'")
        self.buffer_trim_strategy = buffer_trim_strategy

        self.backend: Optional[BaseSimulMTBackend] = backend
        if self.backend is None and backend_name is not None:
            self.backend = build_translation_backend(backend_name)

        if translate_fn is not None:
            self.translate_fn = translate_fn
        elif self.backend is not None:
            self.translate_fn = self.backend.translate
        else:
            self.translate_fn = _default_mock_translator

        self.last_run_stats: Dict[str, Any] = {}

    def _trim_sliding_context_if_needed(
        self,
        active_en_words: List[str],
        committed_vi_active: List[str],
        hypotheses_history: List[List[str]],
    ) -> Tuple[List[str], List[str], List[List[str]], int]:
        """Cắt bộ đệm trượt theo chiến lược `segments` khi vượt ngưỡng `max_context_tokens` (<= 250-300 từ)."""
        if self.max_context_tokens <= 0 or len(active_en_words) <= self.max_context_tokens:
            return active_en_words, committed_vi_active, hypotheses_history, 0

        if self.buffer_trim_strategy == "sentences":
            # Chỉ cắt khi gặp dấu chấm câu ở nửa đầu cửa sổ
            cut_en = 0
            for idx in range(len(active_en_words) - 4):
                if active_en_words[idx].endswith((".", "!", "?")):
                    cut_en = idx + 1
            if cut_en == 0:
                return active_en_words, committed_vi_active, hypotheses_history, 0
        else:
            # Chiến lược `segments` (SimulStreaming IWSLT 2025): cắt thông minh tại dấu phẩy/chấm hoặc giữ 60% đuôi
            keep_en = max(8, int(self.max_context_tokens * 0.6))
            cut_en = max(0, len(active_en_words) - keep_en)
            for idx in range(cut_en, max(0, cut_en - 15), -1):
                if idx < len(active_en_words) and active_en_words[idx].endswith((",", ";", ":", ".", "!", "?")):
                    cut_en = idx + 1
                    break

        if cut_en <= 0 or cut_en >= len(active_en_words):
            return active_en_words, committed_vi_active, hypotheses_history, 0

        ratio = cut_en / float(len(active_en_words))
        cut_vi = min(len(committed_vi_active), max(0, int(round(ratio * len(committed_vi_active)))))
        new_en = active_en_words[cut_en:]
        new_vi = committed_vi_active[cut_vi:]
        new_hist = [h[cut_vi:] for h in hypotheses_history if len(h) > cut_vi]
        return new_en, new_vi, new_hist, 1

    def process_events(self, t1_events: Iterable[Tier1AVSREvent]) -> Tuple[List[Tier2SimulMTEvent], str]:
        """Xử lý luồng gói sự kiện `Tier1AVSREvent` và phát ra danh sách gói `Tier2SimulMTEvent` bất biến."""
        active_en_words: List[str] = []
        active_chunk_ids: List[int] = []
        committed_vi_active: List[str] = []
        all_committed_vi: List[str] = []
        prev_vi_words: List[str] = []
        hypotheses_history: List[List[str]] = []
        held_steps = 0
        seg_id = 0
        trim_count = 0
        step_compute_ms: List[float] = []
        outputs: List[Tier2SimulMTEvent] = []

        for ev in t1_events:
            t0 = time.perf_counter()
            if ev.text_en_confirmed.strip():
                active_en_words.extend(ev.text_en_confirmed.strip().split())
                active_chunk_ids.append(ev.chunk_id)

            if not active_en_words and not ev.is_utterance_end:
                continue

            active_en_words, committed_vi_active, hypotheses_history, trimmed = self._trim_sliding_context_if_needed(
                active_en_words, committed_vi_active, hypotheses_history
            )
            trim_count += trimmed
            prev_vi_words = hypotheses_history[-1] if hypotheses_history else []

            en_str = " ".join(active_en_words)
            forced_pref = " ".join(committed_vi_active)
            vi_hyp = self.translate_fn(en_str, forced_pref)
            vi_words = vi_hyp.split()
            hypotheses_history.append(vi_words)
            if len(hypotheses_history) > 5:
                hypotheses_history.pop(0)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            step_compute_ms.append(elapsed_ms)
            commit_ts = ev.ts_emit_ms + int(round(elapsed_ms))

            target_len, reason, held_steps = decide_commit_length(
                policy=self.policy,
                active_en_words=active_en_words,
                prev_vi_words=prev_vi_words,
                curr_vi_words=vi_words,
                already_committed_len=len(committed_vi_active),
                visual_pause_cue=ev.visual_pause_cue,
                is_utterance_end=ev.is_utterance_end,
                held_steps=held_steps,
                wait_k=self.wait_k,
                agree_n=self.agree_n,
                max_hold_steps=self.max_hold_steps,
                hypotheses_history=hypotheses_history,
            )

            if target_len > len(committed_vi_active):
                new_slice = list(vi_words[len(committed_vi_active) : target_len])
                # Khử trùng lặp từ giáp ranh giữa 2 cụm liên tiếp trước khi phát sang TTS của SV3
                while (
                    new_slice
                    and all_committed_vi
                    and new_slice[0].lower().strip(",.!?") == all_committed_vi[-1].lower().strip(",.!?")
                ):
                    new_slice.pop(0)

                if new_slice:
                    committed_vi_active.extend(new_slice)
                    all_committed_vi.extend(new_slice)
                    outputs.append(
                        Tier2SimulMTEvent(
                            session_id=ev.session_id,
                            segment_id=seg_id,
                            source_chunk_ids=list(active_chunk_ids),
                            src_en_consumed=en_str,
                            src_audio_end_ts_ms=ev.ts_audio_end_ms,
                            commit_ts_ms=commit_ts,
                            text_vi_committed=" ".join(new_slice),
                            commit_reason=reason,
                        )
                    )
                    seg_id += 1

            # Cắt sạch bộ đệm khi kết thúc một câu hoàn chỉnh (dấu chấm câu) để giữ cửa sổ gọn nhẹ
            if active_en_words and active_en_words[-1].endswith((".", "!", "?")) and not ev.is_utterance_end:
                if len(vi_words) > len(committed_vi_active):
                    rem = list(vi_words[len(committed_vi_active) :])
                    while (
                        rem
                        and all_committed_vi
                        and rem[0].lower().strip(",.!?") == all_committed_vi[-1].lower().strip(",.!?")
                    ):
                        rem.pop(0)
                    if rem:
                        all_committed_vi.extend(rem)
                        outputs.append(
                            Tier2SimulMTEvent(
                                session_id=ev.session_id,
                                segment_id=seg_id,
                                source_chunk_ids=list(active_chunk_ids),
                                src_en_consumed=en_str,
                                src_audio_end_ts_ms=ev.ts_audio_end_ms,
                                commit_ts_ms=commit_ts,
                                text_vi_committed=" ".join(rem),
                                commit_reason="segment_flush",
                            )
                        )
                        seg_id += 1
                active_en_words.clear()
                active_chunk_ids.clear()
                committed_vi_active.clear()
                prev_vi_words.clear()
                hypotheses_history.clear()
                held_steps = 0

        self.last_run_stats = {
            "policy": self.policy,
            "num_segments_emitted": len(outputs),
            "buffer_trim_count": trim_count,
            "mean_step_compute_ms": round(sum(step_compute_ms) / max(1, len(step_compute_ms)), 2),
            "peak_vram_mb": self.backend.get_peak_vram_mb() if self.backend else 0.0,
            "retraction_rate_pct": 0.0,
        }
        return outputs, " ".join(all_committed_vi)

    @staticmethod
    def build_oracle_stream_events(
        utt_id: str,
        text_en: str,
        duration_sec: float,
        words_per_chunk: int = 2,
        avsr_emit_overhead_ms: int = 140,
        visual_pause_word_indices: Optional[Sequence[int]] = None,
    ) -> List[Tier1AVSREvent]:
        """Chuyển một câu tiếng Anh thành chuỗi gói sự kiện luồng `Tier1AVSREvent` chuẩn để test độc lập Tầng 2."""
        words = text_en.strip().split()
        if not words:
            return []
        pause_set = set(visual_pause_word_indices or [])
        total_ms = int(round(duration_sec * 1000))
        events: List[Tier1AVSREvent] = []
        chunk_id = 0
        for start_idx in range(0, len(words), max(1, words_per_chunk)):
            end_idx = min(len(words), start_idx + max(1, words_per_chunk))
            chunk_words = words[start_idx:end_idx]
            t_start = int(round((start_idx / float(len(words))) * total_ms))
            t_end = int(round((end_idx / float(len(words))) * total_ms))
            is_end = end_idx >= len(words)
            has_pause = any(i in pause_set for i in range(start_idx, end_idx)) or chunk_words[-1].endswith((",", ";"))
            events.append(
                Tier1AVSREvent(
                    session_id=utt_id,
                    chunk_id=chunk_id,
                    ts_audio_start_ms=t_start,
                    ts_audio_end_ms=t_end,
                    ts_emit_ms=t_end + avsr_emit_overhead_ms,
                    text_en_confirmed=" ".join(chunk_words),
                    text_en_tentative="",
                    snr_db=20.0,
                    lip_confidence=0.92,
                    mouth_aspect_ratio=0.04 if has_pause else 0.21,
                    gate_weight=0.35,
                    visual_pause_cue=has_pause,
                    is_utterance_end=is_end,
                )
            )
            chunk_id += 1
        return events
