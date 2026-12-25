"""SimulMTWorker của SV2: chạy độc lập trên CPU bằng hàm dịch giả lập/nhẹ hoặc gắn EnViT5/Qwen trên GPU."""
import time
from typing import Callable, Iterable, List, Optional, Tuple
from common.schemas import Tier1AVSREvent, Tier2SimulMTEvent
from .commit_policies import decide_commit_length


def _default_mock_translator(en_prefix: str, forced_vi_prefix: str = "") -> str:
    """Bộ dịch từ điển mẫu siêu nhẹ dùng riêng cho Unit Test trên CPU khi chưa nạp trọng số mạng nơ-ron."""
    table = [
        ("Today we present a highly reliable multimodal medical diagnosis system.",
         "Hôm nay chúng tôi giới thiệu một hệ thống chẩn đoán y khoa đa phương thức rất đáng tin cậy."),
        ("Today we present a highly reliable multimodal medical",
         "Hôm nay chúng tôi giới thiệu một y khoa đa phương thức"),
        ("Today we present a highly reliable",
         "Hôm nay chúng tôi giới thiệu một rất đáng tin cậy"),
        ("Today we present", "Hôm nay chúng tôi giới thiệu"),
        ("In 2025 AI helps doctors detect diseases faster.",
         "Vào năm 2025 AI giúp các bác sĩ phát hiện bệnh nhanh hơn."),
        ("In 2025 AI helps", "Vào năm 2025 AI giúp"),
    ]
    s = en_prefix.strip()
    for k, v in table:
        if s == k:
            return v
    return s


class SimulMTWorker:
    def __init__(
        self,
        policy: str = "la2_np_guard_visual_cue",
        wait_k: int = 3,
        max_hold_steps: int = 4,
        translate_fn: Optional[Callable[[str, str], str]] = None,
    ):
        self.policy = policy
        self.wait_k = wait_k
        self.max_hold_steps = max_hold_steps
        self.translate_fn = translate_fn or _default_mock_translator

    def process_events(self, t1_events: Iterable[Tier1AVSREvent]) -> Tuple[List[Tier2SimulMTEvent], str]:
        active_en_words: List[str] = []
        active_chunk_ids: List[int] = []
        committed_vi_active: List[str] = []
        all_committed_vi: List[str] = []
        prev_vi_words: List[str] = []
        held_steps = 0
        seg_id = 0
        outputs: List[Tier2SimulMTEvent] = []

        for ev in t1_events:
            t0 = time.perf_counter()
            if ev.text_en_confirmed.strip():
                active_en_words.extend(ev.text_en_confirmed.strip().split())
                active_chunk_ids.append(ev.chunk_id)

            if not active_en_words and not ev.is_utterance_end:
                continue

            en_str = " ".join(active_en_words)
            forced_pref = " ".join(committed_vi_active)
            vi_hyp = self.translate_fn(en_str, forced_pref)
            vi_words = vi_hyp.split()
            compute_ms = int((time.perf_counter() - t0) * 1000)
            commit_ts = ev.ts_emit_ms + compute_ms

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
                max_hold_steps=self.max_hold_steps,
            )
            prev_vi_words = vi_words

            if target_len > len(committed_vi_active):
                new_slice = vi_words[len(committed_vi_active):target_len]
                while new_slice and committed_vi_active and new_slice[0].lower().strip(",.") == committed_vi_active[-1].lower().strip(",."):
                    new_slice.pop(0)
                if new_slice:
                    committed_vi_active.extend(new_slice)
                    all_committed_vi.extend(new_slice)
                    outputs.append(Tier2SimulMTEvent(
                        session_id=ev.session_id,
                        segment_id=seg_id,
                        source_chunk_ids=list(active_chunk_ids),
                        src_en_consumed=en_str,
                        src_audio_end_ts_ms=ev.ts_audio_end_ms,
                        commit_ts_ms=commit_ts,
                        text_vi_committed=" ".join(new_slice),
                        commit_reason=reason,
                    ))
                    seg_id += 1

            # Cắt bộ đệm theo câu hoàn chỉnh (Segments Trimming) để giữ ngữ cảnh gọn nhẹ <= 300 tokens
            if active_en_words and active_en_words[-1].endswith((".", "!", "?")) and not ev.is_utterance_end:
                if len(vi_words) > len(committed_vi_active):
                    rem = vi_words[len(committed_vi_active):]
                    all_committed_vi.extend(rem)
                    outputs.append(Tier2SimulMTEvent(
                        session_id=ev.session_id,
                        segment_id=seg_id,
                        source_chunk_ids=list(active_chunk_ids),
                        src_en_consumed=en_str,
                        src_audio_end_ts_ms=ev.ts_audio_end_ms,
                        commit_ts_ms=commit_ts,
                        text_vi_committed=" ".join(rem),
                        commit_reason="segment_flush",
                    ))
                    seg_id += 1
                active_en_words.clear()
                active_chunk_ids.clear()
                committed_vi_active.clear()
                prev_vi_words.clear()

        return outputs, " ".join(all_committed_vi)
