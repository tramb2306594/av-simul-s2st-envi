"""Thuật toán Đóng góp Khoa học của SV2: Visual-Assisted NP-Guard LocalAgreement Commit Policy."""
from typing import List, Tuple

INCOMPLETE_EN_NP_MODIFIERS = {
    "a", "an", "the", "this", "that", "these", "those", "my", "our", "their", "his", "her", "its",
    "very", "highly", "extremely", "really", "quite", "most", "more", "entire",
    "reliable", "multimodal", "medical", "decentralized", "digital", "unconditional", "complex", "serious",
    "of", "in", "on", "at", "for", "from", "with", "to",
}


def longest_common_word_prefix(prev_words: List[str], curr_words: List[str]) -> int:
    lcp = 0
    for w1, w2 in zip(prev_words, curr_words):
        if w1.lower().strip(",.!?") == w2.lower().strip(",.!?"):
            lcp += 1
        else:
            break
    return lcp


def decide_commit_length(
    policy: str,
    active_en_words: List[str],
    prev_vi_words: List[str],
    curr_vi_words: List[str],
    already_committed_len: int,
    visual_pause_cue: bool,
    is_utterance_end: bool,
    held_steps: int,
    wait_k: int = 3,
    max_hold_steps: int = 4,
) -> Tuple[int, str, int]:
    """Quyết định số lượng từ tiếng Việt được phép chốt cứng sang TTS (không bao giờ nhỏ hơn already_committed_len)."""
    if is_utterance_end:
        return len(curr_vi_words), "vad_eos", 0

    if policy == "wait_k":
        if len(active_en_words) < wait_k:
            return already_committed_len, "wait_k_hold", held_steps
        allowed = max(0, len(curr_vi_words) - max(1, wait_k - 1))
        return max(already_committed_len, allowed), "wait_k", 0

    lcp = longest_common_word_prefix(prev_vi_words, curr_vi_words)
    if policy == "local_agreement_2":
        return max(already_committed_len, lcp), "local_agreement", 0

    # Chính sách đề xuất: la2_np_guard_visual_cue
    last_raw = active_en_words[-1] if active_en_words else ""
    last_clean = last_raw.lower().strip(",.!?\"'")
    unfinished_np = (
        (last_clean in INCOMPLETE_EN_NP_MODIFIERS or last_raw.endswith("'s"))
        and not last_raw.endswith((".", ",", ";", "!", "?"))
    )

    if unfinished_np and not visual_pause_cue and held_steps < max_hold_steps:
        return already_committed_len, "np_guard_hold", held_steps + 1

    target_len = max(already_committed_len, lcp)
    if visual_pause_cue and len(curr_vi_words) > target_len:
        target_len = min(len(curr_vi_words), target_len + 1)
        reason = "visual_pause_cue"
    elif held_steps >= max_hold_steps:
        reason = "max_hold_exceeded"
    else:
        reason = "local_agreement"
    return target_len, reason, 0
