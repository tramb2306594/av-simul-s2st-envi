"""Thuật toán Đóng góp Khoa học của SV2: Visual-Assisted NP-Guard LocalAgreement Commit Policy.

Giải quyết xung đột trật tự từ Cụm Danh Từ Đảo Ngữ Anh-Việt (English Head-Final NP vs. Vietnamese Head-Initial NP)
dưới ràng buộc bất biến Không Thu Hồi Từ Đã Phát (Retraction Rate = 0.0%).

Hỗ trợ đầy đủ 4 họ chính sách đối chứng trong Thực nghiệm 3 (experiment_grid.yaml):
  1. `wait_k` (k in {1, 3, 5, 7, 9}) - Ma et al., ACL 2019 (STACL)
  2. `local_agreement` / `local_agreement_2` / `local_agreement_3` (LA-n, n in {2, 3}) - Liu et al., Interspeech 2020
  3. `la2_np_guard` / `local_agreement_np_guard` (Ablation: LA-2 + NP-Guard không có cờ thị giác)
  4. `la2_np_guard_visual_cue` / `local_agreement_np_guard_visual_cue` (Đề xuất: LA-2 + NP-Guard + Visual Pause Cue)
"""
from typing import List, Optional, Sequence, Tuple

DETERMINERS_AND_POSSESSIVES = {
    "a", "an", "the", "this", "that", "these", "those",
    "my", "our", "your", "his", "her", "its", "their",
    "some", "any", "no", "every", "each", "another", "such",
}

DEGREE_ADVERBS = {
    "very", "highly", "extremely", "really", "quite", "completely",
    "entirely", "deeply", "truly", "increasingly", "most", "more",
    "less", "least", "too", "so", "fairly", "particularly", "remarkably",
}

PRENOMINAL_ADJECTIVES = {
    "entire", "whole", "reliable", "multimodal", "medical", "decentralized",
    "digital", "unconditional", "complex", "serious", "global", "modern",
    "human", "social", "economic", "political", "scientific", "natural",
    "different", "important", "big", "huge", "large", "small", "short",
    "long", "high", "higher", "low", "lower", "new", "old", "young",
    "bright", "wrong", "unique", "healthy", "healthier", "dangerous",
    "narrow", "nasty", "yellow", "front", "first", "second", "third",
    "real", "single", "simple", "special", "major", "critical", "robust",
    "simultaneous", "acoustic", "visual", "adaptive", "neural", "automatic",
}

DANGLING_PREPOSITIONS = {
    "of", "in", "on", "at", "for", "from", "with", "without",
    "to", "into", "between", "among", "around", "across", "through",
    "under", "over", "about", "by",
}

# Danh sách ngoại lệ: các từ kết thúc bằng đuôi -al/-ic nhưng thường đóng vai trò Danh từ chính (Head Noun)
NOUN_SUFFIX_EXCEPTIONS = {
    "hospital", "hospitals", "animal", "animals", "signal", "signals",
    "journal", "journals", "material", "materials", "goal", "goals",
    "metal", "metals", "trial", "trials", "individual", "individuals",
    "official", "officials", "capital", "festival", "criminal", "criminals",
    "professional", "professionals", "deal", "meal", "local", "locals",
    "topic", "topics", "public", "music", "clinic", "clinics", "logic",
    "traffic", "republic", "plastic", "critic", "critics", "panic",
}

ADJECTIVE_MORPH_SUFFIXES = (
    "al", "ic", "ical", "ive", "ous", "ious", "eous", "able", "ible", "ful", "less",
)

POLICY_ALIASES = {
    "wait_k": "wait_k",
    "local_agreement": "local_agreement",
    "local_agreement_2": "local_agreement_2",
    "local_agreement_3": "local_agreement_3",
    "la2_np_guard": "la2_np_guard",
    "local_agreement_np_guard": "la2_np_guard",
    "la2_np_guard_visual_cue": "la2_np_guard_visual_cue",
    "local_agreement_np_guard_visual_cue": "la2_np_guard_visual_cue",
}


def normalize_policy_name(policy: str) -> str:
    if policy not in POLICY_ALIASES:
        raise ValueError(f"Chính sách không hợp lệ: '{policy}'. Hỗ trợ: {sorted(POLICY_ALIASES.keys())}")
    return POLICY_ALIASES[policy]


def _normalize_word(token: str) -> str:
    return token.lower().strip(",.!?;:\"'()[]-–—")


def longest_common_word_prefix(prev_words: Sequence[str], curr_words: Sequence[str]) -> int:
    """Độ dài tiền tố từ khớp nhau dài nhất giữa 2 bước giải mã liên tiếp (LA-2)."""
    lcp = 0
    for w1, w2 in zip(prev_words, curr_words):
        if _normalize_word(w1) == _normalize_word(w2):
            lcp += 1
        else:
            break
    return lcp


def longest_common_word_prefix_n(hypotheses_history: Sequence[Sequence[str]]) -> int:
    """Độ dài tiền tố từ đồng thuận qua n bước giải mã liên tiếp (LA-n tổng quát, n >= 2)."""
    if len(hypotheses_history) < 2:
        return 0
    lcp = len(hypotheses_history[-1])
    base = hypotheses_history[-1]
    for hyp in hypotheses_history[:-1]:
        lcp = min(lcp, longest_common_word_prefix(hyp, base))
    return lcp


def is_unfinished_english_np(active_en_words: Sequence[str]) -> Tuple[bool, str]:
    """Phát hiện biên phải của luồng tiếng Anh đang dừng lửng giữa một Cụm Danh Từ (Head-Final NP).

    Trả về `(True, category)` nếu từ cuối cùng là mạo từ, sở hữu cách, trạng từ chỉ mức độ,
    tính từ bổ nghĩa đứng trước danh từ, hoặc giới từ nối cụm danh từ chưa có danh từ trung tâm.
    """
    if not active_en_words:
        return False, "empty"

    last_raw = active_en_words[-1].strip()
    # Nếu từ cuối đã đi kèm dấu ngắt mệnh đề/câu thì cụm đã đóng biên an toàn
    if last_raw.endswith((".", ",", ";", ":", "!", "?", "—", "\"")):
        return False, "punct_boundary"

    last_clean = _normalize_word(last_raw)
    if not last_clean:
        return False, "empty"

    if last_raw.endswith(("'s", "’s")) or last_clean == "s":
        return True, "possessive_genitive"

    if last_clean in DETERMINERS_AND_POSSESSIVES:
        return True, "determiner_or_possessive"

    if last_clean in DEGREE_ADVERBS:
        return True, "degree_adverb"

    if last_clean in DANGLING_PREPOSITIONS:
        return True, "dangling_preposition"

    if last_clean in PRENOMINAL_ADJECTIVES:
        return True, "prenominal_adjective"

    # Nhận diện hình thái học đuôi tính từ tiếng Anh đứng sau mạo từ/trạng từ/tính từ khác
    if (
        len(last_clean) >= 5
        and last_clean not in NOUN_SUFFIX_EXCEPTIONS
        and last_clean.endswith(ADJECTIVE_MORPH_SUFFIXES)
    ):
        if len(active_en_words) >= 2:
            prev_clean = _normalize_word(active_en_words[-2])
            if (
                prev_clean in DETERMINERS_AND_POSSESSIVES
                or prev_clean in DEGREE_ADVERBS
                or prev_clean in PRENOMINAL_ADJECTIVES
                or prev_clean in DANGLING_PREPOSITIONS
            ):
                return True, "morphological_adjective"

    # Liên từ 'and'/'or' nối hai tính từ bổ nghĩa trước danh từ (vd: 'a fast and [reliable system]')
    if last_clean in {"and", "or"} and len(active_en_words) >= 2:
        prev_clean = _normalize_word(active_en_words[-2])
        if prev_clean in PRENOMINAL_ADJECTIVES or prev_clean in DEGREE_ADVERBS:
            return True, "coordinated_modifier"

    return False, "complete_head"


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
    agree_n: int = 2,
    max_hold_steps: int = 4,
    hypotheses_history: Optional[Sequence[Sequence[str]]] = None,
) -> Tuple[int, str, int]:
    """Quyết định số từ tiếng Việt được chốt cứng sang Tầng 3 TTS.

    Đảm bảo bất biến toán học: `target_len >= already_committed_len` (Retraction Rate = 0.0%).
    """
    canon_policy = normalize_policy_name(policy)

    if is_utterance_end:
        return max(already_committed_len, len(curr_vi_words)), "vad_eos", 0

    # 1. Chính sách cổ điển Wait-k (STACL - Ma et al., 2019)
    if canon_policy == "wait_k":
        if len(active_en_words) < wait_k:
            return already_committed_len, "wait_k_hold", held_steps
        # Số từ đích được phép phát tỷ lệ thuận với (|X| - k + 1)
        allowed = min(len(curr_vi_words), max(1, len(active_en_words) - wait_k + 1))
        return max(already_committed_len, allowed), "wait_k", 0

    # Tính độ dài tiền tố đồng thuận LocalAgreement-n (n=2 hoặc n=3)
    effective_n = 3 if canon_policy == "local_agreement_3" else max(2, agree_n)
    if effective_n >= 3 and hypotheses_history is not None:
        if len(hypotheses_history) < effective_n:
            return already_committed_len, "la_warmup_hold", held_steps
        lcp = longest_common_word_prefix_n(hypotheses_history[-effective_n:])
    else:
        lcp = longest_common_word_prefix(prev_vi_words, curr_vi_words)

    # 2. Chính sách LocalAgreement thuần túy (không có bảo vệ cụm danh từ đảo ngữ)
    if canon_policy in ("local_agreement", "local_agreement_2", "local_agreement_3"):
        return max(already_committed_len, lcp), "local_agreement", 0

    # 3 & 4. Chính sách có bảo vệ biên cụm danh từ đảo ngữ: `la2_np_guard` & `la2_np_guard_visual_cue`
    use_visual_cue = (canon_policy == "la2_np_guard_visual_cue") and bool(visual_pause_cue)
    unfinished_np, _np_tag = is_unfinished_english_np(active_en_words)

    if unfinished_np and not use_visual_cue and held_steps < max_hold_steps:
        return already_committed_len, "np_guard_hold", held_steps + 1

    target_len = max(already_committed_len, lcp)
    if use_visual_cue and len(curr_vi_words) > target_len:
        # Khi diễn giả khép môi ngắt nhịp (MAR < 0.08 trong >= 3 frames), cho phép giải phóng thêm 1 từ biên đã ổn định
        target_len = min(len(curr_vi_words), target_len + 1)
        reason = "visual_pause_cue"
    elif held_steps >= max_hold_steps and target_len > already_committed_len:
        reason = "max_hold_exceeded"
    elif use_visual_cue and target_len > already_committed_len:
        reason = "visual_pause_cue"
    else:
        reason = "local_agreement"

    return target_len, reason, 0
