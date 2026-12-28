"""Công cụ của SV2: Sinh bản dịch nháp tự động (LLM / EnViT5) cho 3 gói A/B/C,
kiểm tra tỷ lệ nén âm tiết dịch cabin (Syllable Compression <= 1.25x),
tính độ đồng thuận hiệu đính chéo (Inter-Annotator Agreement - IAA) và đóng gói chuẩn MuAViC.
"""
import argparse
import csv
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple


SIMUL_CABIN_SYSTEM_PROMPT = (
    "You are an expert English-to-Vietnamese simultaneous conference interpreter (dịch cabin). "
    "Translate the English TED sentence into natural spoken Vietnamese following 3 strict rules:\n"
    "1. Monotonic clause ordering: preserve original left-to-right clause flow whenever grammatical in Vietnamese.\n"
    "2. Concise syllable pacing: avoid filler words ('thì', 'là', 'một cách') so spoken syllable rate fits original audio duration.\n"
    "3. Exact terminology, numbers, and named entities."
)


def count_vietnamese_syllables(text_vi: str) -> int:
    """Trong tiếng Việt, mỗi tiếng (tách bởi khoảng trắng, bỏ dấu câu rời) tương ứng 1 âm tiết phát âm."""
    tokens = [t.strip(",.!?;:\"'()[]-–—") for t in text_vi.strip().split()]
    return sum(1 for t in tokens if t)


def check_syllable_speaking_rate(
    text_vi: str,
    en_word_count: int,
    duration_sec: float,
    max_vi_en_ratio: float = 1.45,
    max_syllables_per_sec: float = 5.2,
) -> Dict[str, Any]:
    """Kiểm tra bản dịch `ref_vi_simul` có đủ gọn để TTS phát kịp tốc độ nói của diễn giả không."""
    vi_syl = count_vietnamese_syllables(text_vi)
    ratio = round(vi_syl / float(max(1, en_word_count)), 3)
    sps = round(vi_syl / float(max(0.5, duration_sec)), 2)
    return {
        "vi_syllables": vi_syl,
        "vi_to_en_length_ratio": ratio,
        "vi_syllables_per_sec": sps,
        "is_pacing_valid": (ratio <= max_vi_en_ratio) and (sps <= max_syllables_per_sec),
    }


def generate_draft_translations(
    input_jsonl: str,
    output_jsonl: str,
    offline_translate_fn: Callable[[str], str],
    simul_translate_fn: Optional[Callable[[str], str]] = None,
) -> int:
    """Điền tự động `ref_vi_offline` và `ref_vi_simul` nháp cho gói dữ liệu để 3 SV hiệu đính thủ công."""
    simul_fn = simul_translate_fn or offline_translate_fn
    rows: List[Dict[str, Any]] = []
    with open(input_jsonl, "r", encoding="utf-8") as f_in:
        for line in f_in:
            if not line.strip():
                continue
            item = json.loads(line)
            en_text = item["ref_en"]
            item["ref_vi_offline"] = offline_translate_fn(en_text)
            item["ref_vi_simul"] = simul_fn(en_text)
            pacing = check_syllable_speaking_rate(
                item["ref_vi_simul"],
                en_word_count=len(en_text.split()),
                duration_sec=float(item.get("duration_sec", 4.0)),
            )
            item["simul_pacing_check"] = pacing
            rows.append(item)

    os.makedirs(os.path.dirname(os.path.abspath(output_jsonl)), exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as f_out:
        for r in rows:
            f_out.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def _token_edit_distance(a: List[str], b: List[str]) -> int:
    """Khoảng cách Levenshtein mức từ để tính Translation Edit Rate (TER / Token Agreement) giữa Vòng 1 và Vòng 2."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if a[i - 1].lower() == b[j - 1].lower() else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[n]


def compute_cross_review_iaa(
    pass1_items: List[Dict[str, Any]],
    pass2_items: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Tính độ đồng thuận hiệu đính chéo (Inter-Annotator Agreement) giữa Pass 1 và Pass 2 cho Bài báo."""
    from tier2_simulmt.eval_simulmt_metrics import compute_corpus_bleu, compute_corpus_chrfpp

    p1_map = {x["utt_id"]: x.get("ref_vi_simul", "").strip() for x in pass1_items}
    p2_map = {x["utt_id"]: x.get("ref_vi_simul", "").strip() for x in pass2_items}
    common_ids = [uid for uid in p1_map if uid in p2_map and p1_map[uid] and p2_map[uid]]
    if not common_ids:
        return {
            "num_compared": 0,
            "exact_sentence_agreement_pct": 0.0,
            "token_agreement_rate_pct": 0.0,
            "pairwise_bleu": 0.0,
            "pairwise_chrfpp": 0.0,
        }

    p1_texts = [p1_map[uid] for uid in common_ids]
    p2_texts = [p2_map[uid] for uid in common_ids]
    exact_matches = sum(1 for a, b in zip(p1_texts, p2_texts) if a.lower() == b.lower())
    total_edits = 0
    total_ref_tokens = 0
    for a, b in zip(p1_texts, p2_texts):
        ta = a.split()
        tb = b.split()
        total_edits += _token_edit_distance(ta, tb)
        total_ref_tokens += max(1, len(tb))

    token_agreement = max(0.0, 1.0 - (total_edits / float(max(1, total_ref_tokens)))) * 100.0
    bleu_iaa = compute_corpus_bleu(p1_texts, p2_texts)
    chrf_iaa = compute_corpus_chrfpp(p1_texts, p2_texts)

    return {
        "num_compared": len(common_ids),
        "exact_sentence_agreement_pct": round(100.0 * exact_matches / len(common_ids), 2),
        "token_agreement_rate_pct": round(token_agreement, 2),
        "pairwise_bleu": round(bleu_iaa, 2),
        "pairwise_chrfpp": round(chrf_iaa, 2),
    }


def merge_final_packages_to_muavic_manifest(
    final_pkg_paths: List[str],
    out_manifest_jsonl: str,
    out_muavic_vi_dir: str,
) -> Tuple[int, str]:
    """Gộp 3 gói đã duyệt chéo (A, B, C) thành `manifest_clean.jsonl` và thư mục `vi/test.vi` chuẩn MuAViC."""
    merged: List[Dict[str, Any]] = []
    for p in final_pkg_paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    merged.append(json.loads(line))

    merged.sort(key=lambda x: x.get("index_in_600", 0))
    os.makedirs(os.path.dirname(os.path.abspath(out_manifest_jsonl)), exist_ok=True)
    os.makedirs(out_muavic_vi_dir, exist_ok=True)

    with open(out_manifest_jsonl, "w", encoding="utf-8") as fm, \
         open(os.path.join(out_muavic_vi_dir, "test.en"), "w", encoding="utf-8") as f_en, \
         open(os.path.join(out_muavic_vi_dir, "test.vi"), "w", encoding="utf-8") as f_vi_sim, \
         open(os.path.join(out_muavic_vi_dir, "test.vi.offline"), "w", encoding="utf-8") as f_vi_off:
        for item in merged:
            fm.write(json.dumps(item, ensure_ascii=False) + "\n")
            f_en.write(item["ref_en"].strip() + "\n")
            f_vi_sim.write(item.get("ref_vi_simul", "").strip() + "\n")
            f_vi_off.write(item.get("ref_vi_offline", item.get("ref_vi_simul", "")).strip() + "\n")

    return len(merged), out_manifest_jsonl


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SV2: Sinh nháp dịch cabin & hợp nhất tập chuẩn LRS3-EnVi-Simul")
    parser.add_argument("--mode", choices=["draft_envit5", "merge_final"], default="draft_envit5")
    parser.add_argument("--input-jsonl", help="Đường dẫn gói JSONL đầu vào (khi chạy draft_envit5)")
    parser.add_argument("--output-jsonl", help="Đường dẫn gói JSONL đầu ra (khi chạy draft_envit5)")
    parser.add_argument("--final-pkgs", nargs="*", help="Danh sách 3 file final_pkg_A/B/C.jsonl (khi chạy merge_final)")
    parser.add_argument("--out-manifest", default=r"..\ho_so_bao_cao\lrs3_envi_packages\manifest_clean.jsonl")
    parser.add_argument("--out-muavic-dir", default=r"..\ho_so_bao_cao\lrs3_envi_packages\muavic_vi_export")
    args = parser.parse_args()

    if args.mode == "draft_envit5" and args.input_jsonl and args.output_jsonl:
        from tier2_simulmt.neural_backends import build_translation_backend
        backend = build_translation_backend("envit5")
        n = generate_draft_translations(
            args.input_jsonl,
            args.output_jsonl,
            offline_translate_fn=lambda s: backend.translate(s, ""),
        )
        print(f"[SV2] Đã dịch nháp bằng EnViT5 cho {n} câu tại: {args.output_jsonl}")
    elif args.mode == "merge_final" and args.final_pkgs:
        n, out_m = merge_final_packages_to_muavic_manifest(
            args.final_pkgs, args.out_manifest, args.out_muavic_dir
        )
        print(f"[SV2] Đã đóng gói chuẩn MuAViC cho {n} câu tại: {out_m}")
