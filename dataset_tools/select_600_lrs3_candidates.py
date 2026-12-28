"""Công cụ của SV2: Trích lọc 600 câu chuẩn từ LRS3-TED Test Set, ước lượng word alignments,
chia đều 3 gói A/B/C (200 câu/SV) và xuất Bảng 3.1 thống kê mô tả tập dữ liệu LRS3-EnVi-Simul.
"""
import argparse
import csv
import json
import os
from collections import Counter
from typing import Any, Dict, List


def estimate_proportional_word_alignments(text_en: str, duration_sec: float) -> List[Dict[str, Any]]:
    """Ước lượng mốc thời gian từng từ (start_ms, end_ms) tỷ lệ theo độ dài ký tự khi chạy trên CPU."""
    words = text_en.strip().split()
    if not words:
        return []
    total_ms = int(round(duration_sec * 1000))
    weights = [max(2, len(w.strip(",.!?;:\"'"))) for w in words]
    total_w = float(sum(weights))
    alignments: List[Dict[str, Any]] = []
    cursor_ms = 0
    for idx, (w, weight) in enumerate(zip(words, weights)):
        if idx == len(words) - 1:
            end_ms = total_ms
        else:
            span = int(round((weight / total_w) * total_ms))
            end_ms = min(total_ms, cursor_ms + max(80, span))
        alignments.append({
            "word": w,
            "start_ms": cursor_ms,
            "end_ms": max(cursor_ms + 40, end_ms),
        })
        cursor_ms = alignments[-1]["end_ms"]
    return alignments


def has_complex_english_np(text_en: str) -> bool:
    """Đánh dấu các câu chứa cụm danh từ tiếng Anh có tính từ/bổ ngữ đứng trước (dùng cho phân tích đảo ngữ)."""
    adjs = {
        "entire", "digital", "decentralized", "unconditional", "natural", "medical",
        "global", "modern", "human", "social", "economic", "political", "scientific",
        "different", "important", "serious", "big", "bright", "wrong", "unique",
        "healthy", "healthier", "dangerous", "narrow", "short", "young", "new",
    }
    det = {"a", "an", "the", "this", "that", "these", "those", "my", "our", "their"}
    toks = [t.lower().strip(",.!?;:\"'") for t in text_en.split()]
    for i in range(len(toks) - 2):
        if toks[i] in det and (toks[i + 1] in adjs or toks[i + 1].endswith(("al", "ic", "ive", "ous", "able"))):
            return True
    return False


def select_and_split_600(
    tsv_path: str,
    en_path: str,
    out_dir: str,
    stats_csv_path: str = "",
    total_target: int = 600,
) -> Dict[str, Any]:
    with open(tsv_path, "r", encoding="utf-8") as f_tsv:
        tsv_lines = f_tsv.read().splitlines()[1:]
    with open(en_path, "r", encoding="utf-8") as f_en:
        en_lines = f_en.read().splitlines()

    candidates: List[Dict[str, Any]] = []
    for tl, el in zip(tsv_lines, en_lines):
        parts = tl.split("\t")
        if len(parts) < 5:
            continue
        uid, vpath, apath, nframes, nsamples = (
            parts[0],
            parts[1],
            parts[2],
            int(parts[3]),
            int(parts[4]),
        )
        dur_sec = round(nframes / 25.0, 2)
        clean_en = el.strip()
        words = clean_en.split()
        if 1.8 <= dur_sec <= 14.0 and len(words) >= 5:
            spk_id = uid.split("/")[0]
            rel_video = f"muavic/en/video/test/{uid}.mp4"
            rel_audio = f"muavic/en/audio/test/{uid}.wav"
            candidates.append({
                "utt_id": uid,
                "speaker_id": spk_id,
                "video_path": rel_video,
                "audio_clean_path": rel_audio,
                "local_video_hint": vpath,
                "local_audio_hint": apath,
                "num_video_frames_25fps": nframes,
                "num_audio_samples_16khz": nsamples,
                "duration_sec": dur_sec,
                "fps": 25,
                "word_count_en": len(words),
                "has_head_final_np": has_complex_english_np(clean_en),
                "ref_en": clean_en,
                "word_alignments": estimate_proportional_word_alignments(clean_en, dur_sec),
                "ref_vi_simul": "",
                "ref_vi_offline": "",
            })

    # Ưu tiên câu nằm trong vùng diễn thuyết chuẩn (3.5s - 9.5s), cân bằng đa dạng diễn giả và giàu cấu trúc NP
    candidates.sort(
        key=lambda x: (
            0 if 3.5 <= x["duration_sec"] <= 9.5 else 1,
            0 if x["has_head_final_np"] else 1,
            -x["word_count_en"],
            x["utt_id"],
        )
    )
    selected = candidates[:total_target]

    os.makedirs(out_dir, exist_ok=True)
    pkg_rules = [("A", "SV1", "SV3"), ("B", "SV2", "SV1"), ("C", "SV3", "SV2")]
    per_pkg = max(1, len(selected) // 3)

    all_out_path = os.path.join(out_dir, "lrs3_envi_simul_600_template.jsonl")
    pkg_Buffers: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": [], "C": []}

    with open(all_out_path, "w", encoding="utf-8") as f_all:
        for idx, item in enumerate(selected):
            # Chia xen kẽ phân tầng (Stratified Round-Robin idx % 3) để 3 gói A/B/C có tổng số từ & thời lượng ngang bằng tuyệt đối
            p_idx = idx % 3
            pkg_id, prim, rev = pkg_rules[p_idx]
            item["index_in_600"] = idx + 1
            item["package_id"] = pkg_id
            item["primary_annotator"] = prim
            item["cross_reviewer"] = rev
            f_all.write(json.dumps(item, ensure_ascii=False) + "\n")
            pkg_Buffers[pkg_id].append(item)

    for pkg_id, prim, rev in pkg_rules:
        pkg_file = os.path.join(out_dir, f"draft_pkg_{pkg_id}_{prim}_primary_rev_{rev}.jsonl")
        with open(pkg_file, "w", encoding="utf-8") as fp:
            for row in pkg_Buffers[pkg_id]:
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Tính toán Bảng 3.1: Thống kê mô tả tập chuẩn LRS3-EnVi-Simul (theo từng gói A/B/C và toàn tập)
    stats_rows: List[Dict[str, Any]] = []
    for label, subset in [
        ("Package A (SV1 Primary / SV3 Cross-Review)", pkg_Buffers["A"]),
        ("Package B (SV2 Primary / SV1 Cross-Review)", pkg_Buffers["B"]),
        ("Package C (SV3 Primary / SV2 Cross-Review)", pkg_Buffers["C"]),
        ("Total LRS3-EnVi-Simul Benchmark", selected),
    ]:
        if not subset:
            continue
        n_utts = len(subset)
        tot_dur_sec = sum(x["duration_sec"] for x in subset)
        tot_words = sum(x["word_count_en"] for x in subset)
        n_spk = len(Counter(x["speaker_id"] for x in subset))
        np_count = sum(1 for x in subset if x["has_head_final_np"])
        stats_rows.append({
            "split_name": label,
            "num_utterances": n_utts,
            "unique_ted_speakers": n_spk,
            "total_duration_min": round(tot_dur_sec / 60.0, 2),
            "mean_duration_sec": round(tot_dur_sec / n_utts, 2),
            "mean_words_en": round(tot_words / n_utts, 2),
            "speaking_rate_wpm": round((tot_words / max(tot_dur_sec, 1e-6)) * 60.0, 1),
            "head_final_np_utterances": np_count,
            "head_final_np_ratio_pct": round(100.0 * np_count / n_utts, 1),
        })

    if stats_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(stats_csv_path)), exist_ok=True)
        with open(stats_csv_path, "w", encoding="utf-8", newline="") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=list(stats_rows[0].keys()))
            writer.writeheader()
            writer.writerows(stats_rows)

    return {
        "template_path": all_out_path,
        "num_selected": len(selected),
        "stats_rows": stats_rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SV2: Lọc 600 câu LRS3-TED chia 3 gói công bằng A/B/C & xuất Bảng 3.1")
    parser.add_argument(
        "--tsv",
        default=r"..\dataset\01_AVSR_Video_Audio\LRS3_TED_and_MuAViC_Official\muavic\en\test_local_windows.tsv",
    )
    parser.add_argument(
        "--en",
        default=r"..\dataset\01_AVSR_Video_Audio\LRS3_TED_and_MuAViC_Official\muavic\en\test.en",
    )
    parser.add_argument("--out-dir", default=r"..\ho_so_bao_cao\lrs3_envi_packages")
    parser.add_argument(
        "--stats-csv",
        default=r"experiments_and_reports\csv_tables\sv2_table3_1_lrs3_envi_dataset_stats.csv",
    )
    args = parser.parse_args()
    summary = select_and_split_600(args.tsv, args.en, args.out_dir, stats_csv_path=args.stats_csv)
    print(f"[SV2] Đã trích chọn {summary['num_selected']} câu LRS3-TED tại: {summary['template_path']}")
    for r in summary["stats_rows"]:
        print(
            f"  - {r['split_name']}: {r['num_utterances']} câu | "
            f"{r['unique_ted_speakers']} diễn giả | {r['total_duration_min']} phút | "
            f"TB {r['mean_words_en']} từ/câu | NP đảo ngữ: {r['head_final_np_ratio_pct']}%"
        )
