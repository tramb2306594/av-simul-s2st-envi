"""Script chạy trên Laptop CPU lọc 600 câu tốt nhất từ LRS3-TED Test Set và chia sẵn Gói A/B/C (200 câu/SV)."""
import argparse
import json
import os
from typing import List, Dict


def select_and_split_600(tsv_path: str, en_path: str, out_dir: str, total_target: int = 600) -> str:
    with open(tsv_path, "r", encoding="utf-8") as f_tsv:
        tsv_lines = f_tsv.read().splitlines()[1:]
    with open(en_path, "r", encoding="utf-8") as f_en:
        en_lines = f_en.read().splitlines()

    candidates: List[Dict] = []
    for tl, el in zip(tsv_lines, en_lines):
        parts = tl.split("\t")
        if len(parts) < 5:
            continue
        uid, vpath, apath, nframes, _ = parts[0], parts[1], parts[2], int(parts[3]), int(parts[4])
        dur_sec = round(nframes / 25.0, 2)
        words = el.strip().split()
        if 2.8 <= dur_sec <= 11.0 and len(words) >= 6:
            candidates.append({
                "utt_id": uid,
                "speaker_id": uid.split("/")[0],
                "video_path": vpath,
                "audio_clean_path": apath,
                "duration_sec": dur_sec,
                "word_count_en": len(words),
                "ref_en": el.strip(),
                "ref_vi_simul": "",
                "ref_vi_offline": "",
            })

    # Sắp xếp ưu tiên câu có độ dài lý tưởng (4.0s - 8.5s) lên trước rồi lấy đúng 600 câu
    candidates.sort(key=lambda x: (0 if 3.5 <= x["duration_sec"] <= 9.0 else 1, -x["word_count_en"]))
    selected = candidates[:total_target]

    os.makedirs(out_dir, exist_ok=True)
    pkg_rules = [("A", "SV1", "SV3"), ("B", "SV2", "SV1"), ("C", "SV3", "SV2")]
    per_pkg = max(1, len(selected) // 3)

    all_out_path = os.path.join(out_dir, "lrs3_envi_simul_600_template.jsonl")
    with open(all_out_path, "w", encoding="utf-8") as f_all:
        for idx, item in enumerate(selected):
            p_idx = min(2, idx // per_pkg)
            pkg_id, prim, rev = pkg_rules[p_idx]
            item["package_id"] = pkg_id
            item["primary_annotator"] = prim
            item["cross_reviewer"] = rev
            f_all.write(json.dumps(item, ensure_ascii=False) + "\n")

            pkg_file = os.path.join(out_dir, f"draft_pkg_{pkg_id}_{prim}_primary.jsonl")
            mode = "w" if idx in (0, per_pkg, 2 * per_pkg) else "a"
            with open(pkg_file, mode, encoding="utf-8") as fp:
                fp.write(json.dumps(item, ensure_ascii=False) + "\n")

    return all_out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lọc 600 câu LRS3-TED chia 3 gói công bằng A/B/C")
    parser.add_argument(
        "--tsv",
        default=r"..\dataset\01_AVSR_Video_Audio\LRS3_TED_and_MuAViC_Official\muavic\en\test_local_windows.tsv",
    )
    parser.add_argument(
        "--en",
        default=r"..\dataset\01_AVSR_Video_Audio\LRS3_TED_and_MuAViC_Official\muavic\en\test.en",
    )
    parser.add_argument("--out-dir", default=r"..\ho_so_bao_cao\lrs3_envi_packages")
    args = parser.parse_args()
    out = select_and_split_600(args.tsv, args.en, args.out_dir)
    print(f"Đã xuất danh sách 600 câu chia 3 gói A/B/C tại: {out}")
