# Module Tầng 2 & Công cụ Tập chuẩn `LRS3-EnVi-Simul` – Sinh viên 2 (SV2)

**Chuyên đề nhánh SV2:** *Dịch máy đồng thời Anh–Việt độ trễ thấp với cơ chế chốt cụm ngữ nghĩa hỗ trợ bởi tín hiệu thị giác (`Visual-Assisted NP-Guard LocalAgreement`).*

---

## 1. Danh mục Toàn bộ Tệp Bàn giao do SV2 Sở hữu

| Đường dẫn tệp | Chức năng kỹ thuật & Khoa học |
| :--- | :--- |
| `tier2_simulmt/commit_policies.py` | Thuật toán đóng góp **`Visual-Assisted NP-Guard LocalAgreement`** (`la2_np_guard_visual_cue`), đối chứng với `wait_k` ($k \in \{1,3,5,7,9\}$), `local_agreement_n` ($n \in \{2,3\}$) và bản khuyết thị giác `la2_np_guard`, đảm bảo **`Retraction Rate = 0.0%`**. |
| `tier2_simulmt/neural_backends.py` | Engine suy luận đa mô hình hỗ trợ **Ép tiền tố tiếng Việt đã chốt (`Forced Confirmed Prefix`)** trên cả 3 kiến trúc AI: **`Qwen/Qwen2.5-3B-Instruct` (4-bit NF4/AWQ, `< 3.2 GB VRAM`)**, **`VietAI/envit5-translation` (`< 1.2 GB VRAM`, vá lỗi `spiece.model` cho Python 3.13/Colab)**, **`facebook/nllb-200-distilled-600M`**, và bộ mô phỏng xác định trên CPU (`cpu_sim`). |
| `tier2_simulmt/simulmt_worker.py` | Lớp `SimulMTWorker` khớp nối trực tiếp `Tier1AVSREvent` (SV1) $\rightarrow$ `Tier2SimulMTEvent` (SV3), quản lý cắt đệm trượt `Segments` (`≤ 250–300` tokens) chống lặp trên bài nói dài 15 phút. |
| `tier2_simulmt/eval_simulmt_metrics.py` | Bộ công cụ chấm điểm tự động chuẩn IWSLT & SimulEval: `sacreBLEU` (`13a`), `ChrF++`, `COMET-22`, `AL`, `LAAL_CU`, `LAAL_CA`, `DAL` và kiểm chứng `Retraction Rate = 0%`. |
| `tier2_simulmt/data/sv2_gold_benchmark_30_envi.jsonl` | Tập chuẩn đối chứng nhanh 30 câu diễn thuyết TED / LRS3-TED / IWSLT15 giàu cấu trúc Cụm danh từ đảo ngữ Anh–Việt kèm đầu ra nhiễu ASR ở `Clean`, `0 dB`, `-5 dB`. |
| `tier2_simulmt/run_sv2_experiments.py` | Script tự động chạy **Thực nghiệm 3a** (Đường cong Pareto Chất lượng – Độ trễ) và **Thực nghiệm 3b** (Lan truyền lỗi liên tầng Tầng 1 $\rightarrow$ Tầng 2), xuất bảng `.csv` và biểu đồ `.pdf`/`.png` 300 DPI. |
| `dataset_tools/select_600_lrs3_candidates.py` | Trích lọc phân tầng đúng **600 câu `LRS3-TED`** (`275` diễn giả, `33.1` phút), chia đều `1:1:1` thành 3 gói A/B/C (`200` câu/gói) và xuất **Bảng 3.1** (`sv2_table3_1_lrs3_envi_dataset_stats.csv`). |
| `dataset_tools/llm_draft_and_cross_verify.py` | Sinh bản dịch cabin nháp tự động, kiểm tra tốc độ âm tiết (`Syllable Compression`), tính độ đồng thuận hiệu đính chéo **`IAA`** và xuất thư mục chuẩn `MuAViC`. |
| `notebooks_cloud/SV2_SimulMT_Experiments_Colab_Kaggle.ipynb` | Notebook 1-click chạy thực nghiệm cả 3 mô hình nơ-ron thật trên **Google Colab T4 / Kaggle 2×T4 GPU**. |
| `tests/test_sv2_simulmt.py` | Bộ Unit Test chuyên sâu kiểm chứng toàn bộ thuật toán, giao thức JSON và công thức toán học của SV2 trên CPU. |

---

## 2. Lệnh Chạy Trực tiếp trên Laptop Cá nhân (Không cần Card Rời GPU)

Từ thư mục gốc repository `av-simul-s2st-envi`:

```bash
# 1. Chạy toàn bộ Unit Test của SV2 và kiểm thử khớp nối 3 sinh viên (chạy ~1 giây trên CPU)
python -m unittest discover -s tests -v

# 2. Trích lọc 600 câu LRS3-EnVi-Simul chia 3 gói A/B/C công bằng & xuất Bảng 3.1 CSV
python dataset_tools/select_600_lrs3_candidates.py

# 3. Chạy trọn bộ Thực nghiệm 3a & 3b trên CPU Simulator và xuất bảng CSV + biểu đồ PDF/PNG
python -m tier2_simulmt.run_sv2_experiments --backend cpu_sim
```

---

## 3. Lệnh Chạy Mô hình Nơ-ron Thật trên Kaggle / Google Colab GPU

Mở tệp `notebooks_cloud/SV2_SimulMT_Experiments_Colab_Kaggle.ipynb` trên Google Colab (chọn **T4 GPU**) hoặc chạy trực tiếp bằng dòng lệnh:

```bash
python -m tier2_simulmt.run_sv2_experiments --backend envit5
python -m tier2_simulmt.run_sv2_experiments --backend nllb_600m
python -m tier2_simulmt.run_sv2_experiments --backend qwen2.5_3b_4bit
```
