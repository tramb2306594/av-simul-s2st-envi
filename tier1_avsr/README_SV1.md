# Hướng dẫn Module Tầng 1 – Dành cho Sinh viên 1 (SV1)

Nhánh làm việc: **`sv1/streaming-avsr`** (chỉ chỉnh sửa bên trong thư mục `tier1_avsr/`).

## 1. Cấu trúc Mã nguồn Tầng 1 (`tier1_avsr/`)

| Tệp tin | Chức năng cốt lõi |
| :--- | :--- |
| `mouth_roi.py` | Lớp `MouthROIExtractor` cắt chuẩn hóa `Mouth ROI 88×88` grayscale ở `25 fps` (hỗ trợ `MediaPipe Face Mesh` 20 lip landmarks & fallback `OpenCV`), đo `lip_confidence`, `MAR(t)` và phát hiện `visual_pause_cue`. |
| `vad_snr.py` | Lớp `OnlineVADSNREstimator` lọc tiếng nói (`Silero VAD v5 ONNX` hoặc năng lượng/phổ thích ứng), phát cờ ngắt câu `is_utterance_end` và ước lượng `snr_db` trực tuyến. |
| `dynamic_gating.py` | Công thức đóng góp khoa học **Cổng trọng số động `g(t)`** (`Confidence-Aware Dynamic Modality Gating`) hỗ trợ đủ các biến thể đối chứng (`audio_only`, `no_gating_static`, `hard_threshold_switch`, `soft_confidence_snr_gate`). |
| `noise_occlusion_mixer.py` | Trộn nhiễu chuẩn công suất RMS ở 6 mức SNR (`Clean, 10, 5, 0, -5, -10 dB`), sinh/đọc 4 nguồn nhiễu (`MUSAN` & `LRS3 1-spk interferer`) và giả lập mất/che mặt (`zero_frame_head_turn`, `gaussian_blur_sigma5`, `mouth_box_mask`). |
| `avsr_worker.py` | Lớp `AVSRWorker` quản lý `Rolling Buffer (15–25s)`, chính sách chốt từ `AlignAtt` / `LocalAgreement-2`, bộ nạp `Whisper` / `mWhisper-Flamingo` và hàm xuất gói tin `Tier1AVSREvent` (`.jsonl`) bàn giao sang SV2. |
| `eval_avsr_metrics.py` | Tính chuẩn xác `WER (%)`, `CER (%)`, độ giảm lỗi tương đối `WERR (%)` và độ trễ phát từ `CLA-ASR (ms)`. |
| `run_sv1_experiments.py` | Script tự động chạy trọn vẹn **Thực nghiệm 1** & **Thực nghiệm 2**, xuất bảng `.csv`, biểu đồ vector `.pdf` và luồng `.jsonl` cho SV2. |
| `test_sv1_module.py` | Bộ Unit Test chuyên sâu kiểm tra từng thành phần của SV1 ngay trên CPU Laptop. |

## 2. Lệnh Kiểm thử & Chạy Thực nghiệm trên Laptop CPU

```cmd
:: 1. Chạy bộ kiểm thử hợp đồng chung của cả 3 SV
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

:: 2. Chạy bộ kiểm thử chuyên sâu riêng của SV1
.\.venv\Scripts\python.exe -m unittest discover -s tier1_avsr -p "test_*.py" -v

:: 3. Chạy kiểm chứng toàn bộ Thực nghiệm 1 & 2 trên CPU (xuất .csv, .pdf, .jsonl vào experiments_and_reports/)
.\.venv\Scripts\python.exe -m tier1_avsr.run_sv1_experiments --mode dry-run-cpu
```

## 3. Lệnh Chạy Thực nghiệm Thật trên Kaggle / Google Colab GPU

```bash
python -m tier1_avsr.run_sv1_experiments \
  --mode gpu-manifest \
  --manifest path/to/lrs3_envi_simul_600.jsonl \
  --whisper-model openai/whisper-small.en \
  --out-dir experiments_and_reports
```
