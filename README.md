# Noise-Robust Audio-Visual Simultaneous English-to-Vietnamese Speech Translation (`AV-SimulS2ST-EnVi`)

**Đề tài Luận văn Tốt nghiệp Đại học (Nhóm 03 Sinh viên):**  
*Xây dựng Hệ thống Dịch cabin Thời gian thực Đa phương thức Anh–Việt (Âm thanh – Khẩu hình) Thích ứng Môi trường Nhiễu*

---

## 1. Kiến trúc Hệ thống & Phân công Độc lập (`1 : 1 : 1`)

```text
[Webcam 25fps + Mic 16kHz]
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ TẦNG 1 (tier1_avsr/ - SV1)                               │
│ Mouth ROI 88×88 + Silero VAD + mWhisper-Flamingo         │
│ ★ Điểm mới: Confidence-Aware Dynamic Modality Gating g(t)│
│             & Tín hiệu khép môi ngắt hơi visual_pause_cue│
└───────────────────────────┬──────────────────────────────┘
                            │ JSON: Tier1AVSREvent (common/schemas.py)
                            ▼
┌──────────────────────────────────────────────────────────┐
│ TẦNG 2 (tier2_simulmt/ - SV2)                            │
│ EnViT5-base / Qwen2.5-3B (4-bit) + Forced-Prefix         │
│ ★ Điểm mới: Visual-Assisted NP-Guard LocalAgreement-2    │
│             (Xử lý đảo ngữ Anh–Việt, 0% thu hồi từ)      │
│ ★ Tài nguyên chung: Tập chuẩn kiểm thử LRS3-EnVi-Simul   │
└───────────────────────────┬──────────────────────────────┘
                            │ JSON: Tier2SimulMTEvent (common/schemas.py)
                            ▼
┌──────────────────────────────────────────────────────────┐
│ TẦNG 3 & HỆ THỐNG (tier3_tts_system/ - SV3)              │
│ Vietnamese Spoken Normalizer + Piper/VITS ONNX           │
│ ★ Điểm mới: Queue-Aware Adaptive Speech Pacing [1.0–1.2x]│
│             + Cosine Cross-Fading 20ms & Orchestrator    │
└───────────────────────────┬──────────────────────────────┘
                            ▼
     [Loa Tiếng Việt Thời gian thực + Phụ đề + Telemetry]
```

---

## 2. Cấu trúc Thư mục Repository

| Thư mục | Người phụ trách | Mô tả chức năng |
| :--- | :---: | :--- |
| `common/` | **Cả nhóm** | Khóa cứng định dạng gói tin JSON (`schemas.py`, `pipeline_contracts.json`) và bộ phát luồng giả lập `mock_stream.py`. |
| `dataset_tools/` | **Cả nhóm (SV2 điều phối)** | Quy chuẩn hiệu đính dịch cabin và công cụ trích lọc 600 câu `LRS3-EnVi-Simul` chia 3 gói `A / B / C`. |
| `tier1_avsr/` | **SV1** | Cắt Mouth ROI `88×88` (`MediaPipe`), Cổng trọng số động `g(t)`, trộn nhiễu `MUSAN/LRS3`, và `AVSRWorker`. |
| `tier2_simulmt/` | **SV2** | Chính sách chốt cụm `Wait-k`, `LocalAgreement-2`, `NP-Guard + VisualCue`, `SimulMTWorker`, và chấm điểm `BLEU / LAAL`. |
| `tier3_tts_system/` | **SV3** | Chuẩn hóa chữ nói tiếng Việt, `Adaptive Pacing TTSWorker`, nối mượt `Cross-fading 20ms`, và `PipelineOrchestrator`. |
| `tests/` | **Cả nhóm** | Bộ kiểm thử tự động chạy ngay trên **CPU Laptop** xác nhận 3 tầng khớp nối 100% không lỗi giao thức. |
| `experiments_and_reports/` | **Cả nhóm** | Nơi lưu bảng số liệu `.csv` và biểu đồ vector `.pdf` xuất từ Kaggle/Colab GPU để đưa vào Luận văn & Bài báo. |

---

## 3. Khởi chạy Nhanh trên Laptop Cá nhân (Không cần Card Rời GPU)

```bash
# 1. Tạo môi trường ảo và cài thư viện nhẹ cho Laptop CPU
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-cpu-laptop.txt

# 2. Chạy kiểm thử tự động toàn bộ hợp đồng dữ liệu & thuật toán lõi của cả 3 SV trên CPU (mất ~2 giây)
python -m unittest discover -s tests -v

# 3. Chạy thử luồng mô phỏng liên tầng bằng Mock Stream trên CPU
python -m tier3_tts_system.orchestrator --demo-mock
```

---

## 4. Quy ước Làm việc Nhóm trên Git (Tránh Xung đột Code)

* Nhánh `main` luôn giữ trạng thái vượt qua `python -m unittest discover -s tests`.
* Mỗi sinh viên làm việc trên nhánh riêng của mình rồi tạo Pull Request gộp vào `main` cuối mỗi tuần:
  * **SV1:** nhánh `sv1/streaming-avsr` (chỉnh sửa trong `tier1_avsr/`)
  * **SV2:** nhánh `sv2/simulmt-envi` (chỉnh sửa trong `tier2_simulmt/` & `dataset_tools/`)
  * **SV3:** nhánh `sv3/adaptive-tts-system` (chỉnh sửa trong `tier3_tts_system/`)
* **Lưu ý:** Không commit file video `.mp4`, âm thanh `.wav` hay trọng số mô hình `.pt`/`.onnx` lên Git (`.gitignore` đã chặn sẵn).

---

## 5. Lệnh Đẩy Thư mục này lên GitHub Lần Đầu

Sau khi tạo một Repository trống trên GitHub (ví dụ `https://github.com/<ten-tai-khoan>/av-simul-s2st-envi.git`), mở Terminal tại thư mục này và chạy:

```bash
git init
git add .
git commit -m "chore: initialize 3-tier AV-SimulS2ST-EnVi thesis repository"
git branch -M main
git remote add origin https://github.com/<ten-tai-khoan>/av-simul-s2st-envi.git
git push -u origin main
```
