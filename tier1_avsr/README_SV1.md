# Hướng dẫn Module Tầng 1 – Dành cho Sinh viên 1 (SV1)

## Trách nhiệm & Đầu ra Cốt lõi
1. **`dynamic_gating.py`:** Hàm tính Cổng trọng số động $g(t) \in [0, 1]$ từ điểm tin cậy môi `lip_confidence` và ước lượng `snr_db` + phát hiện khép môi `visual_pause_cue`.
2. **`noise_occlusion_mixer.py`:** Bộ trộn nhiễu `MUSAN` / `LRS3 Babble` theo công thức năng lượng RMS chuẩn xác ở 6 mức SNR (`Clean, 10, 5, 0, -5, -10 dB`) và giả lập mất/che mặt `{0%, 20%, 50%, 100%}`.
3. **`avsr_worker.py`:** Lớp `AVSRWorker` cắt `Mouth ROI 88×88` grayscale ở `25 fps`, lọc `Silero VAD`, chạy nhận dạng luồng (`mWhisper-Flamingo` trên Cloud GPU hoặc `Whisper` nhẹ khi test CPU) và trả ra gói `Tier1AVSREvent`.
4. **Thực nghiệm phụ trách:** Thực nghiệm 1 (Bảng `WER/CER/WERR` theo SNR) & Thực nghiệm 2 (Ablation mất/che mặt + `CLA-ASR Latency`).
