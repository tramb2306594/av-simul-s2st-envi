# Hướng dẫn Module Tầng 3 & Hệ thống – Dành cho Sinh viên 3 (SV3)

## Trách nhiệm & Đầu ra Cốt lõi
1. **`vi_text_normalizer.py`:** Chuẩn hóa chữ viết sang chữ nói tiếng Việt (số đếm, năm tháng, phần trăm, đơn vị, từ viết tắt tiếng Anh) trước khi đưa vào `Piper VITS ONNX` / `MMS-TTS`.
2. **`adaptive_pacing_tts.py`:** Thuật toán **Điều tốc Giọng nói Thích ứng Hàng đợi (`Queue-Aware Adaptive Speech Pacing`)** $\gamma(Q_t) \in [1.00, 1.20]$ bảo toàn 6 thanh điệu tiếng Việt + trộn mượt biên độ **`Cosine Cross-fading 20 ms`**.
3. **`orchestrator.py`:** Bộ điều phối bất đồng bộ ghép nối `AVSRWorker (SV1) -> SimulMTWorker (SV2) -> TTSWorker (SV3)` và ghi nhật ký đo vết độ trễ từng tầng (`Tier3TTSTelemetry`).
4. **Thực nghiệm phụ trách:** Thực nghiệm 4 (`TTFA`, `RTF`, `ASR-BLEU` chấm ngược bằng `PhoWhisper`, đồ thị **Stress Test 15 phút chống trôi hàng đợi**, bảng `Latency Breakdown` và khảo sát `MOS`).
