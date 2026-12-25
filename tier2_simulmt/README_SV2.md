# Hướng dẫn Module Tầng 2 – Dành cho Sinh viên 2 (SV2)

## Trách nhiệm & Đầu ra Cốt lõi
1. **`commit_policies.py`:** Triển khai đối chứng 3 thuật toán quyết định thời điểm chốt dịch: `wait_k`, `local_agreement_2`, và **`la2_np_guard_visual_cue`** (bảo vệ cụm danh từ đảo ngữ Anh–Việt, tỷ lệ thu hồi `Retraction Rate = 0%`).
2. **`simulmt_worker.py`:** Lớp `SimulMTWorker` quản lý bộ đệm trượt `Segments` (`≤ 300 tokens`), hỗ trợ **Ép tiền tố tiếng Việt đã chốt (`Forced-Prefix Decoding`)** trên `EnViT5-base` / `Qwen2.5-3B (4-bit)` và xuất gói `Tier2SimulMTEvent`.
3. **`eval_simulmt_metrics.py`:** Tính chuẩn xác **`LAAL (ms)`** (cả *Computation-Unaware* và *Computation-Aware*), `DAL`, `sacreBLEU` và `ChrF++`.
4. **Thực nghiệm phụ trách:** Hoàn thiện tập `LRS3-EnVi-Simul` + Thực nghiệm 3 (Đường cong Chất lượng – Độ trễ & Lan truyền lỗi liên tầng).
