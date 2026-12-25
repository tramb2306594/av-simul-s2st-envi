# Quy chuẩn Hiệu đính Chéo `1 : 1 : 1` Bộ Dữ liệu `LRS3-EnVi-Simul` (600 Câu)

Tài liệu này dùng để đính kèm vào Phụ lục Luận văn và mô tả trong mục *Benchmark Creation* của Bài báo khoa học.

## 1. Phân chia Gói Hiệu đính Công bằng Giữa 3 Sinh viên

Từ `1,321` câu gốc của tập `LRS3-TED Test Set`, công cụ `select_600_lrs3_candidates.py` lọc ra **600 câu diễn thuyết trọn nghĩa (`3.5 – 10.0 giây`)** và chia thành 3 gói:

| Mã Gói | Phạm vi Câu | Người Hiệu đính Chính (Pass 1) | Người Kiểm tra Chéo (Pass 2) |
| :-: | :---: | :---: | :---: |
| **Gói A** | `Câu 001 – 200` | **SV1** | **SV3** |
| **Gói B** | `Câu 201 – 400` | **SV2** | **SV1** |
| **Gói C** | `Câu 401 – 600` | **SV3** | **SV2** |

## 2. Ba Quy tắc Vàng Khi Hiệu đính Cột `ref_vi_simul` (Văn phong Dịch Cabin Tuyến tính)

1. **Giữ trật tự tuyến tính thuận chiều nghe (`Monotonic Clause Ordering`):**
   * Không đảo vế câu cuối tiếng Anh lên đầu câu tiếng Việt nếu không bắt buộc về ngữ pháp.
   * *Ví dụ:* `"We built this system because hospitals are noisy."`
     * `ref_vi_offline` (văn viết): *"Vì bệnh viện rất ồn nên chúng tôi đã xây dựng hệ thống này."* (Đảo vế $\rightarrow$ bất lợi cho dịch đuổi).
     * `ref_vi_simul` (chuẩn dịch cabin): *"Chúng tôi xây dựng hệ thống này, vì các bệnh viện rất ồn ào."* (Thuận trật tự phát âm!).
2. **Ngắn gọn, kiểm soát độ dài âm tiết (`Syllable Compression ≤ 1.25x`):**
   * Lược bỏ các từ đệm rườm rà (*"thì là mà"*, *"một cách..."*) để tổng số âm tiết tiếng Việt không vượt quá tốc độ đọc tự nhiên trong thời lượng `duration_sec` của diễn giả gốc.
3. **Chính xác tuyệt đối thuật ngữ, con số và thực thể riêng (`Named Entities & Numbers`).**
