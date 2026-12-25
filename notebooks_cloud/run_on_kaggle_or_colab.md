# Hướng dẫn Kéo Repository lên Kaggle GPU (`2×T4 32GB`) hoặc Google Colab để Chạy Thực nghiệm

Sau khi nhóm đã đẩy thư mục `av-simul-s2st-envi` lên GitHub, mở một Notebook mới trên **Kaggle (bật Accelerator: GPU T4 × 2)** hoặc **Google Colab (T4 GPU)** và chạy đúng 3 bước sau:

```python
# Ô 1: Kéo mã nguồn mới nhất từ GitHub của nhóm & cài thư viện GPU
!git clone https://github.com/<ten-tai-khoan>/av-simul-s2st-envi.git
%cd av-simul-s2st-envi
!pip install -q -r requirements-cloud-gpu.txt

# Ô 2: Kiểm tra toàn bộ Unit Test giao thức 3 SV
!python -m unittest discover -s tests -v

# Ô 3: Chạy script thực nghiệm và xuất file kết quả vào experiments_and_reports/
!python -m tier3_tts_system.orchestrator --demo-mock
```

Sau khi chạy xong thực nghiệm, tải các tệp `.csv` và `.pdf` trong `experiments_and_reports/` về máy tính cá nhân để cập nhật báo cáo tiến độ với Giảng viên hướng dẫn.
