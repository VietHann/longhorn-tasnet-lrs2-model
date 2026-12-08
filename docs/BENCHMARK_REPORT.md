# Báo cáo benchmark NVIDIA A100

## Thiết lập

- Runtime: Colab `longhorn-a100`, NVIDIA A100-SXM4-40GB, SM80, driver 580.82.07.
- 12 vCPU, 83 GiB RAM, SSD runtime 236 GB.
- Python 3.13.16, PyTorch 2.6.0+cu124, CUDA Toolkit 12.4.1.
- CUDA scan kernel SM80, `LONGHORN_SCAN_BACKEND=cuda`.
- Cấu hình nghiên cứu giữ nguyên: FP32, TF32 tắt, batch 1, accumulation 2, 20.000 mẫu train, sample rate 16 kHz.
- Các bước đo solo: 40 bước sau 6 bước warmup. Chạy song song: 40 bước/model sau warmup. Cùng source audio LRS2 thật, cùng pipeline và seed.
- Bộ đo thời gian kết thúc đồng hồ trước khi dừng thread lấy mẫu GPU; thời gian chờ `nvidia-smi` không tính vào throughput.

## Kết quả

| Trường hợp | Workers | Steps/s | Optimizer steps/s | Ước tính phút/epoch | VRAM allocated / reserved | GPU util | Loader wait/batch | Loss trung bình | Grad norm trung bình |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline solo, clip 2s | 2 | 11.723 | 5.862 | 28.43 | 2.525 / 2.875 GiB | 56.4% | 0.0002s | 1.6677 | 10.7745 |
| Baseline solo, clip 2s | 4 | 11.649 | 5.825 | 28.61 | 2.525 / 2.875 GiB | 53.0% | 0.0002s | 1.6677 | 10.7745 |
| Baseline stress, clip 6s* | 2 | 5.968 | 2.984 | 55.85 | 7.378 / 7.439 GiB | Không có mẫu | 0.0003s | 3.3810 | 18.3366 |
| LDF solo, clip 2s | 2 | 11.211 | 5.606 | 29.73 | 2.769 / 3.168 GiB | 52.9% | 0.0002s | 2.2357 | 10.3198 |
| LDF solo, clip 2s | 4 | 11.157 | 5.579 | 29.88 | 2.769 / 3.168 GiB | 53.3% | 0.0002s | 2.2357 | 10.3198 |
| LDF stress, clip 6s* | 2 | 5.778 | 2.889 | 57.69 | 8.128 / 8.236 GiB | 74.7% | 0.0003s | 4.2062 | 19.4694 |
| Song song: Baseline | 2 | 7.190 | 3.595 | 46.36 | 2.525 / 2.875 GiB | 84.0% process sample | 0.0002s | 1.6677 | 10.7745 |
| Song song: LDF | 2 | 7.124 | 3.562 | 46.79 | 2.769 / 3.168 GiB | 83.9% process sample | 0.0002s | 2.2357 | 10.3198 |

Thread lấy mẫu toàn GPU trong lần chạy song song đo trung bình 47.6% utilization, peak memory 7,235 MiB, CPU 22.7%, RAM trung bình 4.44 GiB và peak 5.25 GiB. Các process đo riêng lần lượt thấy 84.0% và 83.9%; hai cách lấy mẫu không tương đương nên giữ nguyên cả hai số liệu.

## Lựa chọn chế độ

- Chạy nối tiếp: 28.43 + 29.73 = **58.16 phút cho mỗi cặp epoch** theo benchmark ngắn.
- Chạy song song: **46.79 phút cho mỗi cặp epoch** (thời gian của model hoàn thành chậm hơn), nhanh hơn khoảng 19.6% trong phép đo này.
- Peak GPU memory khi song song là 7,235 MiB trên A100 40 GB. Loss và gradient đều hữu hạn; LDF alpha trong benchmark cập nhật tới 0.499712.
- Hai workers cho hiệu năng ngang hoặc nhỉnh hơn bốn workers; chọn hai workers để giảm tải CPU/RAM.
- Dùng chế độ song song cho hai run độc lập. Đây là ước tính từ 40 bước, không phải thời gian epoch được đo trọn vẹn.

\* Dataset LRS2-2mix có clip 2 giây. Bài stress 6 giây lặp lại một clip LRS2 thật, không đại diện một WAV dài thực tế. Loss ở benchmark là loss khởi tạo trên một tập nhỏ; không dùng làm chỉ số validation hoặc chọn best model.

JSON gốc cho từng phép đo nằm trong [`benchmarks/current-a100`](../benchmarks/current-a100/).
