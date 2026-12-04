# Báo cáo Benchmark & Tối ưu Hiệu năng trên NVIDIA A100-SXM4-40GB

## 1. Điều kiện đo đạc

- **GPU:** NVIDIA A100-SXM4-40GB (`compute_cap = 8.0`, Driver `580.82.07`)
- **CPU / RAM / Storage:** 12 vCPU / 83 GiB RAM / 236 GB SSD (`/content/LRS2-2mix_audio`)
- **PyTorch / CUDA:** `2.6.0+cu124`, CUDA Toolkit `12.4.1`, `online_selective_scan_cuda` SM80 (`LONGHORN_SCAN_BACKEND=cuda`)
- **Cấu hình nghiên cứu cố định:** `precision = fp32`, `allow_tf32 = False`, `cudnn.allow_tf32 = False`, `matmul_precision = highest`, `batch_size = 1`, `grad_accumulation_factor = 2`, `lr = 1e-4`, `clip_grad_norm = 5.0`
- **Dữ liệu đo:** LRS2-2mix `tr` thật trên SSD (2.0s / 16 kHz) và kiểm thử clip dài (`6.0s` ghép từ audio LRS2 thật).

## 2. Kết quả Benchmark thực tế

| Kịch bản | Workers | Độ dài | Steps/s | Opt steps/s | Thời gian 1 epoch ước tính (20k mẫu) | VRAM Alloc / Reserved | GPU Util TB | Loader wait / batch | Mean loss | Mean grad norm |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline solo | 2 | 2.0s | 12.0380 | 6.0190 | 27.69 phút | 2.525 / 2.875 GiB | 54.8% | 0.0002s | 1.4996 | 10.4040 |
| Baseline solo | 4 | 2.0s | 12.1199 | 6.0600 | 27.50 phút | 2.525 / 2.875 GiB | 56.4% | 0.0002s | 1.7317 | 10.7123 |
| Baseline solo (long clip) | 2 | 6.0s | 6.0076 | 3.0038 | 55.49 phút | 7.378 / 7.439 GiB | 73.1% | 0.0002s | 3.8531 | 17.7154 |
| LDF solo | 2 | 2.0s | 11.5143 | 5.7572 | 28.95 phút | 2.769 / 3.168 GiB | 57.1% | 0.0002s | 2.3960 | 10.7605 |
| LDF solo | 4 | 2.0s | 11.4535 | 5.7267 | 29.10 phút | 2.769 / 3.168 GiB | 56.5% | 0.0002s | 1.9538 | 9.3258 |
| LDF solo (long clip) | 2 | 6.0s | 5.8052 | 2.9026 | 57.42 phút | 8.128 / 8.234 GiB | 74.6% | 0.0002s | 5.7622 | 22.1558 |
| **Song song: Baseline** | 2 | 2.0s | **6.9714** | **3.4857** | **47.81 phút** | 2.525 / 2.875 GiB | **87.4%** (chung) | 0.0003s | 1.5823 | 10.2081 |
| **Song song: LDF** | 2 | 2.0s | **6.9738** | **3.4869** | **47.80 phút** | 2.769 / 3.168 GiB | **87.4%** (chung) | 0.0003s | 2.1469 | 11.0235 |

## 3. Phân tích & Quyết định phương án chạy

- **Tổng throughput:**
  - Chạy tuần tự 2 model: `27.69 + 28.95 = 56.64 phút` cho 1 cặp epoch (trung bình `~11.77 steps/s`).
  - **Chạy song song 2 tiến trình độc lập trên cùng A100:** `47.81 phút` cho **cả hai** model (`6.9714 + 6.9738 = 13.9452 steps/s`, `6.9726 opt steps/s`), nhanh hơn **15.6%** so với chạy tuần tự và nâng GPU utilization từ ~55–57% lên **87.4%**.
- **VRAM & Độ ổn định:**
  - Tổng VRAM reserved khi chạy song song chỉ `2.875 + 3.168 = 6.043 GiB / 40.0 GiB` (~15.1%), hoàn toàn dư dả (ngay cả với clip 6s cũng chỉ ~15.7 GiB).
  - Loss và gradient norm đều hữu hạn và ổn định; trong benchmark LDF song song, `alpha` cập nhật tự nhiên từ `0.500000` sang `0.499523`.
- **I/O & DataLoader:**
  - `loader_wait_per_batch = 0.0002s–0.0003s` với `num_workers=2`, `pin_memory=True`, `persistent_workers=True`, `prefetch_factor=2`. Tăng lên 4 workers không mang lại lợi ích đáng kể nhưng tăng nhẹ CPU/RAM khi chạy song song 2 process.
- **Kết luận:** Chọn **chế độ chạy song song (parallel)** hai tiến trình độc lập với `num_workers=2`, `pin_memory=True`, `persistent_workers=True`, `prefetch_factor=2` làm mặc định trong `scripts/train_all.sh`.
