# Trạng thái Dự án Longhorn-TasNet S (A100 LRS2-2mix)

- **Ngày cập nhật:** 2026-12-04
- **Session Colab đang dùng:** `longhorn-a100` (`NVIDIA A100-SXM4-40GB`, SM 8.0)
- **Dataset:** `LRS2-2mix` 16 kHz (`20.000` tr / `5.000` cv / `3.000` tt, `84.000` WAVs, SHA-256 fingerprint: `a81fb57621932ef5dd77146a49a60a5af5e44441d5b9ffe8620d502d3c56818e`)

## 1. Thành phần đã hoàn tất & kiểm thử

- [x] Khởi tạo session `longhorn-a100` (`NVIDIA A100-SXM4-40GB`) và mount Google Drive `/content/drive`.
- [x] Thiết lập môi trường dùng chung `/content/.venv-longhorn` (Python `3.13.16`, PyTorch `2.6.0+cu124`, SpeechBrain `1.0.0`) và CUDA Toolkit `12.4.1` (`/content/cuda-12.4`).
- [x] Biên dịch `online_selective_scan_cuda` SM80 từ `Cranial-XIX/longhorn_cuda` (`1be52220873ccc44fe84f052c150db578fcb5c33`) và pass `verify_cuda_scan` trên cả hai repository.
- [x] Giải nén 1 lần và audit toàn bộ 84.000 WAVs của `LRS2-2mix_audio` lên `/content/LRS2-2mix_audio`.
- [x] Kiểm tra công bằng Baseline vs LDF: đồng bộ bản vá CUDA backward tail-padding sang Baseline, kiểm chứng 279 tensor chung khớp 100% dưới `seed=1306`, xác minh `strict_fp32` + TF32 tắt, `grad_accumulation_factor=2`, LDF scalar gate gradient & alpha history (`txt/csv/png`).
- [x] Benchmark solo & parallel trên A100: chọn chế độ **song song (parallel)** (~15.6% nhanh hơn tuần tự, GPU util `87.4%`, tổng VRAM `6.04 GiB / 40 GiB`).
- [x] Hoàn thiện bộ 10 script quản lý tập trung, GitHub Actions dashboard & 8 tài liệu bàn giao.

## 2. Giới hạn & lưu ý kỹ thuật

- `colab ssh -s longhorn-a100` từ máy cá nhân hiện gặp `HTTP 403 Forbidden` trên endpoint `/colab/ssh` của Google Colab proxy; host `colab-longhorn-a100` đã được thêm vào `~/.ssh/config`, và điều khiển runtime từ xa sử dụng `colab exec -s longhorn-a100`.
- Snapshot giữa epoch (`epoch_complete=False`) khi resume sẽ khôi phục đầy đủ model, optimizer, scheduler, RNG, `global_step` và chạy lại epoch hiện tại từ đầu epoch.
