# Trạng thái Dự án Longhorn-TasNet S (A100 LRS2-2mix)

- **Ngày cập nhật:** 2026-12-08
- **Session Colab đang dùng:** `longhorn-a100` (`NVIDIA A100-SXM4-40GB`, SM 8.0)
- **Dataset:** `LRS2-2mix` 16 kHz (`20.000` tr / `5.000` cv / `3.000` tt, `84.000` WAVs, SHA-256 fingerprint: `a81fb57621932ef5dd77146a49a60a5af5e44441d5b9ffe8620d502d3c56818e`)

## 1. Thành phần đã hoàn tất & kiểm thử

- [x] Khởi tạo session `longhorn-a100` (`NVIDIA A100-SXM4-40GB`) và mount Google Drive `/content/drive`.
- [x] Thiết lập môi trường dùng chung `/content/.venv-longhorn` (Python `3.13.16`, PyTorch `2.6.0+cu124`, SpeechBrain `1.0.0`) và CUDA Toolkit `12.4.1` (`/content/cuda-12.4`).
- [x] Biên dịch `online_selective_scan_cuda` SM80 từ `Cranial-XIX/longhorn_cuda` (`1be52220873ccc44fe84f052c150db578fcb5c33`) và pass `verify_cuda_scan` trên cả hai repository.
- [x] Giải nén 1 lần và audit toàn bộ 84.000 WAVs của `LRS2-2mix_audio` lên `/content/LRS2-2mix_audio`.
- [x] Kiểm tra công bằng Baseline vs LDF: đồng bộ bản vá CUDA backward tail-padding sang Baseline, kiểm chứng 279 tensor chung khớp 100% dưới `seed=1306`, xác minh `strict_fp32` + TF32 tắt, `grad_accumulation_factor=2`, LDF scalar gate gradient & alpha history (`txt/csv/png`).
- [x] Benchmark solo & parallel trên A100 sau khi sửa cách chốt đồng hồ: chọn chế độ **song song (parallel)** (46.79 so với 58.16 phút/cặp epoch ước tính; nhanh hơn ~19.6%, peak GPU memory `7,235 MiB / 40 GiB`). Xem [báo cáo](BENCHMARK_REPORT.md).
- [x] Hoàn thiện bộ 10 script quản lý tập trung, GitHub Actions dashboard & 8 tài liệu bàn giao.

## 2. Giới hạn & lưu ý kỹ thuật

- Snapshot giữa epoch (`epoch_complete=False`) khi resume sẽ khôi phục đầy đủ model, optimizer, scheduler, RNG, `global_step` và chạy lại epoch hiện tại từ đầu epoch.

## 3. Trạng thái hiện tại

- Kiểm thử và benchmark đã hoàn tất; hai model chính thức đã được resume song song trên `longhorn-a100` ngày 2026-12-08.
- Checkpoint Drive mới nhất xác minh lúc 02:45 UTC thuộc đúng run ID, cấu hình SHA-256, dataset fingerprint và FP32: Baseline epoch 9 / step 101,297; LDF epoch 10 / step 94,477, alpha `0.5005523`.
- Run đã resume từ checkpoint Drive step 97,182 và 90,426; không dùng checkpoint LibriMix hoặc baseline khác. Backup tự động đã phát hành Baseline `baseline-a100-fp32-seed1306-v1-30efc3a4cfd290d1964d` (step 100,269) và LDF `ldf-a100-fp32-seed1306-v1-1ba698b8cbd85a13d55d` (step 93,464).
- PID Baseline `18825`, log `/content/.longhorn-runtime/logs/baseline.log`; PID LDF `18858`, log `/content/.longhorn-runtime/logs/ldf.log`.
- Xác minh lúc 02:45 UTC: PID Baseline `18825` và LDF `18858` còn sống; GPU utilization `95%`, memory `8,543 / 40,960 MiB`. Tiến trình được khởi chạy tách terminal bằng `setsid`/`nohup`, không cần SSH duy trì mở.
- Backup worker tạo Release sau resume và tiếp tục tự động theo lịch. ZIP lần backup đầu đã qua CRC/SHA-256 cho đủ 10 artifact Baseline và 14 artifact LDF; release mới nhất có asset state `uploaded`, digest khớp tag SHA-256. Actions runs [47971669636](https://github.com/VietHann/longhorn-tasnet-lrs2-model/actions/runs/47971669636), [47971723213](https://github.com/VietHann/longhorn-tasnet-lrs2-model/actions/runs/47971723213), [47972720577](https://github.com/VietHann/longhorn-tasnet-lrs2-model/actions/runs/47972720577) và [47972725188](https://github.com/VietHann/longhorn-tasnet-lrs2-model/actions/runs/47972725188) thành công; dashboard hiển thị cả hai run đang chạy.
