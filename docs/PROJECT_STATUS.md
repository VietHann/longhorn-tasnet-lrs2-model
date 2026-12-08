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
- Hai checkpoint Drive hợp lệ hiện tại được xác minh thuộc đúng run ID, cấu hình SHA-256, dataset fingerprint và FP32: Baseline epoch 9 / step 99,240; LDF epoch 10 / step 92,449, alpha `0.5007662`.
- Run đã resume từ checkpoint Drive step 97,182 và 90,426; không dùng checkpoint LibriMix hoặc baseline khác. Release mới nhất đã tải lại và kiểm tra toàn bộ SHA-256: Baseline `baseline-a100-fp32-seed1306-v1-b92c12811b9b7ea5b140` (step 98,209), LDF `ldf-a100-fp32-seed1306-v1-fc43a6e6278b0bfbf22a` (step 91,438). Checkpoint Drive mới hơn đang chờ chu kỳ backup kế tiếp.
- PID Baseline `18825`, log `/content/.longhorn-runtime/logs/baseline.log`; PID LDF `18858`, log `/content/.longhorn-runtime/logs/ldf.log`.
- Xác minh hiện tại: PID Baseline `18825` và LDF `18858` còn sống; GPU utilization `96%`, memory `8,543 / 40,960 MiB`; log loss mới nhất khoảng `−10.9` và `−10.5`.
- Backup worker tạo Release đầu tiên sau resume; ZIP tải lại đã qua CRC và kiểm tra SHA-256 cho đủ 10 artifact Baseline và 14 artifact LDF. GitHub Actions runs [47971669636](https://github.com/VietHann/longhorn-tasnet-lrs2-model/actions/runs/47971669636) và [47971723213](https://github.com/VietHann/longhorn-tasnet-lrs2-model/actions/runs/47971723213) đều thành công và dashboard hiển thị cả hai run là đang chạy.
