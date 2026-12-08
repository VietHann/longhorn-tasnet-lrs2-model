# So sánh kỹ thuật & Kiểm tra công bằng giữa Baseline và LDF

Tài liệu này tổng hợp kết quả đối chiếu mã nguồn trực tiếp giữa:
- **Baseline:** `VietHann/longhorn-tasnet-libri` (`colab-a100-lrs2-s`)
- **LDF:** `VietHann/longhorn-tasnet-libri2` (`colab-a100-lrs2-s-ldf`)

## 1. Bảng đối chiếu thành phần Pipeline

| Thành phần | Baseline (`longhorn-tasnet-libri`) | LDF (`longhorn-tasnet-libri2`) | Kết quả đối chiếu |
|---|---|---|---|
| Encoder / Decoder | SpeechBrain `Encoder(16, 256)` & `Decoder(256, 1, 16, 8, bias=False)` | Giống hệt | Đồng nhất |
| MaskNet | `ChannelwiseLayerNorm` -> `Conv1d(1)` -> `MambaBlocksSequential(16)` -> `Conv1d(1)` -> `ReLU` | Giống hệt + truyền `use_scalar_gate=True` | LDF thêm scalar gate dùng chung |
| Longhorn Blocks | `bilonghorn_type="v2"`, `if_divide_out=False`, RMSNorm per-direction, `y = y_f + y_b` | `bilonghorn_type="v2"`, RMSNorm per-direction, `y = alpha * y_f + (1-alpha) * y_b` với 1 `fusion_gate_f` dùng chung | Khác biệt đúng phạm vi LDF |
| CUDA Scan Backend | `selective_scan_online7_fn` (`LONGHORN_SCAN_BACKEND=cuda`) | Giống hệt | Đã đồng bộ bản vá tail-padding backward sang Baseline |
| Khởi tạo tham số | `torch.manual_seed(1306)` -> HyperPyYAML -> `reset_layer_recursively` -> `MambaBlocksSequential.reinitialize()` | Giống hệt; `fusion_gate_f = torch.zeros(())` không tiêu thụ RNG | Đã kiểm chứng đồng nhất trọng số chung ở step 0 |
| Loss & Metric | PIT SI-SNR (`pit_loss_with_lengths`), `threshold=-40`, chọn best theo `+SI-SNR` cao nhất | Giống hệt | Đồng nhất |
| Optimizer & Scheduler | Adam (`lr=1e-4`), `clip_grad_norm=5`, `grad_accum=2`, warmup 13900 optimizer steps + cosine | Giống hệt | Đồng nhất |
| Augmentation & DataLoader | `SpeedPerturb([95, 100, 105])`, `batch_size=1`, `drop_last=True` | Cùng augmentation, batch size và train/valid data path; LDF có thêm duration-grouped DDP sampler nhưng `ddp_group_by_duration=False` và không được dùng ở single-GPU | Đồng nhất trong run single-GPU |
| Checkpoint & Backup | Atomic full-state, 5p/epoch/best/final, backup GitHub Releases 15p | Giống hệt + `alpha_history.{txt,csv,png}` | Đồng nhất |

## 2. Các bất đồng kỹ thuật đã phát hiện và đồng bộ trước khi train

1. **Bản vá tail-padding CUDA backward trong `modules/mamba/longhorn_scan_interface.py`:**
   - Repo LDF đã có bản vá pad đuôi khi `length < 32` hoặc `length > 1024` với `0 < length % 2048 < 128` để tránh lỗi tràn chỉ số thread trong CUDA backward kernel (`dQ`/`dK`).
   - Repo Baseline ban đầu chưa có bản vá này (nguy hiểm khi `SpeedPerturb 105%` trên clip 2s tạo ra ~4199 frames, `4199 % 2048 = 103 < 128`). Đã đồng bộ bản vá này và multi-length test `(17, 97, 2051)` vào Baseline.
2. **Xử lý `KeyboardInterrupt` khi dừng an toàn trong `train_wsj0mix.py`:**
   - Baseline trước đây bắt `KeyboardInterrupt` nhưng không thoát (`raise SystemExit(130)`), dẫn tới chạy nhầm `separator.evaluate()`. Đã sửa để đồng nhất với LDF.
3. **Chính xác hóa so sánh `best_metric.json` & `metrics.csv`:**
   - Cả hai repo được đồng nhất ghi `metrics.csv`, `run_manifest.json`, `environment.json`, `evaluation_results.csv`, và so sánh best validation SI-SNR ở độ chính xác float đầy đủ trước khi làm tròn hiển thị.

4. **Phạm vi kết luận công bằng:**
   - Đường train single-GPU đã đối chiếu có cùng loss PIT SI-SNR, Adam, scheduler, effective batch size 2, augmentation, sampler tuần tự, validation và chọn best theo SI-SNR tăng dần; kiểm tra seed xác nhận tensor trọng số chung khớp.
   - Ngoài scalar gate, hai source tree còn khác một số code phục vụ DDP và instrument logging/checkpoint/alpha history. Nhánh DDP đặc thù LDF bị tắt trong YAML A100 (`ddp_group_by_duration=False`, single GPU); các khác biệt instrument không được coi là thay đổi mô hình hoặc optimizer/data path. Vì vậy kết luận chỉ giới hạn ở so sánh kiến trúc và đường train single-GPU đã kiểm tra, không khẳng định hai repository giống nhau tuyệt đối.

## 3. Khởi tạo tham số với cùng `seed = 1306`

- `fusion_gate_f` trong LDF được khởi tạo bằng `torch.zeros(())` (không tiêu thụ trạng thái RNG), và không có `reset_parameters()` nên không làm lệch thứ tự sinh số ngẫu nhiên khi `reset_layer_recursively()` và `reinitialize()` chạy.
- Kiểm tra trực tiếp hai mô hình mới khởi tạo với `seed=1306` xác nhận toàn bộ các tensor trọng số chung khớp nhau hoàn toàn ở step 0.
