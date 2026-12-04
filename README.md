# Longhorn-TasNet S (Baseline vs LDF) — LRS2-2mix A100 Registry

> Cập nhật tự động bởi GitHub Actions lúc `2026-12-04 10:25:50 UTC`. Không chỉnh sửa thủ công phần số liệu; toàn bộ metric được đọc trực tiếp từ Release artifacts đã xác minh SHA-256.

## 1. Cấu hình nghiên cứu cố định (A100 FP32)

- **Dataset:** LRS2-2mix (`16000 Hz`, 20.000 train / 5.000 valid / 3.000 test)
- **Precision:** Strict `FP32` (`tf32_disabled = True`, không dùng FP16/BF16)
- **Epochs:** `200`, `seed = 1306`, `batch_size = 1`, `grad_accumulation_factor = 2` (effective batch = `2`)
- **Optimizer & Schedule:** Adam `lr = 1e-4`, `weight_decay = 0`, `clip_grad_norm = 5`, `n_warmup_step = 13900` optimizer steps + Cosine decay (`percent_lr = 0.01`)
- **Kiến trúc chung:** `N_encoder_out = 256`, `out_channels = 256`, `kernel_size = 16`, `kernel_stride = 8`, `n_mamba = 16`, `ssm_dim = 16`, `mamba_expand = 2`, `mamba_conv = 4`, `rms_norm = True`, `activation_checkpointing = False`
- **Khác biệt duy nhất:** LDF bật `use_scalar_gate = True` (1 scalar gate học chung cho toàn bộ 16 block, khởi tạo `alpha = 0.5`, `y = alpha * y_forward + (1 - alpha) * y_backward`).

---

## 2. Trạng thái training trực tiếp

### Longhorn-TasNet S (Baseline)

| Thông số | Giá trị |
|---|---|
| Trạng thái | Đang chạy (heartbeat 0p trước) |
| Run ID | `baseline-a100-fp32-seed1306-v1` |
| Source Repo / Branch | [VietHann/longhorn-tasnet-libri](https://github.com/VietHann/longhorn-tasnet-libri/tree/colab-a100-lrs2-s) (`colab-a100-lrs2-s`) |
| Epoch hiện tại | 8 / 200 (4.0%) |
| Global step | 79750 |
| Learning rate | 9.980523387e-05 |
| Train loss | -9.147688311445302 |
| Validation SI-SNR | 9.182998 dB |
| Best epoch | 7 |
| Best validation SI-SNR | 9.182998 dB |
| GPU / Peak VRAM | NVIDIA A100-SXM4-40GB / 2.882 GiB |
| Thời gian training | 06h 48m 05s |
| Heartbeat gần nhất | 2026-12-04T10:25:05Z |
| Release mới nhất (latest) | [baseline-a100-fp32-seed1306-v1-680e74b52f0e8d00bdc4](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/baseline-a100-fp32-seed1306-v1-680e74b52f0e8d00bdc4) |
| Release best model | [baseline-a100-fp32-seed1306-v1-680e74b52f0e8d00bdc4](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/baseline-a100-fp32-seed1306-v1-680e74b52f0e8d00bdc4) |
| Release final model | Chưa có |

### Longhorn-TasNet S + LDF

| Thông số | Giá trị |
|---|---|
| Trạng thái | Đang chạy (heartbeat 11p trước) |
| Run ID | `ldf-a100-fp32-seed1306-v1` |
| Source Repo / Branch | [VietHann/longhorn-tasnet-libri2](https://github.com/VietHann/longhorn-tasnet-libri2/tree/colab-a100-lrs2-s-ldf) (`colab-a100-lrs2-s-ldf`) |
| Epoch hiện tại | 8 / 200 (4.0%) |
| Global step | 72895 |
| Learning rate | 9.980523387e-05 |
| Train loss | -9.291921615993266 |
| Validation SI-SNR | 9.284033 dB |
| Best epoch | 7 |
| Best validation SI-SNR | 9.284033 dB |
| GPU / Peak VRAM | NVIDIA A100-SXM4-40GB / 3.139 GiB |
| Thời gian training | 06h 37m 27s |
| Heartbeat gần nhất | 2026-12-04T10:14:29Z |
| Release mới nhất (latest) | [ldf-a100-fp32-seed1306-v1-0b8c5f935f857279a4ff](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/ldf-a100-fp32-seed1306-v1-0b8c5f935f857279a4ff) |
| Release best model | [ldf-a100-fp32-seed1306-v1-0b8c5f935f857279a4ff](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/ldf-a100-fp32-seed1306-v1-0b8c5f935f857279a4ff) |
| Release final model | Chưa có |
| Alpha hiện tại (forward) | 0.50281733 |
| Best alpha | 0.50258338 |

---

## 3. Kết quả đánh giá trên tập Test (LRS2-2mix tt)

| Model | SI-SNR (dB) | SI-SNRi (dB) | SDR (dB) | SDRi (dB) |
|---|---|---|---|---|
| Longhorn-TasNet S (Baseline) | Chưa đánh giá | Chưa đánh giá | Chưa đánh giá | Chưa đánh giá |
| Longhorn-TasNet S + LDF | Chưa đánh giá | Chưa đánh giá | Chưa đánh giá | Chưa đánh giá |

---

## 4. Biểu đồ so sánh Training & LDF Alpha History

### Train & Validation Loss
![Comparison Loss](assets/charts/comparison_loss.png)

### Validation SI-SNR & SI-SNRi
![Comparison SI-SNR](assets/charts/comparison_sisnr.png)

### Learning Rate Schedule
![Comparison LR](assets/charts/comparison_lr.png)

### LDF Alpha History
![LDF Alpha History](assets/charts/ldf_alpha_history.png)

---

## 5. Quản lý, Backup & Resume trên Colab runtime mới

```bash
git clone https://github.com/VietHann/longhorn-tasnet-lrs2-model.git /content/longhorn-tasnet-lrs2-model
cd /content/longhorn-tasnet-lrs2-model
bash scripts/setup_all.sh
bash scripts/resume_all.sh
```

Kiểm tra trạng thái / backup / dừng an toàn:

```bash
bash scripts/status.sh
bash scripts/backup_all.sh
bash scripts/stop_all.sh
```

Xem chi tiết kiến trúc và bàn giao tại [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md).
