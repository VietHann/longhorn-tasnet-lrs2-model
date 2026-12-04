# Longhorn-TasNet S (Baseline vs LDF) — LRS2-2mix A100 Registry

> Cập nhật tự động bởi GitHub Actions lúc `2026-12-04 06:07:33 UTC`. Không chỉnh sửa thủ công phần số liệu; toàn bộ metric được đọc trực tiếp từ Release artifacts đã xác minh SHA-256.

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
| Epoch hiện tại | 3 / 200 (1.5%) |
| Global step | 29455 |
| Learning rate | 9.999769575e-05 |
| Train loss | -1.8817264238220723 |
| Validation SI-SNR | 2.560385 dB |
| Best epoch | 2 |
| Best validation SI-SNR | 2.560385 dB |
| GPU / Peak VRAM | NVIDIA A100-SXM4-40GB / 2.882 GiB |
| Thời gian training | 02h 29m 40s |
| Heartbeat gần nhất | 2026-12-04T06:06:40Z |
| Release mới nhất (latest) | [baseline-a100-fp32-seed1306-v1-81b925949306baca4eaf](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/baseline-a100-fp32-seed1306-v1-81b925949306baca4eaf) |
| Release best model | [baseline-a100-fp32-seed1306-v1-81b925949306baca4eaf](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/baseline-a100-fp32-seed1306-v1-81b925949306baca4eaf) |
| Release final model | Chưa có |

### Longhorn-TasNet S + LDF

| Thông số | Giá trị |
|---|---|
| Trạng thái | Đang chạy (heartbeat 13p trước) |
| Run ID | `ldf-a100-fp32-seed1306-v1` |
| Source Repo / Branch | [VietHann/longhorn-tasnet-libri2](https://github.com/VietHann/longhorn-tasnet-libri2/tree/colab-a100-lrs2-s-ldf) (`colab-a100-lrs2-s-ldf`) |
| Epoch hiện tại | 3 / 200 (1.5%) |
| Global step | 26001 |
| Learning rate | 9.999769575e-05 |
| Train loss | -1.802095303752931 |
| Validation SI-SNR | 2.443648 dB |
| Best epoch | 2 |
| Best validation SI-SNR | 2.443648 dB |
| GPU / Peak VRAM | NVIDIA A100-SXM4-40GB / 3.139 GiB |
| Thời gian training | 02h 16m 35s |
| Heartbeat gần nhất | 2026-12-04T05:53:37Z |
| Release mới nhất (latest) | [ldf-a100-fp32-seed1306-v1-cfc742f9c6c9a371c03a](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/ldf-a100-fp32-seed1306-v1-cfc742f9c6c9a371c03a) |
| Release best model | [ldf-a100-fp32-seed1306-v1-cfc742f9c6c9a371c03a](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/ldf-a100-fp32-seed1306-v1-cfc742f9c6c9a371c03a) |
| Release final model | Chưa có |
| Alpha hiện tại (forward) | 0.50429571 |
| Best alpha | 0.5032081 |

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
