# Longhorn-TasNet S (Baseline vs LDF) — LRS2-2mix A100 Registry

> GitHub Actions cập nhật dashboard sau release/checkpoint mới và đánh giá heartbeat mỗi 15 phút. Các metric chỉ lấy từ release có manifest, config, dataset fingerprint, checksum và checkpoint completeness hợp lệ.

## 1. Cấu hình nghiên cứu cố định (A100 FP32)

- **Dataset:** LRS2-2mix (`16000 Hz`, 20.000 train / 5.000 valid / 3.000 test)
- **Precision:** Strict `FP32` (`tf32_disabled = True`, không dùng FP16/BF16)
- **Epochs:** `200`, `seed = 1306`, `batch_size = 1`, `grad_accumulation_factor = 2` (effective batch = `2`)
- **Optimizer & Schedule:** Adam `lr = 1e-4`, `weight_decay = 0`, `clip_grad_norm = 5`, `n_warmup_step = 13900` optimizer steps + Cosine decay (`percent_lr = 0.01`)
- **Kiến trúc chung:** `N_encoder_out = 256`, `out_channels = 256`, `kernel_size = 16`, `kernel_stride = 8`, `n_mamba = 16`, `ssm_dim = 16`, `mamba_expand = 2`, `mamba_conv = 4`, `rms_norm = True`, `activation_checkpointing = False`
- **Khác biệt kiến trúc được kiểm nghiệm:** LDF thêm `use_scalar_gate = True` (một scalar gate học chung cho 16 block, khởi tạo `alpha = 0.5`, `y = alpha * y_forward + (1 - alpha) * y_backward`). Cấu hình single-GPU tắt các nhánh DDP; mã logging/checkpoint có phần instrument khác nhau, còn loss, optimizer, scheduler, dữ liệu và augmentation trong đường train single-GPU đã được đối chiếu.

---

## 2. Trạng thái training trực tiếp

### Longhorn-TasNet S (Baseline)

| Thông số | Giá trị |
|---|---|
| Trạng thái | Đang chạy (heartbeat còn mới) |
| Run ID | `baseline-a100-fp32-seed1306-v1` |
| Source Repo / Branch | [VietHann/longhorn-tasnet-libri](https://github.com/VietHann/longhorn-tasnet-libri/tree/colab-a100-lrs2-s) (`colab-a100-lrs2-s`) |
| Epoch hiện tại | 40 / 200 (20.0%) |
| Global step | 441707 |
| Learning rate | 8.925702073e-05 |
| Train loss | -14.097980340200731 |
| Validation SI-SNR | 13.251071 dB |
| Best epoch | 39 |
| Best validation SI-SNR | 13.251071 dB |
| GPU / Peak VRAM | NVIDIA A100-SXM4-40GB / 2.882 GiB |
| Thời gian training | 33h 07m 55s |
| Heartbeat gần nhất | 2026-12-10T15:31:11Z |
| Release mới nhất (latest) | [baseline-a100-fp32-seed1306-v1-39bc0c997ba9c793d8dd](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/baseline-a100-fp32-seed1306-v1-39bc0c997ba9c793d8dd) |
| Release best model | [baseline-a100-fp32-seed1306-v1-39bc0c997ba9c793d8dd](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/baseline-a100-fp32-seed1306-v1-39bc0c997ba9c793d8dd) |
| Release final model | Chưa có |

### Longhorn-TasNet S + LDF

| Thông số | Giá trị |
|---|---|
| Trạng thái | Đang chạy (heartbeat còn mới) |
| Run ID | `ldf-a100-fp32-seed1306-v1` |
| Source Repo / Branch | [VietHann/longhorn-tasnet-libri2](https://github.com/VietHann/longhorn-tasnet-libri2/tree/colab-a100-lrs2-s-ldf) (`colab-a100-lrs2-s-ldf`) |
| Epoch hiện tại | 27 / 200 (13.5%) |
| Global step | 270070 |
| Learning rate | 9.627415682e-05 |
| Train loss | -12.889385774715645 |
| Validation SI-SNR | 12.466546 dB |
| Best epoch | 26 |
| Best validation SI-SNR | 12.466546 dB |
| GPU / Peak VRAM | NVIDIA A100-SXM4-40GB / 3.138 GiB |
| Thời gian training | 24h 41m 14s |
| Heartbeat gần nhất | 2026-12-10T15:15:42Z |
| Release mới nhất (latest) | [ldf-a100-fp32-seed1306-v1-d54408296529ec887b2d](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/ldf-a100-fp32-seed1306-v1-d54408296529ec887b2d) |
| Release best model | [ldf-a100-fp32-seed1306-v1-d54408296529ec887b2d](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/ldf-a100-fp32-seed1306-v1-d54408296529ec887b2d) |
| Release final model | Chưa có |
| Alpha hiện tại (forward) | 0.49885145 |
| Best alpha | 0.49890649 |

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
