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
| Trạng thái | Không xác nhận đang chạy (heartbeat đã quá 45 phút) |
| Run ID | `baseline-a100-fp32-seed1306-v1` |
| Source Repo / Branch | [VietHann/longhorn-tasnet-libri](https://github.com/VietHann/longhorn-tasnet-libri/tree/colab-a100-lrs2-s) (`colab-a100-lrs2-s`) |
| Epoch hiện tại | 41 / 200 (20.5%) |
| Global step | 451717 |
| Learning rate | 8.876512883e-05 |
| Train loss | -14.1287198772505 |
| Validation SI-SNR | 13.252910 dB |
| Best epoch | 40 |
| Best validation SI-SNR | 13.25291 dB |
| GPU / Peak VRAM | NVIDIA A100-SXM4-40GB / 2.882 GiB |
| Thời gian training | 33h 59m 26s |
| Heartbeat gần nhất | 2026-12-10T16:22:42Z |
| Release mới nhất (latest) | [baseline-a100-fp32-seed1306-v1-16e78e9aaf73042168ab](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/baseline-a100-fp32-seed1306-v1-16e78e9aaf73042168ab) |
| Release best model | [baseline-a100-fp32-seed1306-v1-16e78e9aaf73042168ab](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/baseline-a100-fp32-seed1306-v1-16e78e9aaf73042168ab) |
| Release final model | Chưa có |

### Longhorn-TasNet S + LDF

| Thông số | Giá trị |
|---|---|
| Trạng thái | Không xác nhận đang chạy (heartbeat đã quá 45 phút) |
| Run ID | `ldf-a100-fp32-seed1306-v1` |
| Source Repo / Branch | [VietHann/longhorn-tasnet-libri2](https://github.com/VietHann/longhorn-tasnet-libri2/tree/colab-a100-lrs2-s-ldf) (`colab-a100-lrs2-s-ldf`) |
| Epoch hiện tại | 28 / 200 (14.0%) |
| Global step | 280000 |
| Learning rate | 9.597042069e-05 |
| Train loss | -13.000992152911435 |
| Validation SI-SNR | 12.468428 dB |
| Best epoch | 27 |
| Best validation SI-SNR | 12.468428 dB |
| GPU / Peak VRAM | NVIDIA A100-SXM4-40GB / 3.138 GiB |
| Thời gian training | 25h 34m 32s |
| Heartbeat gần nhất | 2026-12-10T16:09:00Z |
| Release mới nhất (latest) | [ldf-a100-fp32-seed1306-v1-f9361171cc61ca4b9dc6](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/ldf-a100-fp32-seed1306-v1-f9361171cc61ca4b9dc6) |
| Release best model | [ldf-a100-fp32-seed1306-v1-f9361171cc61ca4b9dc6](https://github.com/VietHann/longhorn-tasnet-lrs2-model/releases/tag/ldf-a100-fp32-seed1306-v1-f9361171cc61ca4b9dc6) |
| Release final model | Chưa có |
| Alpha hiện tại (forward) | 0.49903116 |
| Best alpha | 0.49896994 |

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
