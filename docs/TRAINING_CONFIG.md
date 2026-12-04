# Cấu hình Training Chính thức (A100 FP32 — LRS2-2mix)

Cả hai model **Baseline S** và **LDF S** dùng chung 100% hyperparameter nghiên cứu dưới đây để đảm bảo thí nghiệm công bằng.

## 1. Hyperparameter bắt buộc

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| `seed` | `1306` | Seed cố định ở đầu YAML và trong `seed_training()` |
| `dataset_type` | `lrs2` | LRS2-2mix (`tr`: 20.000, `cv`: 5.000, `tt`: 3.000) |
| `sample_rate` | `16000` | Giữ nguyên 16 kHz, không resample 8 kHz |
| `num_spks` | `2` | 2 speakers |
| `precision` | `fp32` | `strict_fp32: True` |
| TF32 | Tắt | `allow_tf32 = False` (matmul & cuDNN), `set_float32_matmul_precision("highest")` |
| `N_epochs` | `200` | Tổng số epoch |
| `batch_size` | `1` | Microbatch per step |
| `grad_accumulation_factor` | `2` | Effective batch size = `2` trên 1 GPU |
| Optimizer | Adam | `lr: 1.0e-4`, `weight_decay: 0`, `clip_grad_norm: 5` |
| LR Schedule | Warmup + Cosine | `n_warmup_step: 13900` (tính theo **optimizer steps**), `percent_lr: 0.01` |
| Loss | PIT SI-SNR | `speechbrain.nnet.losses.get_si_snr_with_pitwrapper` |
| `limit_training_signal_len` | `False` | Dùng full audio |
| `dynamic_mixing` | `False` | Tắt dynamic mixing |
| `use_speedperturb` | `True` | `speed_changes: [95, 100, 105]` |
| `use_wavedrop` / `use_rand_shift` | `False` / `False` | Tắt |
| `N_encoder_out` / `out_channels` | `256` / `256` | Encoder / Bottleneck dim |
| `kernel_size` / `kernel_stride` | `16` / `8` | Stride = 8 |
| `bidirectional` | `True` | Hai chiều |
| `n_mamba` / `ssm_dim` | `16` / `16` | 16 Longhorn blocks, state dim 16 |
| `mamba_expand` / `mamba_conv` | `2` / `4` | Expand 2, causal conv 4 |
| `fused_add_norm` / `rms_norm` / `residual_in_fp32` | `False` / `True` / `False` | RMSNorm chuẩn FP32 |
| `activation_checkpointing` | `False` | Tắt trên cả hai model |
| `threshold_byloss` / `threshold` | `True` / `-40` | Lọc outlier theo loss threshold |

## 2. Xác minh Gradient Accumulation & Scheduler

- Với 20.000 mẫu train, `batch_size=1`, `drop_last=True`, mỗi epoch có đúng `20.000` micro-batch, chia hết cho `grad_accumulation_factor=2`, tạo chính xác `10.000` optimizer steps/epoch (`2.000.000` optimizer steps cho 200 epoch).
- `lr_scheduler.step()` chỉ được gọi khi `should_step` (mỗi `grad_accumulation_factor` micro-batch) và `valid_grads` là `True`.
- `n_warmup_step = 13900` tương ứng ~1.39 epoch tính theo optimizer steps (không phải micro-batches).

## 3. Khác biệt kiến trúc duy nhất

- **Baseline (`hparams/WSJ0Mix/lrs2-S-a100.yaml`):** `use_scalar_gate=False`, giữ nguyên cơ chế cộng hai chiều `y_forward + y_backward` của baseline.
- **LDF (`hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml`):** `use_scalar_gate=True`, dùng **một scalar parameter duy nhất** (`fusion_gate_f`, khởi tạo `0.0` tức `alpha = sigmoid(0) = 0.5`) dùng chung cho toàn bộ 16 Longhorn blocks theo công thức:

```text
y = alpha * y_forward + (1 - alpha) * y_backward
```
