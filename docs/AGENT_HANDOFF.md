# AGENT HANDOFF — Longhorn-TasNet S (Baseline & LDF) trên Colab A100

Tài liệu này chứa toàn bộ thông tin để một AI Agent mới tiếp quản hoàn toàn hệ thống mà không cần lịch sử hội thoại trước đó. **Không chứa token hay thông tin xác thực.**

## 1. Session & Runtime Colab

- **Tên session:** `longhorn-a100`
- **SSH Config Host (máy cá nhân):** `colab-longhorn-a100` trong `~/.ssh/config` (`ProxyCommand /home/vietlv/.local/bin/colab ssh --proxy-mode -s longhorn-a100 --gpu A100 -i ~/.ssh/id_ed25519`); SSH và VS Code Remote đã được xác minh sau khi cập nhật Colab CLI lên 0.8.1.
- **Phần cứng:** `NVIDIA A100-SXM4-40GB` (40 GiB VRAM, Compute Capability `8.0`), 12 vCPU, 83 GiB RAM, 236 GB SSD (`/content`).
- **Bảo vệ session khác:** Tuyệt đối không stop/restart/kill session khác (như `longhorn` cũ), không sửa branch cũ hoặc `main` của 2 repo source, không resume checkpoint FP16/LibriMix cũ.

## 2. Repositories & Commits chính thức

| Vai trò | Repository | Branch | Commit đã triển khai | File cấu hình |
|---|---|---|---|---|
| Model 1: Baseline S | `https://github.com/VietHann/longhorn-tasnet-libri` | `colab-a100-lrs2-s` | `9f8e4ca` (run source parent `f1de6d30d48507ab2441f20206cf8424c8382c8b`) | `hparams/WSJ0Mix/lrs2-S-a100.yaml` |
| Model 2: LDF S | `https://github.com/VietHann/longhorn-tasnet-libri2` | `colab-a100-lrs2-s-ldf` | `c72e275` (run source parent `356f73670f8f3f1d00faafe8944fef78b219d4c3`) | `hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml` |
| Registry & Automation | `https://github.com/VietHann/longhorn-tasnet-lrs2-model` (private) | `main` | Xem `git rev-parse HEAD` | `.github/workflows/update-dashboard.yml` |

## 3. Môi trường & CUDA Build dùng chung

- **Shared venv:** `/content/.venv-longhorn` (Python `3.13.16`, `--system-site-packages`)
- **Pinned libraries:** `torch==2.6.0+cu124`, `torchaudio==2.6.0+cu124`, `torchvision==0.21.0+cu124`, `speechbrain==1.0.0`, `mir-eval==0.6`, `hyperpyyaml==1.2.3`, `einops`, `ruamel.yaml>=0.17.28,<0.19.0`, `soundfile`, `librosa`, `matplotlib`, `pytest`, `ninja`
- **CUDA Toolkit:** `/content/cuda-12.4` (CUDA `12.4.1`, không ghi đè NVIDIA driver `580.82.07`)
- **Longhorn CUDA kernel:** `/content/longhorn_cuda` (`https://github.com/Cranial-XIX/longhorn_cuda`, commit `1be52220873ccc44fe84f052c150db578fcb5c33`)
- **Build env:** `LONGHORN_CUDA_ARCHS=80`, `LONGHORN_SCAN_BACKEND=cuda` (tuyệt đối không fallback về PyTorch reference).

## 4. Dataset LRS2-2mix

- **Archive trên Drive:** `/content/drive/MyDrive/LRS2-2mix_audio.tar` (5.2 GB)
- **Đường dẫn giải nén dùng chung trên SSD:** `/content/LRS2-2mix_audio` (`wav16k/min/{tr,cv,tt}/{mix,s1,s2}`)
- **Quy mô:** `20.000` train / `5.000` valid / `3.000` test (`84.000` mono 16 kHz WAVs, 2.000s/file)
- **SHA-256 Dataset Fingerprint:** `a81fb57621932ef5dd77146a49a60a5af5e44441d5b9ffe8620d502d3c56818e` (lưu tại `/content/LRS2-2mix_audio/.dataset_fingerprint.json`)

## 5. Run IDs, Checkpoint Paths & GitHub Releases

- **Baseline Run ID:** `baseline-a100-fp32-seed1306-v1`
  - **Drive path:** `/content/drive/MyDrive/Longhorn-LRS2/baseline/runs/baseline-a100-fp32-seed1306-v1/`
  - **Checkpoints dir:** `.../colab-checkpoints/`
  - **Release prefix:** `baseline-a100-fp32-seed1306-v1-`
  - **Runtime PID / Log:** `/content/.longhorn-runtime/pids/baseline.pid` & `/content/.longhorn-runtime/logs/baseline.log`
- **LDF Run ID:** `ldf-a100-fp32-seed1306-v1`
  - **Drive path:** `/content/drive/MyDrive/Longhorn-LRS2/ldf/runs/ldf-a100-fp32-seed1306-v1/`
  - **Checkpoints dir:** `.../colab-checkpoints/`
  - **Release prefix:** `ldf-a100-fp32-seed1306-v1-`
  - **Runtime PID / Log:** `/content/.longhorn-runtime/pids/ldf.pid` & `/content/.longhorn-runtime/logs/ldf.log`

## 6. Cấu hình nghiên cứu đã duyệt (Không tự ý thay đổi)

- `seed=1306`, `precision=fp32`, `strict_fp32=True`, `allow_tf32=False` (matmul & cuDNN), `matmul_precision=highest`
- `N_epochs=200`, `batch_size=1`, `grad_accumulation_factor=2` (effective batch 2), `Adam lr=1e-4`, `n_warmup_step=13900` optimizer steps + Cosine (`percent_lr=0.01`), `weight_decay=0`, `clip_grad_norm=5`
- `limit_training_signal_len=False`, `dynamic_mixing=False`, `use_speedperturb=True` `[95, 100, 105]`, `threshold_byloss=True`, `threshold=-40`
- Architecture: `N_encoder_out=256`, `out_channels=256`, `kernel_size=16`, `kernel_stride=8`, `n_mamba=16`, `ssm_dim=16`, `mamba_expand=2`, `mamba_conv=4`, `rms_norm=True`, `fused_add_norm=False`, `residual_in_fp32=False`, `activation_checkpointing=False`
- LDF: `use_scalar_gate=True`, 1 scalar gate dùng chung qua 16 block, khởi tạo `alpha=0.5`, `y = alpha * y_f + (1 - alpha) * y_b`.

## 7. Lệnh vận hành chuẩn

```bash
cd /content/longhorn-tasnet-lrs2-model
bash scripts/setup_all.sh       # Dựng/cập nhật môi trường + CUDA SM80 + audit dataset
bash scripts/benchmark_all.sh   # Đo benchmark A100
bash scripts/train_all.sh       # Chạy training song song (mặc định; thêm --new cho run mới)
bash scripts/status.sh          # Kiểm tra GPU, PID, manifest và log
bash scripts/backup_all.sh      # Upload backup thủ công lên GitHub Releases
bash scripts/stop_all.sh        # Gửi SIGTERM dừng an toàn sau khi lưu checkpoint
bash scripts/resume_all.sh      # Resume trên runtime mới (so sánh global_step Drive vs GitHub)
```

## 8. Những gì đã kiểm thử & Giới hạn còn tồn tại

- Đã pass: `verify_cuda_scan` SM80 trên cả 2 repo (`lengths=(17, 97, 2051)`), `pytest` Baseline (`22/22`) và LDF (`28/28`), kiểm tra `seed=1306` init parity, LDF gate gradient + alpha update, checkpoint save/load + alpha history (`txt/csv/png`), dataset audit (`84.000` WAVs), A100 solo/parallel FP32 benchmark trên audio LRS2 thật và so sánh resume.
- Giới hạn đã biết:
  1. Resume giữa epoch chạy lại epoch hiện tại từ đầu epoch (`epoch_complete=False` không lưu batch cursor).
  2. Dataset có clip 2 giây; stress 6 giây trong benchmark là một clip thật được lặp lại.
  3. Do runtime Colab có giới hạn thời lượng phiên, cần dùng `scripts/resume_all.sh` khi chuyển sang runtime mới được Google cấp phép.

## 9. Trạng thái tiếp quản — 2026-12-08

- Training chính thức đã resume song song ngày 2026-12-08 sau khi dataset, CUDA parity, model backward/optimizer, tests, scalar gate, checkpoint và benchmark đã được kiểm tra.
- Checkpoint Drive mới nhất xác minh lúc 02:45 UTC: Baseline epoch 9 / step 101,297, SHA-256 `e01619f954e3f6180611bcc2d6e71d7346b2c4adbe20d67b321324e71271b6cc`; LDF epoch 10 / step 94,477, alpha `0.5005523`, SHA-256 `0acefe717c034be2f6d81578b59a27521fff90de04cda7ff2d21013e29436931`.
- Restore scripts đã giữ checkpoint đúng run ID trên Drive (không dùng LibriMix hoặc baseline khác). PID Baseline `18825`, PID LDF `18858`; log ở `/content/.longhorn-runtime/logs/baseline.log` và `/content/.longhorn-runtime/logs/ldf.log`.
- GPU utilization lúc kiểm tra 02:45 UTC là `95%`, memory `8,543 / 40,960 MiB`; manifest heartbeat mới, PID còn hoạt động. Train chạy tách terminal bằng `setsid`/`nohup`, không phụ thuộc SSH giữ mở. Resume giữa epoch chạy lại epoch hiện tại theo giới hạn đã ghi ở trên.
- Backup tự động phát hành: Baseline `baseline-a100-fp32-seed1306-v1-30efc3a4cfd290d1964d` (step 100,269), LDF `ldf-a100-fp32-seed1306-v1-1ba698b8cbd85a13d55d` (step 93,464). GitHub xác nhận asset `uploaded` và digest ZIP khớp SHA-256 trong tag. Release đầu tiên sau resume đã tải lại để kiểm tra CRC và mọi checksum bên trong ZIP.
- GitHub Actions runs [47971669636](https://github.com/VietHann/longhorn-tasnet-lrs2-model/actions/runs/47971669636), [47971723213](https://github.com/VietHann/longhorn-tasnet-lrs2-model/actions/runs/47971723213), [47972720577](https://github.com/VietHann/longhorn-tasnet-lrs2-model/actions/runs/47972720577) và [47972725188](https://github.com/VietHann/longhorn-tasnet-lrs2-model/actions/runs/47972725188) thành công; dashboard hiển thị hai run đang chạy.
- Benchmark mới: 46.79 phút/cặp epoch song song so với 58.16 phút tuần tự; peak GPU memory 7,235 MiB. Xem [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) và `benchmarks/current-a100/`.
