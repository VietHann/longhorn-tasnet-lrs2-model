# Hướng dẫn cài đặt môi trường A100 dùng chung (`longhorn-a100`)

## 1. Cấu hình phần cứng & runtime chuẩn

| Thành phần | Giá trị thực tế |
|---|---|
| Session Colab | `longhorn-a100` |
| GPU | NVIDIA A100-SXM4-40GB (40 GiB VRAM, SM 8.0) |
| CPU / RAM / SSD | 12 vCPU / 83 GiB RAM / 236 GB SSD |
| Python | 3.13.16 (`--system-site-packages` venv dùng chung) |
| PyTorch / TorchAudio / TorchVision | `2.6.0+cu124` / `2.6.0+cu124` / `0.21.0+cu124` |
| CUDA Toolkit (`nvcc`) | 12.4.1 (`/content/cuda-12.4`) |
| SpeechBrain / mir-eval | `1.0.0` / `0.6` |
| Longhorn CUDA upstream | `Cranial-XIX/longhorn_cuda` (`1be52220873ccc44fe84f052c150db578fcb5c33`) |

## 2. Đường dẫn dùng chung trên Colab

```text
/content/.venv-longhorn        # Virtualenv Python dùng chung cho cả Baseline & LDF
/content/cuda-12.4             # CUDA Toolkit 12.4.1 (không cài đè driver NVIDIA)
/content/longhorn_cuda         # Source kernel CUDA Longhorn
/content/LRS2-2mix_audio       # Dataset LRS2-2mix 16 kHz giải nén 1 lần lên SSD
```

## 3. Quy trình dựng môi trường tự động

```bash
git clone https://github.com/VietHann/longhorn-tasnet-lrs2-model.git /content/longhorn-tasnet-lrs2-model
cd /content/longhorn-tasnet-lrs2-model
bash scripts/setup_all.sh
```

Script `setup_all.sh` thực hiện tuần tự và idempotent:
1. Kiểm tra `gh auth status` và cấu hình git.
2. Clone hoặc cập nhật hai repository nguồn (`colab-a100-lrs2-s` và `colab-a100-lrs2-s-ldf`).
3. Chạy `setup_colab.sh` cho Baseline để tạo `/content/.venv-longhorn`, cài CUDA 12.4.1 vào `/content/cuda-12.4`, checkout `longhorn_cuda` đúng commit và build `online_selective_scan_cuda` với `LONGHORN_CUDA_ARCHS=80`.
4. Chạy `setup_colab.sh` cho LDF (tái sử dụng venv & CUDA đã cài, chỉ build extension cho repo LDF).
5. Kiểm tra dataset và chạy `python -m scripts.verify_cuda_scan` trên cả hai repository (ép `LONGHORN_SCAN_BACKEND=cuda`, không fallback âm thầm sang PyTorch reference).

## 4. Lưu ý SSH / VS Code

- Cấu hình host `colab-longhorn-a100` được thêm vào `~/.ssh/config` trên máy cá nhân với `ProxyCommand /home/vietlv/.local/bin/colab ssh --proxy-mode -s longhorn-a100 --gpu A100 -i ~/.ssh/id_ed25519`.
- Nếu máy chủ proxy Colab trả về `HTTP 403 Forbidden` cho `/colab/ssh`, có thể sử dụng `colab exec -s longhorn-a100` để điều khiển runtime từ xa mà không làm gián đoạn training.
