# Hướng dẫn Resume Training trên Colab Runtime Mới

## 1. Nguyên tắc an toàn khi Resume

- **Không** chạy với `NEW_RUN=1` khi tiếp tục thí nghiệm đang dở.
- Hệ thống kiểm tra cả **Google Drive** (`latest_checkpoint.pt`) và **GitHub Releases** (`VietHann/longhorn-tasnet-lrs2-model`), so sánh `global_step` trong cùng `run_id`, và **chỉ chọn bản mới nhất hợp lệ**.
- Không bao giờ ghi đè checkpoint mới hơn bằng checkpoint cũ hơn.
- Xác minh bắt buộc: `format_version == 1`, `run_id`, `precision == "fp32"`, `config_sha256`, và `SHA256SUMS.json`.
- **Giới hạn đã biết:** Snapshot giữa epoch (`epoch_complete=False`) lưu đầy đủ model, optimizer, scheduler, RNG và `global_step`, nhưng khi resume sẽ chạy lại epoch hiện tại từ đầu epoch (`resume_epoch_counter`), không lưu con trỏ chính xác từng micro-batch trong epoch.

## 2. Quy trình khôi phục từ đầu trên runtime Colab mới

1. Tạo session A100 mới (`colab new -s longhorn-a100 --gpu A100`), mount Google Drive (`colab drivemount -s longhorn-a100`), xác thực `gh auth login`.
2. Clone repository quản lý trung tâm và chạy setup + dataset + resume:

```bash
cd /content
git clone https://github.com/VietHann/longhorn-tasnet-lrs2-model.git
cd /content/longhorn-tasnet-lrs2-model

# Setup đúng source repo, commit, venv dùng chung, CUDA 12.4 SM80 và dataset LRS2-2mix
bash scripts/setup_all.sh

# Khôi phục checkpoint mới nhất (Drive vs GitHub) và tiếp tục training đến đủ 200 epoch
bash scripts/resume_all.sh
```

3. Kiểm tra tiến trình và log sau khi resume:

```bash
bash scripts/status.sh
```

## 3. Dừng an toàn trước khi hết giờ runtime

```bash
cd /content/longhorn-tasnet-lrs2-model
bash scripts/stop_all.sh
```

Lệnh này gửi `SIGTERM` tới các tiến trình training thuộc hệ thống (`lrs2-S-a100.yaml`, `lrs2-S-a100-ldf.yaml`), chờ lưu snapshot an toàn tại optimizer boundary tiếp theo và kích hoạt upload backup lên GitHub Releases.
